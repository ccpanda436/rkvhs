################################################################################
# DO NOT DISTRIBUTE (POC: Zefan Cai, Cheng Luo, Ke Wan, Yucheng Li, Yikai Zhang)
#
# Copyright 2025 ByteDance Ltd. and/or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
################################################################################

import torch
import math
import gc
from torch import nn
from typing import List
import torch.nn.functional as F
from abc import ABC, abstractmethod

class KV_Cache:
    """Full Attention"""
    def __init__(self, 
        config :object,
        batch_size :int = 1,
        max_length :int = 32*1024, 
        device :str = 'cuda:0',
        dtype = torch.bfloat16) -> None:

        self.config = config
        self.max_length = max_length
        self.device = device
        self.dtype = dtype
        self.k_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            max_length,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=self.dtype
        )

        self.v_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            max_length,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=self.dtype
        )
        self.num_layers = config.num_hidden_layers
        self.kv_offset = torch.zeros(
            batch_size,
            dtype=torch.int32,
            device=self.device
        )

        self.batch_size = batch_size

    def update_kv_cache(self, 
            new_k_cache :torch.Tensor,
            new_v_cache :torch.Tensor,
            layer_idx :int
            ):

        bsz, _, incoming, _ = new_v_cache.shape

        if incoming > 1:
            self.k_cache[layer_idx][:, :, :incoming].copy_(new_k_cache, non_blocking=True)
            self.v_cache[layer_idx][:, :, :incoming].copy_(new_v_cache, non_blocking=True)
        
            if layer_idx == 0:
                self.kv_offset += incoming

        return self.k_cache[layer_idx], self.v_cache[layer_idx], self.kv_offset
    
    def inc_offset(self):
        self.kv_offset += 1

    def clear(self):
        self.kv_offset.zero_()

    def get_kv_len(self):
        return self.kv_offset

class RKV:
    def __init__(
        self,
        config: object,
        batch_size: int = 1,
        device: str = "cuda:0",
        dtype=torch.bfloat16,
        budget=1024,
        buffer=128,
        window_size=8,
        kernel_size=7,
        mix_alpha=0.07,
        **kwargs
    ):
        self.config = config
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.kv_heads = config.num_key_value_heads
        self.kv_groups = config.num_attention_heads // self.kv_heads
        self.num_layers = config.num_hidden_layers
        self.budget = budget
        self.buffer = buffer

        self.window_size = window_size
        self.kernel_size = kernel_size
        self.mix_alpha = mix_alpha
        assert budget - window_size > 0, "budget must be greater than window_size"

        self.threshold = torch.tensor(0.5, device=self.device, dtype=torch.bfloat16)

        self.k_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            budget + self.buffer,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )

        self.v_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            budget + self.buffer,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )

        self.q_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_attention_heads,
            self.window_size,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype, 
        )

        self.kv_offset = torch.zeros(
            batch_size,
            dtype=torch.int32,
            device=device,
        )

        self.real_offset = torch.zeros(
            batch_size,
            dtype=torch.int32,
            device=device,
        )

        self.need_compress = torch.zeros(
            batch_size,
            dtype=torch.bool,
        ).pin_memory()

        self.head_dim_tensor = torch.tensor(math.sqrt(config.hidden_size // config.num_attention_heads), device=device, dtype=dtype)

        self.evict_graph_launch = self._init_evict_graph()
        self.eviction_pos = self.budget + self.buffer

    def cal_similarity(self, k):
        num_heads = k.shape[0]
        k_norm = k / (k.norm(dim=-1, keepdim=True) + 1e-8)
        similarity_cos = torch.matmul(k_norm, k_norm.transpose(-1, -2))
        num_heads, seq_len, _ = similarity_cos.shape
        mask = torch.eye(seq_len, dtype=torch.bool, device=similarity_cos.device)
        mask = mask.unsqueeze(0).expand(num_heads, -1, -1) 
        similarity_cos.masked_fill_(mask, 0.0)
        similarity_mask = similarity_cos > self.threshold
        idx = torch.arange(similarity_mask.size(-1), device=similarity_mask.device)
        zeros_ = torch.zeros_like(similarity_mask)
        indices = torch.where(similarity_mask, idx, zeros_)
        similarity_retain = torch.max(indices, dim=-1)[0]
        batch_idx = torch.arange(num_heads, device=similarity_retain.device).unsqueeze(1).repeat(1, similarity_retain.size(1))
        seq_idx = torch.arange(similarity_retain.size(1), device=similarity_retain.device).unsqueeze(0).repeat(num_heads, 1)
        similarity_cos[batch_idx, seq_idx, similarity_retain].zero_()
        return similarity_cos.mean(dim=1).softmax(dim=-1)

    def evict_one_seq(self, key_states: torch.Tensor, value_states: torch.Tensor, query_states: torch.Tensor):
        query_states = query_states.view(self.kv_heads, self.kv_groups, self.window_size, -1)
        attn = torch.einsum("hgwd, hld -> hgwl", query_states, key_states[:, :- self.window_size])
        attn = attn.max(dim=1).values / self.head_dim_tensor
        attn = attn.softmax(dim=-1, dtype=torch.float32).mean(dim=-2).to(self.dtype)
        attn = F.max_pool1d(attn, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        red_score = self.cal_similarity(key_states)[:, : -self.window_size]
        final_score = attn * self.mix_alpha - red_score * (1 - self.mix_alpha)
        indices = final_score.topk(self.budget - self.window_size, dim=-1).indices
        indices = indices.unsqueeze(-1).expand(-1, -1, key_states.shape[-1])
        key_states[:, :self.budget-self.window_size].copy_(key_states.gather(dim=1, index=indices))
        value_states[:, :self.budget-self.window_size].copy_(value_states.gather(dim=1, index=indices))
        key_states[:, self.budget-self.window_size:self.budget].copy_(key_states[:, -self.window_size:])
        value_states[:, self.budget-self.window_size:self.budget].copy_(value_states[:, -self.window_size:])

    def _init_evict_graph(self):
        self.mempool = torch.cuda.graphs.graph_pool_handle()

        static_key_states = torch.zeros_like(self.k_cache[0][0], dtype=self.dtype, device=self.device)
        static_value_states = torch.zeros_like(self.v_cache[0][0], dtype=self.dtype, device=self.device)
        static_query_states = torch.zeros_like(self.q_cache[0][0], dtype=self.dtype, device=self.device)
        
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.evict_one_seq(static_key_states, static_value_states, static_query_states)
            s.synchronize()
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.mempool):
            self.evict_one_seq(static_key_states, static_value_states, static_query_states)
        
        def run(k, v, q):
            static_key_states.copy_(k)
            static_value_states.copy_(v)
            static_query_states.copy_(q)
            graph.replay()
            k.copy_(static_key_states)
            v.copy_(static_value_states)
            q.copy_(static_query_states)

        return run

    def detect_compress(self):
        cpu_real_offset = self.real_offset.to("cpu")
        if cpu_real_offset.max() <= self.budget:
            for i in range(self.batch_size):
                self.need_compress[i] = False
            return
        
        for i in range(self.batch_size):
            if cpu_real_offset[i] == self.eviction_pos:
                self.need_compress[i] = True
            else:
                self.need_compress[i] = False

    def evict(self):
        need_compress_cpu = self.need_compress.to("cpu")
        for i in range(self.batch_size):
            if need_compress_cpu[i]:
                for layer_idx in range(self.num_layers):
                    key_states = self.k_cache[layer_idx][i]
                    value_states = self.v_cache[layer_idx][i]
                    query_states = self.q_cache[layer_idx][i]
                    self.evict_graph_launch(key_states, value_states, query_states)

    def evict_layer(self, layer_idx):
        for i in range(self.batch_size):
            if self.need_compress[i]:
                key_states = self.k_cache[layer_idx][i]
                value_states = self.v_cache[layer_idx][i]
                query_states = self.q_cache[layer_idx][i]
                self.evict_graph_launch(key_states, value_states, query_states)

    def update_kv_cache(
        self,
        new_q,
        new_k_cache,
        new_v_cache,
        layer_idx,
    ):
        
        bsz, _, incoming, _ = new_v_cache.shape

        if incoming > 1:
            if layer_idx == 0:
                self.kv_offset += incoming
                self.real_offset += incoming
            if incoming <= self.budget:
                assert incoming <= self.budget, f"incoming ({incoming}) must be less than or equal to budget ({self.budget}) "
                self.k_cache[layer_idx][:, :, :incoming].copy_(new_k_cache, non_blocking=True)
                self.v_cache[layer_idx][:, :, :incoming].copy_(new_v_cache, non_blocking=True)
                return self.k_cache[layer_idx], self.v_cache[layer_idx], self.kv_offset
            else:
                for i in range(bsz):
                    if self.cache_seqlens[i] > self.budget:
                        static_key_states = new_k_cache[i].clone()
                        static_value_states = new_v_cache[i].clone()
                        static_query_states = new_q[i, :, -self.window_size:].clone()
                        self.evict_one_seq(static_key_states, static_value_states, static_query_states)
                        self.k_cache[layer_idx][i, :, :self.budget].copy_(static_key_states[:, :self.budget], non_blocking=True)
                        self.v_cache[layer_idx][i, :, :self.budget].copy_(static_value_states[:, :self.budget], non_blocking=True)
                    else:
                        self.k_cache[layer_idx][i, :, :self.budget].copy_(new_k_cache[i, :, :self.budget], non_blocking=True)
                        self.v_cache[layer_idx][i, :, :self.budget].copy_(new_v_cache[i, :, :self.budget], non_blocking=True)
                
                return new_k_cache, new_v_cache, self.kv_offset

        else:
            self.q_cache[layer_idx].copy_(torch.cat([self.q_cache[layer_idx][:, :, 1:], new_q], dim=2))

            return self.k_cache[layer_idx], self.v_cache[layer_idx], self.real_offset
    
    def inc_offset(self):
        self.kv_offset += 1
        self.real_offset += 1

    def clear(self):
        self.kv_offset.zero_()
        self.real_offset.zero_()
        self.need_compress.zero_()

    def get_kv_len(self):
        return self.kv_offset


class SnapKV:
    def __init__(
        self,
        config: object,
        batch_size: int = 1,
        device: str = "cuda:0",
        dtype=torch.bfloat16,
        budget=1024,
        buffer=128,
        window_size=8,
        kernel_size=7,
        mix_alpha=0.07,
        **kwargs
    ):
        self.config = config
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.kv_heads = config.num_key_value_heads
        self.kv_groups = config.num_attention_heads // self.kv_heads
        self.num_layers = config.num_hidden_layers
        self.budget = budget
        self.buffer = buffer

        self.window_size = window_size
        self.kernel_size = kernel_size
        self.mix_alpha = mix_alpha
        assert budget - window_size > 0, "budget must be greater than window_size"

        self.threshold = torch.tensor(0.5, device=self.device, dtype=torch.bfloat16)

        self.k_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            budget + self.buffer,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )

        self.v_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            budget + self.buffer,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )

        self.q_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_attention_heads,
            self.window_size,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype, 
        )

        self.kv_offset = torch.zeros(
            batch_size,
            dtype=torch.int32,
            device=device,
        )

        self.real_offset = torch.zeros(
            batch_size,
            dtype=torch.int32,
            device=device,
        )

        self.need_compress = torch.zeros(
            batch_size,
            dtype=torch.bool,
        ).pin_memory()

        self.head_dim_tensor = torch.tensor(math.sqrt(config.hidden_size // config.num_attention_heads), device=device, dtype=dtype)

        self.evict_graph_launch = self._init_evict_graph()
        self.eviction_pos = self.budget + self.buffer

    # def cal_similarity(self, k):
    #     num_heads = k.shape[0]
    #     k_norm = k / (k.norm(dim=-1, keepdim=True) + 1e-8)
    #     similarity_cos = torch.matmul(k_norm, k_norm.transpose(-1, -2))
    #     num_heads, seq_len, _ = similarity_cos.shape
    #     mask = torch.eye(seq_len, dtype=torch.bool, device=similarity_cos.device)
    #     mask = mask.unsqueeze(0).expand(num_heads, -1, -1) 
    #     similarity_cos.masked_fill_(mask, 0.0)
    #     similarity_mask = similarity_cos > self.threshold
    #     idx = torch.arange(similarity_mask.size(-1), device=similarity_mask.device)
    #     zeros_ = torch.zeros_like(similarity_mask)
    #     indices = torch.where(similarity_mask, idx, zeros_)
    #     similarity_retain = torch.max(indices, dim=-1)[0]
    #     batch_idx = torch.arange(num_heads, device=similarity_retain.device).unsqueeze(1).repeat(1, similarity_retain.size(1))
    #     seq_idx = torch.arange(similarity_retain.size(1), device=similarity_retain.device).unsqueeze(0).repeat(num_heads, 1)
    #     similarity_cos[batch_idx, seq_idx, similarity_retain].zero_()
    #     return similarity_cos.mean(dim=1).softmax(dim=-1)

    def evict_one_seq(self, key_states: torch.Tensor, value_states: torch.Tensor, query_states: torch.Tensor):
        query_states = query_states.view(self.kv_heads, self.kv_groups, self.window_size, -1)
        attn = torch.einsum("hgwd, hld -> hgwl", query_states, key_states[:, :- self.window_size])
        attn = attn.max(dim=1).values / self.head_dim_tensor
        attn = attn.softmax(dim=-1, dtype=torch.float32).mean(dim=-2).to(self.dtype)
        attn = F.max_pool1d(attn, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        # red_score = self.cal_similarity(key_states)[:, : -self.window_size]
        # final_score = attn * self.mix_alpha - red_score * (1 - self.mix_alpha)
        final_score = attn
        indices = final_score.topk(self.budget - self.window_size, dim=-1).indices
        indices = indices.unsqueeze(-1).expand(-1, -1, key_states.shape[-1])
        key_states[:, :self.budget-self.window_size].copy_(key_states.gather(dim=1, index=indices))
        value_states[:, :self.budget-self.window_size].copy_(value_states.gather(dim=1, index=indices))
        key_states[:, self.budget-self.window_size:self.budget].copy_(key_states[:, -self.window_size:])
        value_states[:, self.budget-self.window_size:self.budget].copy_(value_states[:, -self.window_size:])

    def _init_evict_graph(self):
        self.mempool = torch.cuda.graphs.graph_pool_handle()

        static_key_states = torch.zeros_like(self.k_cache[0][0], dtype=self.dtype, device=self.device)
        static_value_states = torch.zeros_like(self.v_cache[0][0], dtype=self.dtype, device=self.device)
        static_query_states = torch.zeros_like(self.q_cache[0][0], dtype=self.dtype, device=self.device)
        
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.evict_one_seq(static_key_states, static_value_states, static_query_states)
            s.synchronize()
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.mempool):
            self.evict_one_seq(static_key_states, static_value_states, static_query_states)
        
        def run(k, v, q):
            static_key_states.copy_(k)
            static_value_states.copy_(v)
            static_query_states.copy_(q)
            graph.replay()
            k.copy_(static_key_states)
            v.copy_(static_value_states)
            q.copy_(static_query_states)

        return run

    def detect_compress(self):
        cpu_real_offset = self.real_offset.to("cpu")
        if cpu_real_offset.max() <= self.budget:
            for i in range(self.batch_size):
                self.need_compress[i] = False
            return
        
        for i in range(self.batch_size):
            if cpu_real_offset[i] == self.eviction_pos:
                self.need_compress[i] = True
            else:
                self.need_compress[i] = False

    def evict(self):
        need_compress_cpu = self.need_compress.to("cpu")
        for i in range(self.batch_size):
            if need_compress_cpu[i]:
                for layer_idx in range(self.num_layers):
                    key_states = self.k_cache[layer_idx][i]
                    value_states = self.v_cache[layer_idx][i]
                    query_states = self.q_cache[layer_idx][i]
                    self.evict_graph_launch(key_states, value_states, query_states)

    def evict_layer(self, layer_idx):
        for i in range(self.batch_size):
            if self.need_compress[i]:
                key_states = self.k_cache[layer_idx][i]
                value_states = self.v_cache[layer_idx][i]
                query_states = self.q_cache[layer_idx][i]
                self.evict_graph_launch(key_states, value_states, query_states)

    def update_kv_cache(
        self,
        new_q,
        new_k_cache,
        new_v_cache,
        layer_idx,
    ):
        
        bsz, _, incoming, _ = new_v_cache.shape

        if incoming > 1:
            if layer_idx == 0:
                self.kv_offset += incoming
                self.real_offset += incoming
            if incoming <= self.budget:
                assert incoming <= self.budget, f"incoming ({incoming}) must be less than or equal to budget ({self.budget}) "
                self.k_cache[layer_idx][:, :, :incoming].copy_(new_k_cache, non_blocking=True)
                self.v_cache[layer_idx][:, :, :incoming].copy_(new_v_cache, non_blocking=True)
                return self.k_cache[layer_idx], self.v_cache[layer_idx], self.kv_offset
            else:
                for i in range(bsz):
                    if self.cache_seqlens[i] > self.budget:
                        static_key_states = new_k_cache[i].clone()
                        static_value_states = new_v_cache[i].clone()
                        static_query_states = new_q[i, :, -self.window_size:].clone()
                        self.evict_one_seq(static_key_states, static_value_states, static_query_states)
                        self.k_cache[layer_idx][i, :, :self.budget].copy_(static_key_states[:, :self.budget], non_blocking=True)
                        self.v_cache[layer_idx][i, :, :self.budget].copy_(static_value_states[:, :self.budget], non_blocking=True)
                    else:
                        self.k_cache[layer_idx][i, :, :self.budget].copy_(new_k_cache[i, :, :self.budget], non_blocking=True)
                        self.v_cache[layer_idx][i, :, :self.budget].copy_(new_v_cache[i, :, :self.budget], non_blocking=True)
                
                return new_k_cache, new_v_cache, self.kv_offset

        else:
            self.q_cache[layer_idx].copy_(torch.cat([self.q_cache[layer_idx][:, :, 1:], new_q], dim=2))

            return self.k_cache[layer_idx], self.v_cache[layer_idx], self.real_offset
    
    def inc_offset(self):
        self.kv_offset += 1
        self.real_offset += 1

    def clear(self):
        self.kv_offset.zero_()
        self.real_offset.zero_()
        self.need_compress.zero_()

    def get_kv_len(self):
        return self.kv_offset


class MOBAKV:
    def __init__(
        self,
        config: object,
        batch_size: int = 1,
        device: str = "cuda:0",
        dtype=torch.bfloat16,
        budget=1024,
        buffer=128,
        window_size=8,
        kernel_size=7,
        mix_alpha=0.07,
        chunk_size=16,
        moba_topk=4,
        **kwargs
    ):
        self.config = config
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.kv_heads = config.num_key_value_heads
        self.kv_groups = config.num_attention_heads // self.kv_heads
        self.num_layers = config.num_hidden_layers
        self.budget = budget
        self.buffer = buffer

        self.window_size = window_size
        self.kernel_size = kernel_size
        self.mix_alpha = mix_alpha
        self.chunk_size = chunk_size
        self.moba_topk = moba_topk

        self.k_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            budget + self.buffer,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )

        self.v_cache = torch.zeros(
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            budget + self.buffer,
            config.hidden_size // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )

        self.num_layers = config.num_hidden_layers
        self.kv_offset = torch.zeros(
            batch_size,
            dtype=torch.int32,
            device=device,
        )
        self.prefill = 0
        self.gen_offset = 0

        # 存储每层的chunk代表key
        self.chunk_rep_k = []

    def prefill_kv_cache(self, new_k_cache: torch.Tensor, new_v_cache: torch.Tensor, layer_idx: int):
        """
        填充全量KV缓存，并为每个chunk计算chunk代表key（均值），为后续检索做准备
        """
        print(new_k_cache.shape, new_v_cache.shape)
        incoming = new_k_cache.shape[-2] # [bsz, num_kv_heads, incoming, head_dim]
        self.prefill = incoming
        print(f"Prefilling KV for layer {layer_idx}, incoming: {incoming}")

        self.v_cache[layer_idx][:, :, :incoming] = new_v_cache.clone()
        self.k_cache[layer_idx][:, :, :incoming] = new_k_cache.clone()
    
        # 分chunk
        self.chunks = incoming // self.chunk_size
        #self.select_sets = self.budget // self.chunk_size
        self.chunk_end = self.chunks * self.chunk_size

        #assert self.select_sets * self.chunk_size == self.budget, f"({self.select_sets}) * {self.chunk_size} != {self.budget}"

        # 计算chunk代表key: mean over chunk_size
        valid_tokens = self.chunks * self.chunk_size
        if valid_tokens > incoming:
            print(f"yes")
            valid_tokens = incoming
            self.chunks = valid_tokens // self.chunk_size
            
        # 使用contiguous()确保内存连续
        key_states_ctx = new_k_cache[:, :, :valid_tokens].view(
            self.batch_size, self.kv_heads, self.chunks, self.chunk_size, -1
        )
        chunk_rep_k = key_states_ctx.mean(dim=3) # [bsz, kv_heads, n_chunk, head_dim]
        print(f"prefilling KV for layer {layer_idx}, chunk_rep_k_len: {len(self.chunk_rep_k)}")
        self.chunk_rep_k.append(chunk_rep_k.clone())
        
        if layer_idx == self.num_layers - 1:
            self.kv_offset += incoming

        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def collect_kv(self, layer_idx, query_states):
        """
        根据query与chunk代表key的点积分数，检索topk chunk，并返回self K/V和MOBA K/V
        """
        self.incoming_q_len = query_states.shape[-2] # 1
        # query_states: [bsz, num_attention_heads, q_len, head_dim]
        # chunk_rep_k: [bsz, num_kv_heads, n_chunk, head_dim]
        print(f"Collecting KV for layer {layer_idx}, chunk_rep_k_len: {len(self.chunk_rep_k)}")
        chunk_rep_k = self.chunk_rep_k[layer_idx] # [bsz, num_kv_heads, n_chunk, head_dim]
        bsz, num_kv_heads, n_chunk, head_dim = chunk_rep_k.shape
        q_heads = query_states.shape[1]
        query_group_size = q_heads // num_kv_heads

        # GQA分组，聚合Q
        q_gqa = query_states.view(bsz, num_kv_heads, query_group_size, self.incoming_q_len, head_dim).max(dim=2).values # [bsz, num_kv_heads, q_len, head_dim]

        # gate分数: Q与chunk代表K点积
        gate_scores = torch.einsum('bkhc,bkfc->bkhf', q_gqa, chunk_rep_k) / (head_dim ** 0.5) # [bsz, num_kv_heads, q_len, n_chunk]
        # topk
        topk_scores, topk_idx = gate_scores.topk(self.chunks, dim=-1) # [bsz, num_kv_heads, q_len, chunks]

        # gather出对应chunk的K/V
        chunk_base = torch.arange(n_chunk, device=topk_idx.device) * self.chunk_size # [n_chunk]
        chunk_token_indices = chunk_base[topk_idx] # [bsz, num_kv_heads, q_len, chunks]
        token_indices = chunk_token_indices.unsqueeze(-1) + torch.arange(self.chunk_size, device=topk_idx.device) # [bsz, num_kv_heads, q_len, chunks, chunk_size]
        token_indices = token_indices.reshape(bsz, num_kv_heads, -1) # [bsz, num_kv_heads, chunks*q_len*chunk_size]

        # gather MOBA K/V
        moba_key = self.k_cache[layer_idx].gather(
            dim=2, index=token_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        )
        moba_value = self.v_cache[layer_idx].gather(
            dim=2, index=token_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        )

        # 获取self K/V (每个query token与它所在的key chunk和v chunk)
        # 计算当前query token所在的chunk
        current_token_pos = self.kv_offset  # 当前token的位置
        current_chunk_idx = current_token_pos // self.chunk_size  # 当前chunk索引
        chunk_start = current_chunk_idx * self.chunk_size  # chunk起始位置
        chunk_end = min(chunk_start + self.chunk_size, self.kv_offset)  # chunk结束位置
        
        # 获取当前chunk的K/V作为self attention的输入
        # 确保维度与new_k和new_v兼容
        if chunk_end > chunk_start:
            self_key = self.k_cache[layer_idx][:, :, chunk_start:chunk_end]
            self_value = self.v_cache[layer_idx][:, :, chunk_start:chunk_end]
        else:
            # 如果没有历史chunk，创建空的tensor
            self_key = torch.empty(bsz, num_kv_heads, 0, head_dim, device=self.k_cache[layer_idx].device, dtype=self.k_cache[layer_idx].dtype)
            self_value = torch.empty(bsz, num_kv_heads, 0, head_dim, device=self.v_cache[layer_idx].device, dtype=self.v_cache[layer_idx].dtype)

        return self_key, self_value, moba_key, moba_value

    # def _compute_moba_q_indices(self, topk_idx, chunk_base, chunk_token_indices):
    #     """
    #     计算MOBA query对应的索引映射，用于online softmax融合
    #     """
    #     bsz, num_kv_heads, q_len, select_sets = topk_idx.shape
        
    #     # 创建query到chunk的映射
    #     # 这里简化处理，实际应该根据具体的MOBA逻辑计算
    #     moba_q_indices = torch.arange(bsz * num_kv_heads * q_len, device=topk_idx.device)
    #     moba_q_indices = moba_q_indices.view(bsz, num_kv_heads, q_len)
        
    #     return moba_q_indices

    def update_kv_cache(self, new_k_cache: torch.Tensor, new_v_cache: torch.Tensor, layer_idx: int):
        # incoming = new_k_cache.shape[-2]
        # self.k_cache[layer_idx][:, :, self.kv_offset:self.kv_offset + incoming].copy_(new_k_cache, non_blocking=True)
        # self.v_cache[layer_idx][:, :, self.kv_offset:self.kv_offset + incoming].copy_(new_v_cache, non_blocking=True)

        # if layer_idx == self.num_layers - 1:
        #     self.kv_offset += incoming
        #     self.gen_offset += incoming
        bsz, _, incoming, _ = new_v_cache.shape

        if incoming > 1:
            self.k_cache[layer_idx][:, :, :incoming].copy_(new_k_cache, non_blocking=True)
            self.v_cache[layer_idx][:, :, :incoming].copy_(new_v_cache, non_blocking=True)
        
            if layer_idx == self.num_layers - 1:
                self.kv_offset += incoming

        return self.k_cache[layer_idx], self.v_cache[layer_idx], self.kv_offset

    def clear(self):
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.chunk_rep_k = []
        self.kv_offset.zero_()
        self.prefill = 0
        self.gen_offset = 0

    def get_kv_len(self):
        return self.kv_offset
    
    def inc_offset(self):
        self.kv_offset += 1
        self.gen_offset += 1
        self.prefill +=1

