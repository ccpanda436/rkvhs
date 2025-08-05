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
import torch.nn.functional as F
import gc
import flashinfer
from transformers import Qwen3ForCausalLM, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from flash_attn import flash_attn_with_kvcache
from kv_cache import KV_Cache, RKV, SnapKV, MOBAKV

def layer_norm(
    hidden_states: torch.Tensor,
    eps: float,
    w: torch.Tensor,
):
    return flashinfer.norm.rmsnorm(hidden_states.view(-1, hidden_states.size(-1)), w, eps).view_as(hidden_states)

class Qwen3Layer:
    def __init__(self, layer_idx) -> None:
        
        self.wqkv :torch.Tensor = None
        self.qkv :torch.Tensor = None
        self.wo :torch.Tensor = None

        self.gate_up_proj :torch.Tensor = None 
        self.down_proj :torch.Tensor = None

        self.input_layernorm_weight :torch.Tensor = None
        self.input_layernorm_variance_epsilon :float = 0.0

        self.post_attention_layernorm_weight :torch.Tensor = None
        self.post_attention_layernorm_variance_epsilon :float = 0.0

        self.q_norm_weight :torch.Tensor = None
        self.q_norm_variance_epsilon :float = 0.0
        self.k_norm_weight :torch.Tensor = None
        self.k_norm_variance_epsilon :float = 0.0

        self.layer_idx = layer_idx

    def init_parameters(self, hf_layer: Qwen3DecoderLayer):

        self.wqkv :torch.Tensor= torch.cat((hf_layer.self_attn.q_proj.weight.detach(), hf_layer.self_attn.k_proj.weight.detach(), hf_layer.self_attn.v_proj.weight.detach()), dim=0)
        self.wo :torch.Tensor= hf_layer.self_attn.o_proj.weight.detach()
        self.q_size = hf_layer.self_attn.q_proj.weight.shape[0]
        self.kv_size = hf_layer.self_attn.k_proj.weight.shape[0]

        self.gate_up_proj = torch.cat((hf_layer.mlp.gate_proj.weight.detach(), hf_layer.mlp.up_proj.weight.detach()), dim=0)
        self.down_proj = hf_layer.mlp.down_proj.weight.detach()

        self.input_layernorm_weight = hf_layer.input_layernorm.weight
        self.input_layernorm_variance_epsilon = hf_layer.input_layernorm.variance_epsilon

        self.post_attention_layernorm_weight = hf_layer.post_attention_layernorm.weight
        self.post_attention_layernorm_variance_epsilon = hf_layer.post_attention_layernorm.variance_epsilon

        self.q_norm_weight = hf_layer.self_attn.q_norm.weight
        self.q_norm_variance_epsilon = hf_layer.self_attn.q_norm.variance_epsilon
        self.k_norm_weight = hf_layer.self_attn.k_norm.weight
        self.k_norm_variance_epsilon = hf_layer.self_attn.k_norm.variance_epsilon
    
    def init_gpu(self, device:str = 'cuda:0'):

        self.wqkv = self.wqkv.to(device, non_blocking=True)
        self.wo = self.wo.to(device, non_blocking=True)
        self.gate_up_proj = self.gate_up_proj.to(device, non_blocking=True)
        self.down_proj =  self.down_proj.to(device, non_blocking=True)
        
        self.input_layernorm_weight = self.input_layernorm_weight.to(device, non_blocking=True)
        self.post_attention_layernorm_weight = self.post_attention_layernorm_weight.to(device, non_blocking=True)
        self.q_norm_weight = self.q_norm_weight.to(device, non_blocking=True)
        self.k_norm_weight = self.k_norm_weight.to(device, non_blocking=True)


class Qwen3:
    def __init__(self, model_name, max_length=32*1024, attn_mode='full') -> None:
        self.device = "cuda:0"
        self.dtype = torch.bfloat16
        self.config = Qwen3Config.from_pretrained(model_name)
        self.model_name = model_name
        self.max_length = max_length
        self.hidden_size = self.config.hidden_size
        self.num_heads = self.config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        # self.head_dim = self.config.head_dim
        self.num_key_value_heads = self.config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = self.config.max_position_embeddings
        self.rope_theta = self.config.rope_theta
        self.vocab_size = self.config.vocab_size
        self.init_parameters()
        self.attn_mode = attn_mode
        self.layer_flags = torch.zeros(self.num_layers, dtype=torch.bool, device=self.device)

    def _set_cos_sin_cache(self, inv_freq: torch.Tensor):
        t = torch.arange(self.max_length, device=self.device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    @torch.inference_mode()
    def apply_rotary_pos_emb(self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = q.shape
        flashinfer.apply_rope_with_cos_sin_cache_inplace(position_ids, q.view(bsz*seq, -1), k.view(bsz*seq, -1), 128, self.cos_sin_cache, True),
        bsz = q.shape[0]
        q = q.view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        return q, k

    def init_parameters(self):
        hf_model = Qwen3ForCausalLM.from_pretrained(self.model_name, torch_dtype=self.dtype)
        self.embed_tokens = hf_model.model.embed_tokens.weight.detach().to(self.device)
        self.lm_head = hf_model.lm_head.weight.detach().to(self.device)
        self.norm_weight = hf_model.model.norm.weight.detach().to(self.device)
        self.norm_variance_epsilon = hf_model.model.norm.variance_epsilon
        cos_cache, sin_cache = self._set_cos_sin_cache(hf_model.model.rotary_emb.inv_freq.to(self.device))
        self.cos_sin_cache = torch.cat((cos_cache[:, :64], sin_cache[:, :64]), dim=-1)
        
        del cos_cache, sin_cache

        self.layers :list[Qwen3Layer] = []

        for idx, hf_layer in enumerate(hf_model.model.layers):
            layer = Qwen3Layer(idx)
            layer.init_parameters(hf_layer=hf_layer)
            layer.init_gpu(self.device)
            self.layers.append(layer)
            hf_model.model.layers[idx] = None
            gc.collect()

        self.num_layers = len(self.layers)

    def pre_attention_compute(
        self,
        hidden_states: torch.Tensor,
        buffer: Qwen3Layer,
        num_heads:int,
        num_key_value_heads:int,
        head_dim:int
    ):  
        hidden_states = layer_norm(hidden_states, buffer.input_layernorm_variance_epsilon, buffer.input_layernorm_weight)
        bsz, q_len, _ = hidden_states.size()
        qkv = F.linear(hidden_states, buffer.wqkv)
        query_states, key_states, value_states = qkv.split([buffer.q_size, buffer.kv_size, buffer.kv_size], dim=-1)
        query_states = layer_norm(query_states.contiguous().view(bsz, q_len, -1, self.head_dim), buffer.q_norm_variance_epsilon, buffer.q_norm_weight).view(bsz, q_len, -1)
        key_states = layer_norm(key_states.contiguous().view(bsz, q_len, -1, self.head_dim), buffer.k_norm_variance_epsilon, buffer.k_norm_weight).view(bsz, q_len, -1)
        return query_states, key_states, value_states.view(value_states.shape[0], -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    def post_attention_compute(
        self,
        attn_output: torch.Tensor,
        residual: torch.Tensor,
        buffer: Qwen3Layer
    ):  
        hidden_states = F.linear(attn_output, buffer.wo)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = layer_norm(hidden_states, buffer.post_attention_layernorm_variance_epsilon, buffer.post_attention_layernorm_weight)

        hidden_states = F.linear(hidden_states, buffer.gate_up_proj)
        d = hidden_states.shape[-1] // 2
        output_shape = (hidden_states.shape[:-1] + (d, ))
        out = torch.empty(output_shape, dtype=hidden_states.dtype, device=hidden_states.device)
        flashinfer.activation.silu_and_mul(hidden_states,out)
        
        hidden_states = F.linear(out, buffer.down_proj)
        hidden_states = residual + hidden_states
        return hidden_states

    @torch.inference_mode()
    def inference(self,
            input_ids: torch.LongTensor,
            position_ids: torch.LongTensor,
            kv_cache: KV_Cache):
        self.layer_flags.fill_(False)
        bsz, seq_len = input_ids.size()
        hidden_states = F.embedding(input_ids, self.embed_tokens)
        for idx in range(self.num_layers):
            hidden_states = self.layer_compute(self.layers[idx], idx, hidden_states, position_ids, kv_cache)
            self.layer_flags[idx].fill_(True)
        hidden_states = layer_norm(hidden_states, w=self.norm_weight, eps=self.norm_variance_epsilon)
        if seq_len > 1:
            if bsz > 1:
                kv_cache.kv_offset.copy_(self.cache_seqlens)
                if isinstance(kv_cache, RKV):
                    kv_cache.real_offset.copy_(self.cache_seqlens)
                elif isinstance(kv_cache, SnapKV):
                    kv_cache.real_offset.copy_(self.cache_seqlens)
                hidden_states = hidden_states.gather(1, kv_cache.kv_offset.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, hidden_states.shape[2]).long() - 1)
            else:
                hidden_states = hidden_states[:, -1:]
        logits = F.linear(hidden_states, self.lm_head).float()
        return logits

    @torch.inference_mode()
    def prefill(self, input_ids: torch.LongTensor):
        logits = self.inference(input_ids=input_ids, position_ids=self.get_ctx(input_ids))
        return logits

    @torch.inference_mode()
    def layer_compute(self, 
            buffer,
            layer_idx :int, 
            hidden_states: torch.FloatTensor, 
            position_ids: torch.LongTensor,
            kv_cache: KV_Cache):

        residual = hidden_states
        bsz, q_len, _ = hidden_states.size()
        print("hidden_states shape:", hidden_states.shape )
        query_states, key_states, value_states = self.pre_attention_compute(
            hidden_states,
            buffer,
            self.num_heads,
            self.num_key_value_heads,
            self.head_dim
        )
        kvlen = key_states.shape[1]
        if isinstance(kv_cache, KV_Cache):
            #print("query_states shape:", query_states.shape)
            print(f"q_len:{q_len} == kv_len:{kvlen}")
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
            k_cache, v_cache, kv_offset = kv_cache.update_kv_cache(key_states, value_states, layer_idx)
            hidden_states = flash_attn_with_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache.transpose(1, 2),
                v_cache=v_cache.transpose(1, 2),
                k = key_states.transpose(1, 2) if q_len == 1 else None,
                v = value_states.transpose(1, 2) if q_len == 1 else None,
                cache_seqlens=kv_offset,
                causal=True
            )
        elif isinstance(kv_cache, MOBAKV):
            if q_len!=1:
                print(f"q_len{q_len} == kv_len{kvlen}, prefill phase")
                print(f"Prefilling KV for layer: {layer_idx}")
                query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
                k_cache,v_cache=kv_cache.prefill_kv_cache(key_states, value_states, layer_idx)
                self_k_cache, self_v_cache, moba_k_cache, moba_v_cache = kv_cache.collect_kv(layer_idx, query_states)
                kv_offset = kv_cache.get_kv_len()

                # 将self_k_cache和moba_k_cache拼接得到k_cache，v_cache同理
                k_cache = torch.cat([self_k_cache, moba_k_cache], dim=2)  # [bsz, num_kv_heads, self_chunk_size + moba_chunk_size, head_dim]
                v_cache = torch.cat([self_v_cache, moba_v_cache], dim=2)  # [bsz, num_kv_heads, self_chunk_size + moba_chunk_size, head_dim]
                
                hidden_states = flash_attn_with_kvcache(
                    q=query_states.transpose(1, 2),
                    k_cache=k_cache.transpose(1, 2),
                    v_cache=v_cache.transpose(1, 2),
                    k = key_states.transpose(1, 2) if q_len == 1 else None,
                    v = value_states.transpose(1, 2) if q_len == 1 else None,
                    cache_seqlens=kv_offset,
                    causal=True
                )
            else:
                print(f"q_len:{q_len} == kv_len:{kvlen}")
                query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
                k_cache, v_cache, kv_offset = kv_cache.update_kv_cache(key_states, value_states, layer_idx)
                hidden_states = flash_attn_with_kvcache(
                    q=query_states.transpose(1, 2),
                    k_cache=k_cache.transpose(1, 2),
                    v_cache=v_cache.transpose(1, 2),
                    k = key_states.transpose(1, 2) if q_len == 1 else None,
                    v = value_states.transpose(1, 2) if q_len == 1 else None,
                    cache_seqlens=kv_offset,
                    causal=True
                )
        elif isinstance(kv_cache, RKV):
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
            k_cache, v_cache, kv_offset = kv_cache.update_kv_cache(query_states, key_states, value_states, layer_idx)
            hidden_states = flash_attn_with_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache.transpose(1, 2),
                v_cache=v_cache.transpose(1, 2),
                k = key_states.transpose(1, 2) if q_len == 1 else None,
                v = value_states.transpose(1, 2) if q_len == 1 else None,
                cache_seqlens=kv_offset,
                causal=True
            )
        elif isinstance(kv_cache, SnapKV):
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, position_ids)
            k_cache, v_cache, kv_offset = kv_cache.update_kv_cache(query_states, key_states, value_states, layer_idx)
            hidden_states = flash_attn_with_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache.transpose(1, 2),
                v_cache=v_cache.transpose(1, 2),
                k = key_states.transpose(1, 2) if q_len == 1 else None,
                v = value_states.transpose(1, 2) if q_len == 1 else None,
                cache_seqlens=kv_offset,
                causal=True
            )
        else:
            raise ValueError(f"Invalid attention mode {self.attn_mode}")

        hidden_states = hidden_states.reshape(bsz, q_len, self.hidden_size)
        hidden_states = self.post_attention_compute(hidden_states, residual, buffer)
        
        return hidden_states


