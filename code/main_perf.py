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


import os
import sys
import torch
import time
from tqdm import tqdm
import gc
import threading
from queue import Queue
from datetime import datetime
from argparse import ArgumentParser, Namespace
import random
import numpy as np
from transformers import AutoTokenizer
import flashinfer
from llama import Llama
from qwen import Qwen
import json
from kv_cache import KV_Cache, R1KV
from datasets import load_dataset

prefix='''You are solving mathematics problems.

Please think step by step.

Important: Always end your solution with the final answer in this format:

\\[
\\boxed{your_answer_here}
\\]

The entire answer should be contained completely within the \\boxed{} command.'''

template="<｜begin▁of▁sentence｜><｜User｜>{ctx}<｜Assistant｜><think>\n"

@torch.inference_mode()
def sample_token(logits: torch.Tensor, temperature=0.6, top_p=0.95, top_k=-1):
    if temperature == 0.0:
        token = logits.argmax(dim=-1, keepdim=True)
    else:
        if temperature != 1.0:
            logits = logits / temperature
        assert top_k == -1
        probs = logits.softmax(dim=-1)
        token = flashinfer.sampling.top_p_sampling_from_probs(probs=probs, top_p=top_p)
        token = token.unsqueeze(-1)
    return token

class StaticEngine:
    def __init__(self, model_name="/tmp/zefan/models/DeepSeek-R1-Distill-Llama-8B", model_family="", output_dir="", temperature=0.6, top_p=0.95, attn_mode="full", max_len=32000, batch_size=2, budget=1024):

        # Add metrics tracking
        self.metrics = {
            "total_tokens": 0,
            "total_time": 0,
            "memory_usage": [],
            "per_token_latencies": []
        }

        self.model_family = model_family
        self.output_dir = output_dir
        self.temperature = temperature
        self.top_p = top_p
        self.bsz = batch_size
        self.attn_mode = attn_mode
        self.device = "cuda:0"
        if self.model_family == "llama":
            self.model = Llama(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        elif self.model_family == "qwen":
            self.model = Qwen(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        else:
            raise ValueError(f"Unsupported model family: {self.model_family}")
        self.budget = budget
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.maybe_eos_token = [self.tokenizer.eos_token_id]
        self.fwd_stream = torch.get_device_module(self.device).Stream()
        self.in_queue = Queue(maxsize=1)
        self.out_queue = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.forward_thread = threading.Thread(target=self.forward_thread_func)
        self.forward_thread.start()
        if self.attn_mode != "full":
            self.evict_stream = torch.get_device_module(self.device).Stream()
            self.in_queue_evict = Queue(maxsize=1)
            self.out_queue_evict = Queue(maxsize=1)
            self.stop_event_evict = threading.Event()
            self.forward_thread_evict = threading.Thread(target=self.forward_thread_evict_func)
            self.forward_thread_evict.start()
            self.kv_cache = R1KV(
                self.model.config,
                batch_size=batch_size,
                budget=self.budget,
            )
            self.kv_cache.eviction_pos -= 1
        else:
            self.kv_cache = KV_Cache(
                self.model.config,
                batch_size=batch_size,
                max_length=self.model.max_length
            )
        self.mempool = torch.cuda.graphs.graph_pool_handle()
        static_input_ids = torch.full((self.bsz, 1), 1225, dtype=torch.long, device=self.device)
        static_position_ids = torch.full((self.bsz, 1), 1225, dtype=torch.long, device=self.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                logits = self.model.inference(input_ids=static_input_ids, position_ids=static_position_ids, kv_cache=self.kv_cache)
            s.synchronize()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.mempool):
            logits = self.model.inference(input_ids=static_input_ids, position_ids=static_position_ids, kv_cache=self.kv_cache)        
        def run(input_ids, position_ids):
            static_input_ids.copy_(input_ids)
            static_position_ids.copy_(position_ids)
            graph.replay()
            return logits.clone()
        self.model_launch = run

    def get_ctx(self, input_ids: torch.LongTensor):
        input_len = input_ids.size(1)
        past_len = self.kv_cache.get_kv_len()
        position_ids = past_len[:, None].long() + torch.arange(input_len, device=self.device).long()
        return position_ids

    def is_eos(self, input_ids: torch.Tensor):
        return input_ids.item() in self.maybe_eos_token

    def forward_thread_func(self):
        while not self.stop_event.is_set():
            try:
                step, current_token = self.in_queue.get(timeout=0.1)
            except Exception:
                continue

            with torch.cuda.stream(self.fwd_stream):
                logits = self.model_launch(current_token, self.get_ctx(current_token))
                new_token = sample_token(logits[:, -1, :], temperature=self.temperature, top_p=self.top_p, top_k=-1)
            self.fwd_stream.synchronize()
            self.out_queue.put((step, new_token))

    def forward_thread_evict_func(self):
        while not self.stop_event_evict.is_set():
            try:
                step = self.in_queue_evict.get(timeout=0.1)
            except Exception:
                continue
            with torch.cuda.stream(self.evict_stream):
                self.kv_cache.detect_compress()
                for layer_idx in range(self.kv_cache.num_layers):
                    while True:
                        if self.model.layer_flags[layer_idx]:
                            self.kv_cache.evict_layer(layer_idx)
                            break

            self.evict_stream.synchronize()
            self.out_queue_evict.put(step)

    def serve(self, tokenized_prompts):
        # assert len(tokenized_prompts) % self.bsz == 0
        progress_bar = tqdm(range(len(tokenized_prompts)))
        num_reqs = len(tokenized_prompts)

      
        # Record baseline memory before generation
        gc.collect()
        torch.cuda.empty_cache()
        baseline_memory = torch.cuda.memory_allocated() / (1024 ** 3)  # Convert to GB

        total_start_time = time.time()

        for i in range((len(tokenized_prompts) + self.bsz -1) // self.bsz):
            ret = [[] for _ in range(self.bsz)]
            batch = []
            for j in range(min(self.bsz, num_reqs - i * self.bsz)):
                batch.append(tokenized_prompts[i * self.bsz + j])
            cache_seqlens = torch.tensor([x.shape[-1] for x in batch], dtype=torch.int32)
            max_len = cache_seqlens.max()
            input_ids = torch.cat(
                    [
                        torch.cat(
                            [x, torch.zeros(1, max_len - x.shape[1], dtype=x.dtype)],
                            dim=1
                        ) for x in batch
                    ]
                )
            self.model.cache_seqlens = cache_seqlens.to(self.device)
            bsz = input_ids.shape[0]
            self.kv_cache.clear()

            
            # Prefill phase timing
            prefill_start = time.time()
            logits = self.model.inference(input_ids=input_ids.to(self.device), position_ids=self.get_ctx(input_ids), kv_cache=self.kv_cache)
            next_token = sample_token(logits[:, -1, :], temperature=self.temperature, top_p=self.top_p)
            prefill_time = time.time() - prefill_start
            
            # Track tokens from prefill
            tokens_in_prefill = input_ids.shape[1] * bsz
            self.metrics["total_tokens"] += tokens_in_prefill
            
            # Record memory after KV cache initialization
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # Convert to GB
            self.metrics["memory_usage"].append(peak_memory)
            

            logits = self.model.inference(input_ids=input_ids.to(self.device), position_ids=self.get_ctx(input_ids), kv_cache=self.kv_cache)
            next_token = sample_token(logits[:, -1, :], temperature=self.temperature, top_p=self.top_p)
            for j in range(bsz):
                ret[j].append(next_token[j].item())
            done = [False] * bsz

            # 新增代码：解码阶段计时变量
            token_times = []
            tokens_generated = 0

            while True:
                # 新增代码：每个token生成的开始时间
                token_start = time.time()

                self.in_queue.put((0, next_token))
                token_cpu = next_token.to("cpu")
                cur_kv_offset = self.kv_cache.get_kv_len().to("cpu")
                if isinstance(self.kv_cache, R1KV):
                    self.in_queue_evict.put(0)


                new_tokens = 0
                for j in range(bsz):
                    if not done[j]:
                        ret[j].append(token_cpu[j].item())
                        new_tokens += 1
                        if cur_kv_offset[j] == self.model.max_length - 1:
                            cur_kv_offset[j] = 0
                            done[j] = True
                            progress_bar.update(1)
                    else:
                        cur_kv_offset[j] = 0




                _, next_token = self.out_queue.get()
                self.kv_cache.inc_offset()
                self.kv_cache.kv_offset *= (cur_kv_offset != 0).to(torch.int32).to(self.device)
                if isinstance(self.kv_cache, R1KV):
                    self.out_queue_evict.get()
                    self.kv_cache.real_offset *= (cur_kv_offset != 0).to(torch.int32).to(self.device)
                    self.kv_cache.real_offset[self.kv_cache.need_compress] = self.kv_cache.budget

                # 新增代码：计算token生成时间
                token_end = time.time()
                token_time = token_end - token_start
                
                # 新增代码：只计算活跃的token（排除已完成序列的）
                if new_tokens > 0:
                    tokens_generated += new_tokens
                    token_latency = token_time / new_tokens
                    self.metrics["per_token_latencies"].append(token_latency)

                if all(done):
                    break

            # 新增代码：更新总生成token数
            self.metrics["total_tokens"] += tokens_generated
                
            with open(self.output_dir, "a") as f:
                for j in range(bsz):
                    pred = self.tokenizer.decode(ret[j])
                    f.write(json.dumps({'pred': pred}, ensure_ascii=False) + "\n")

        # 新增代码：记录总结束时间和计算总时间
        total_end_time = time.time()
        self.metrics["total_time"] = total_end_time - total_start_time

        
        # 新增代码：计算并打印指标
        total_tokens = self.metrics["total_tokens"]
        total_time = self.metrics["total_time"]
        throughput = total_tokens / total_time
        avg_token_latency = np.mean(self.metrics["per_token_latencies"]) if self.metrics["per_token_latencies"] else 0
        
        # 新增代码：内存节省计算
        if isinstance(self.kv_cache, R1KV):
            memory_savings = f"Using R1KV with {self.attn_mode} mode"
        else:
            memory_savings = "Using full attention (no savings)"
            
        print(f"Throughput: {throughput:.2f} tokens/sec")
        print(f"Per-token Latency: {avg_token_latency*1000:.2f} ms")
        print(f"Peak Memory Usage: {max(self.metrics['memory_usage']):.2f} GB")
        print(f"Memory Mode: {memory_savings}")

        self.stop_event.set()
        self.forward_thread.join()
        progress_bar.close()


def parse_args() -> Namespace:
    p = ArgumentParser()
    p.add_argument("--model_name", type=str, default="/tmp/zefan/models/")
    p.add_argument("--model_family", type=str, default="llama")
    p.add_argument("--dataset_name", type=str, default="/tmp/zefan/datasets/MATH-500")
    p.add_argument("--output_dir", type=str, default="")
    p.add_argument("--bsz", type=int, default=5)
    p.add_argument("--max_length", type=int, default=32000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--method", type=str, default="full")
    p.add_argument("--max_samples", type=int, default=99999)
    p.add_argument("--budget", type=int, default=-1)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    bsz = args.bsz
    engine = StaticEngine(model_name=args.model_name, model_family=args.model_family, output_dir=args.output_dir, attn_mode=args.method, max_len=args.max_length, batch_size=bsz, budget=args.budget)
    # dataset = load_dataset(args.dataset_name, split="test")
    dataset = []
    with open(args.dataset_name, "r") as f:
        for line in f.readlines():
            dataset.append(json.loads(line.strip()))
    tokenized_prompts = []

    for i in range(min(args.max_samples, len(dataset))):
        input_text = template.format(ctx=prefix + dataset[i]['problem'])
        input_ids = engine.tokenizer.encode(input_text, return_tensors="pt", add_special_tokens=False)
        tokenized_prompts.append(input_ids)

    engine.serve(tokenized_prompts)