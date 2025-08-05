################################################################################
# DO NOT DISTRIBUTE (POC: Zefan Cai, Cheng Luo, Ke Wan, Yucheng Li, Yikai Zhang)
# 
# Copyright 2025 ByteDance Ltd. and/or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
# http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

import os
import sys
import torch
from tqdm import tqdm
import threading
from queue import Queue
from datetime import datetime
import time
from argparse import ArgumentParser, Namespace
import random
import numpy as np
from transformers import AutoTokenizer
import flashinfer
from llama import Llama
from qwen2 import Qwen2
from qwen3 import Qwen3
import json
from kv_cache import KV_Cache, RKV, SnapKV,MOBAKV
from datasets import load_dataset

prefix='''You are solving mathematics problems.

Please think step by step.

Important: Always end your solution with the final answer in this format:

\\boxed{your_answer_here} \\] The entire answer should be contained completely within the \\boxed{} command.'''

template="<｜begin▁of▁sentence｜><｜User｜>{ctx}<｜Assistant｜><think>\n"
template_qwen3="<｜begin▁of▁sentence｜><|im_start|><｜User｜>{ctx}<|im_end|><|im_start|><｜Assistant｜><think>\n"

model2template = {
    "llama": template,
    "qwen2": template,
    "qwen3": template_qwen3
}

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
    def __init__(self, model_name="/tmp/zefan/models/DeepSeek-R1-Distill-Llama-8B", 
                 model_family="", output_dir="", metrics_dir="", csv_dir="", temperature=0.6, top_p=0.95, 
                 attn_mode="full", max_len=32000, batch_size=2, budget=1024, 
                 mix_alpha=0.07, profiling=False):
        self.model_family = model_family
        self.output_dir = output_dir
        self.metrics_dir = metrics_dir
        self.csv_dir = csv_dir
        self.temperature = temperature
        self.top_p = top_p
        self.bsz = batch_size
        self.mix_alpha = mix_alpha
        self.attn_mode = attn_mode
        self.device = "cuda:0"
        
        # Performance metrics
        self.profiling = profiling
        self.task_start_time = None
        self.task_end_time = None
        self.token_generation_times = []
        self.total_tokens_generated = 0
        
        if model_family == "llama":
            self.model = Llama(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        elif model_family == "qwen2":
            self.model = Qwen2(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        elif model_family == "qwen3":
            self.model = Qwen3(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        else:
            raise ValueError(f"Unsupported model family: {model_family}")

        self.budget = budget
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.maybe_eos_token = []
        # self.maybe_eos_token = [self.tokenizer.eos_token_id]
        
        self.fwd_stream = torch.get_device_module(self.device).Stream()
        self.in_queue = Queue(maxsize=1)
        self.out_queue = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.forward_thread = threading.Thread(target=self.forward_thread_func)
        self.forward_thread.start()

        if self.attn_mode == "rkv":
            self.evict_stream = torch.get_device_module(self.device).Stream()
            self.in_queue_evict = Queue(maxsize=1)
            self.out_queue_evict = Queue(maxsize=1)
            self.stop_event_evict = threading.Event()
            self.forward_thread_evict = threading.Thread(target=self.forward_thread_evict_func)
            self.forward_thread_evict.start()

            self.kv_cache = RKV(
                self.model.config, batch_size=batch_size, budget=self.budget, mix_alpha=self.mix_alpha
            )
            self.kv_cache.eviction_pos -= 1
            if profiling:
                self.kv_cache.profiling_enabled = True
                
        elif self.attn_mode == "snapkv":
            self.evict_stream = torch.get_device_module(self.device).Stream()
            self.in_queue_evict = Queue(maxsize=1)
            self.out_queue_evict = Queue(maxsize=1)
            self.stop_event_evict = threading.Event()
            self.forward_thread_evict = threading.Thread(target=self.forward_thread_evict_func)
            self.forward_thread_evict.start()

            self.kv_cache = SnapKV(
                self.model.config, batch_size=batch_size, budget=self.budget,
            )
            self.kv_cache.eviction_pos -= 1
            if profiling:
                self.kv_cache.profiling_enabled = True

        elif self.attn_mode == "moba":
            print("moba kv cache")
            self.kv_cache = MOBAKV(
                self.model.config, batch_size=batch_size, budget=self.budget, mix_alpha=self.mix_alpha
            )
                
        else:
            self.kv_cache = KV_Cache(
                self.model.config, batch_size=batch_size, max_length=self.model.max_length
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
        print("serve")
        # Start timing the entire task
        self.task_start_time = time.time()
        
        assert len(tokenized_prompts) % self.bsz == 0
        progress_bar = tqdm(range(len(tokenized_prompts)))
        num_reqs = len(tokenized_prompts)

        for i in range((len(tokenized_prompts) + self.bsz -1) // self.bsz):
            ret = [[] for _ in range(self.bsz)]
            batch = []
            
            for j in range(min(self.bsz, num_reqs - i * self.bsz)):
                batch.append(tokenized_prompts[i * self.bsz + j])
                
            cache_seqlens = torch.tensor([x.shape[-1] for x in batch], dtype=torch.int32)
            max_len = cache_seqlens.max()
            
            input_ids = torch.cat(
                [torch.cat(
                    [x, torch.zeros(1, max_len - x.shape[1], dtype=x.dtype)], dim=1
                ) for x in batch]
            )
            
            self.model.cache_seqlens = cache_seqlens.to(self.device)
            bsz = input_ids.shape[0]
            
            self.kv_cache.clear()
            self.kv_cache.cache_seqlens = cache_seqlens.to(self.device)
            
            logits = self.model.inference(
                input_ids=input_ids.to(self.device),
                position_ids=self.get_ctx(input_ids),
                kv_cache=self.kv_cache
            )
            
            next_token = sample_token(
                logits[:, -1, :], temperature=self.temperature, top_p=self.top_p
            )
            
            for j in range(bsz):
                ret[j].append(next_token[j].item())

                
            done = [False] * bsz
            
            print("go on")
            num=0
            while True:
                #print(f"num:",num)
                num+=1
                token_start_time = time.time()
                
                self.in_queue.put((0, next_token))
                token_cpu = next_token.to("cpu")
                cur_kv_offset = self.kv_cache.get_kv_len().to("cpu")
        
                
                if isinstance(self.kv_cache, RKV) or isinstance(self.kv_cache, SnapKV):
                    self.in_queue_evict.put(0)
                    
                for j in range(bsz):
                    if not done[j]:
                        ret[j].append(token_cpu[j].item())
                        #print(f"cur_kv_offset[j]:", cur_kv_offset[j])
                        #print("ret[j]:", ret[j])
                        if self.is_eos(token_cpu[j]) or cur_kv_offset[j] == self.model.max_length - 1:
                            cur_kv_offset[j] = 0
                            done[j] = True
                            progress_bar.update(1)
                    else:
                        cur_kv_offset[j] = 0
                        
                _, next_token = self.out_queue.get()
                token_end_time = time.time()
                
                # Track token generation time
                self.token_generation_times.append(token_end_time - token_start_time)
                self.total_tokens_generated += sum(1 for d in done if not d)
                
                self.kv_cache.inc_offset()
                self.kv_cache.kv_offset *= (cur_kv_offset != 0).to(torch.int32).to(self.device)
                
                if isinstance(self.kv_cache, RKV) or isinstance(self.kv_cache, SnapKV):
                    self.out_queue_evict.get()
                    self.kv_cache.real_offset *= (cur_kv_offset != 0).to(torch.int32).to(self.device)
                    self.kv_cache.real_offset[self.kv_cache.need_compress] = self.kv_cache.budget
                    
                if all(done):
                    break


            print("go on 1")
            with open(self.output_dir, "a") as f:
                for j in range(bsz):
                    pred = self.tokenizer.decode(ret[j])
                    f.write(json.dumps({'pred': pred, "output_len": len(ret[j])}, ensure_ascii=False) + "\n")

        # End timing the task
        self.task_end_time = time.time()
        
        # Generate and print performance metrics
        self.print_performance_metrics()
        
        # Clean up
        self.stop_event.set()
        self.forward_thread.join()
        #这个地方moba要另外处理
        if self.attn_mode != "full" and self.attn_mode != "moba":
            self.stop_event_evict.set()
            self.forward_thread_evict.join()
            
        progress_bar.close()
        
    def print_performance_metrics(self):
        """Generate, print, and save performance metrics"""
        metrics = {
            "total_task_time": self.task_end_time - self.task_start_time,
            "total_tokens_generated": self.total_tokens_generated,
            "decoding_times": self.token_generation_times,
            "decoding_throughput": self.total_tokens_generated / sum(self.token_generation_times),
            "total_decoding_time": sum(self.token_generation_times),
            "avg_token_time": sum(self.token_generation_times) / max(1, self.total_tokens_generated),
        }
        
        # # Add KV cache metrics if applicable
        # if self.attn_mode != "full" and hasattr(self.kv_cache, "get_performance_metrics"):
        #     kv_metrics = self.kv_cache.get_performance_metrics()
        #     metrics.update(kv_metrics)
        
        # Print metrics
        print("\n===== Performance Metrics =====")
        print(f"Total task completion time: {metrics['total_task_time']:.4f} seconds")
        print(f"Total tokens generated: {metrics['total_tokens_generated']}")
        print(f"Decoding throughput: {metrics['decoding_throughput']:.2f} tokens/sec")
        print(f"Total decoding time: {metrics['total_decoding_time']:.4f} seconds")
        print(f"Average time per token: {metrics['avg_token_time']:.4f} seconds")
        
        # if self.attn_mode != "full":
        #     print(f"\nKV Cache Compression Metrics:")
        #     print(f"Number of compressions: {metrics.get('compression_count', 0)}")
        #     print(f"Total compression time: {metrics.get('total_compression_time', 0):.4f} seconds")
        #     print(f"Average compression time: {metrics.get('avg_compression_time', 0):.4f} seconds")
            
        #     if 'total_attention_time' in metrics:
        #         print(f"\nCompression Operation Breakdown:")
        #         print(f"Total attention calculation time: {metrics['total_attention_time']:.4f} seconds")
        #         print(f"Average attention calculation time: {metrics['avg_attention_time']:.4f} seconds")
        #         print(f"Total similarity calculation time: {metrics['total_similarity_time']:.4f} seconds")
        #         print(f"Average similarity calculation time: {metrics['avg_similarity_time']:.4f} seconds")
        
        # Save metrics to file
        metrics_file = self.metrics_dir
        
        # Remove the detailed time lists before saving to avoid huge files
        if 'decoding_times' in metrics:
            metrics['decoding_times'] = f"{len(metrics['decoding_times'])} entries (removed from file to save space)"
        if 'compression_times' in metrics:
            metrics['compression_times'] = f"{len(metrics.get('compression_times', []))} entries (removed from file to save space)"
        if 'attention_times' in metrics:
            metrics['attention_times'] = f"{len(metrics.get('attention_times', []))} entries (removed from file to save space)"
        if 'similarity_times' in metrics:
            metrics['similarity_times'] = f"{len(metrics.get('similarity_times', []))} entries (removed from file to save space)"
            
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)
            

        flat_metrics = {
            "decoding_throughput": metrics["decoding_throughput"],
            "total_task_time": metrics['total_task_time'],
            "total_tokens_generated": metrics['total_tokens_generated'],
            "total_decoding_time": metrics['total_decoding_time'],
            "avg_token_time": metrics['avg_token_time'],
            # "compression_count": metrics.get('compression_count', 0),
            # "total_compression_time": metrics.get('total_compression_time', 0),
            # "avg_compression_time": metrics.get('avg_compression_time', 0),
            # "total_attention_time": metrics.get('total_attention_time', 0),
            # "avg_attention_time": metrics.get('avg_attention_time', 0),
            # "total_similarity_time": metrics.get('total_similarity_time', 0),
            # "avg_similarity_time": metrics.get('avg_similarity_time', 0),
        }
        import csv
        with open(self.csv_dir, 'w', newline='') as f:
            writer = csv.writer(f)
            # Write headers
            writer.writerow(flat_metrics.keys())
            # Write values
            writer.writerow(flat_metrics.values())

        print(f"\nDetailed metrics saved to {metrics_file}")

def parse_args() -> Namespace:
    p = ArgumentParser()
    p.add_argument("--model_name", type=str, default="/tmp/zefan/models/")
    p.add_argument("--model_family", type=str, default="llama")
    p.add_argument("--dataset_name", type=str, default="")
    p.add_argument("--dataset_dir", type=str, default="")
    p.add_argument("--output_dir", type=str, default="")
    p.add_argument("--metrics_dir", type=str, default="")
    p.add_argument("--csv_dir", type=str, default="")
    p.add_argument("--bsz", type=int, default=5)
    p.add_argument("--max_length", type=int, default=32000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--method", type=str, default="full")
    p.add_argument("--max_samples", type=int, default=99999)
    p.add_argument("--budget", type=int, default=-1)
    p.add_argument("--mix_alpha", type=float, default=0.07)
    p.add_argument("--profiling", action="store_true", help="Enable detailed profiling of compression operations")
    
    # dataset_name and dataset_dir could not be both empty or full
    
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    bsz = args.bsz
    template = model2template[args.model_family]
    
    engine = StaticEngine(
        model_name=args.model_name,
        model_family=args.model_family,
        output_dir=args.output_dir,
        metrics_dir=args.metrics_dir,
        csv_dir=args.csv_dir,
        attn_mode=args.method,
        max_len=args.max_length,
        batch_size=bsz,
        budget=args.budget,
        mix_alpha=args.mix_alpha,
        profiling=args.profiling
    )
    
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