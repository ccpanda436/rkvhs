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
from tqdm import tqdm
import threading
from queue import Queue
from datetime import datetime
from argparse import ArgumentParser, Namespace
import random
import numpy as np
from transformers import AutoTokenizer, Qwen3ForCausalLM
import flashinfer
from myllama import Llama
from qwen2 import Qwen2
from qwen3 import Qwen3
import json
from kv_cache import KV_Cache, RKV, SnapKV
from datasets import load_dataset

prefix_math='''You are solving mathematics problems.

Please think step by step.

Important: Always end your solution with the final answer in this format:

\\[
\\boxed{your_answer_here}
\\]

The entire answer should be contained completely within the \\boxed{} command.'''

prefix_gpqa='''You are solving science problems.

Please think step by step.

Important: Always end your solution with the final answer in this format:

\\[
\\boxed{your_answer_here}
\\]

The entire answer should be contained completely within the \\boxed{} command.'''

template="""<think>
{ctx}
</think>"""
template_qwen3="""<|im_start|>
{ctx}<|im_end|><|im_start|>
<think>
"""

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
    def __init__(self, model_name="/tmp/zefan/models/DeepSeek-R1-Distill-Llama-8B", model_family="", output_dir="", temperature=0.6, top_p=0.95, attn_mode="full", max_len=32000, batch_size=2, budget=1024, mix_alpha=0.07):
        self.model_family = model_family
        self.output_dir = output_dir
        self.temperature = temperature
        self.top_p = top_p
        self.bsz = batch_size
        self.mix_alpha = mix_alpha
        self.attn_mode = attn_mode
        self.device = "cuda:0"
        # 注册MoBA注意力
        if attn_mode == "moba":
            from moba import register_moba, MoBAConfig
            register_moba(MoBAConfig(moba_chunk_size=512, moba_topk=4))
        if model_family == "llama":
            self.model = Llama(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        elif model_family == "qwen2":
            self.model = Qwen2(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
        elif model_family == "qwen3":
            self.model = Qwen3(model_name=model_name, attn_mode=attn_mode, max_length=max_len)
            #self.model=Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-8B")
        else:
            raise ValueError(f"Unsupported model family: {model_family}")
        self.budget = budget
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.maybe_eos_token = [self.tokenizer.eos_token_id]
        self.fwd_stream = torch.get_device_module(self.device).Stream()
        self.in_queue = Queue(maxsize=1)
        self.out_queue = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.forward_thread = threading.Thread(target=self.forward_thread_func)
        self.forward_thread.start()
        if self.attn_mode == "rkv":
            print("rkv")
            self.evict_stream = torch.get_device_module(self.device).Stream()
            self.in_queue_evict = Queue(maxsize=1)
            self.out_queue_evict = Queue(maxsize=1)
            self.stop_event_evict = threading.Event()
            self.forward_thread_evict = threading.Thread(target=self.forward_thread_evict_func)
            self.forward_thread_evict.start()
            self.kv_cache = RKV(
                self.model.config,
                batch_size=batch_size,
                budget=self.budget,
                mix_alpha=self.mix_alpha
            )
            self.kv_cache.eviction_pos -= 1
        elif self.attn_mode == "snapkv":
            self.evict_stream = torch.get_device_module(self.device).Stream()
            self.in_queue_evict = Queue(maxsize=1)
            self.out_queue_evict = Queue(maxsize=1)
            self.stop_event_evict = threading.Event()
            self.forward_thread_evict = threading.Thread(target=self.forward_thread_evict_func)
            self.forward_thread_evict.start()
            self.kv_cache = SnapKV(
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
        self.prefill_time = 0.0
        self.prefill_tokens = 0
        self.decoding_time = 0.0
        self.decoding_tokens = 0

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
        import time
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
            self.kv_cache.cache_seqlens = cache_seqlens.to(self.device)
            # 统计prefill阶段
            prefill_start = time.time()
            logits = self.model.inference(input_ids=input_ids.to(self.device), position_ids=self.get_ctx(input_ids), kv_cache=self.kv_cache)
            prefill_end = time.time()
            prefill_tokens = input_ids.numel()
            self.prefill_time += (prefill_end - prefill_start)
            self.prefill_tokens += prefill_tokens
            next_token = sample_token(logits[:, -1, :], temperature=self.temperature, top_p=self.top_p)
            for j in range(bsz):
                ret[j].append(next_token[j].item())
            done = [False] * bsz
            while True:
                # 统计decoding阶段
                decoding_start = time.time()
                self.in_queue.put((0, next_token))
                token_cpu = next_token.to("cpu")
                cur_kv_offset = self.kv_cache.get_kv_len().to("cpu")
                if isinstance(self.kv_cache, RKV) or isinstance(self.kv_cache, SnapKV):
                    self.in_queue_evict.put(0)
                for j in range(bsz):
                    if not done[j]:
                        ret[j].append(token_cpu[j].item())
                        if self.is_eos(token_cpu[j]) or cur_kv_offset[j] == self.model.max_length - 1:
                            cur_kv_offset[j] = 0
                            done[j] = True
                            progress_bar.update(1)
                    else:
                        cur_kv_offset[j] = 0
                _, next_token = self.out_queue.get()
                self.kv_cache.inc_offset()
                self.kv_cache.kv_offset *= (cur_kv_offset != 0).to(torch.int32).to(self.device)
                if isinstance(self.kv_cache, RKV) or isinstance(self.kv_cache, SnapKV):
                    self.out_queue_evict.get()
                    self.kv_cache.real_offset *= (cur_kv_offset != 0).to(torch.int32).to(self.device)
                    self.kv_cache.real_offset[self.kv_cache.need_compress] = self.kv_cache.budget
                decoding_end = time.time()
                self.decoding_time += (decoding_end - decoding_start)
                self.decoding_tokens += bsz
                if all(done):
                    break
            with open(self.output_dir, "a") as f:
                for j in range(len(batch)):  # 使用实际batch大小而不是bsz
                    pred = self.tokenizer.decode(ret[j])
                    f.write(json.dumps({'pred': pred, "output_len": len(ret[j])}, ensure_ascii=False) + "\n")

        self.stop_event.set()
        self.forward_thread.join()
        if self.attn_mode != "full":
            self.stop_event_evict.set()
            self.forward_thread_evict.join()
        progress_bar.close()
        # 打印吞吐量
        if self.prefill_time > 0:
            print(f"Prefill阶段吞吐量: {self.prefill_tokens / self.prefill_time:.2f} tokens/s, 总token数: {self.prefill_tokens}, 总耗时: {self.prefill_time:.2f}s")
        if self.decoding_time > 0:
            print(f"Decoding阶段吞吐量: {self.decoding_tokens / self.decoding_time:.2f} tokens/s, 总token数: {self.decoding_tokens}, 总耗时: {self.decoding_time:.2f}s")


def parse_args() -> Namespace:
    p = ArgumentParser()
    p.add_argument("--model_name", type=str, default="/tmp/zefan/models/")
    p.add_argument("--model_family", type=str, default="llama")
    p.add_argument("--dataset", type=str, default="")
    # p.add_argument("--dataset_type", type=str, default="")
    p.add_argument("--dataset_name", type=str, default="")
    # p.add_argument("--dataset_dir", type=str, default="")
    p.add_argument("--output_dir", type=str, default="")
    p.add_argument("--bsz", type=int, default=5)
    p.add_argument("--max_length", type=int, default=32000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--method", type=str, default="full")
    p.add_argument("--max_samples", type=int, default=99999)
    p.add_argument("--budget", type=int, default=-1)
    p.add_argument("--mix_alpha", type=float, default=0.07)

    
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    # assert (args.dataset_name == "" and args.dataset_dir != "") or (args.dataset_name != "" and args.dataset_dir == ""), "dataset_name and dataset_dir cannot be both empty or both specified"
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    bsz = args.bsz
    template=model2template[args.model_family]
    engine = StaticEngine(model_name=args.model_name, model_family=args.model_family, output_dir=args.output_dir, attn_mode=args.method, max_len=args.max_length, batch_size=bsz, budget=args.budget, mix_alpha=args.mix_alpha)
    
    if "data/" in args.dataset_name:
        dataset = []
        with open(args.dataset_name, "r") as f:
            for line in f.readlines():
                dataset.append(json.loads(line.strip()))
    elif args.dataset in ["gpqa", "math", "aime24", "aime25"]:
        name2id = {
            "gpqa": "hendrydong/gpqa_diamond",
            "math": "HuggingFaceH4/MATH-500",
            "aime24": "hendrydong/aime24",
            "aime25": "math-ai/AIME25"
        }
        dataset = load_dataset(name2id[args.dataset], split="test")
    
    tokenized_prompts = []
    gold_answers = []
    if "gpqa" in args.dataset: prefix = prefix_gpqa
    elif "aime" in args.dataset: prefix = prefix_math
    elif "math" in args.dataset: prefix = prefix_math
    else: raise ValueError(f"{args.dataset_name} is not supported.")
    
    for i in range(min(args.max_samples, len(dataset))):
        input_text = template.format(ctx=prefix + dataset[i]['problem'])
        input_ids = engine.tokenizer.encode(input_text, return_tensors="pt", add_special_tokens=False)
        tokenized_prompts.append(input_ids)
        # 收集标准答案
        if 'answer' in dataset[i]:
            gold_answers.append(str(dataset[i]['answer']).strip())
        elif 'solution' in dataset[i]:
            gold_answers.append(str(dataset[i]['solution']).strip())
        else:
            gold_answers.append("")
    engine.serve(tokenized_prompts)

    # 评测准确率
    import re
    preds = []
    with open(args.output_dir, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            pred = obj.get('pred', '')
            # 提取所有 \boxed{...} 内容
            matches = re.findall(r"\\boxed\{([^}]*)\}", pred)
            if matches:
                # 如果有多个 \boxed{}，取最后一个（通常是最终答案）
                ans = matches[-1].strip()
            else:
                ans = ""
            preds.append(ans)
    # 计算准确率
    correct = 0
    total = min(len(gold_answers), len(preds))
    for i in range(total):
        if preds[i] == gold_answers[i]:
            correct += 1
    acc = correct / total if total > 0 else 0.0
    print(f"准确率: {acc*100:.2f}% ({correct}/{total})")