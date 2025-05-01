#!/bin/bash

# 接受输入参数，设置默认值
CUDA_ID=${1:-1}
BUDGET=${2:-1024}
BSZ=${3:-30}

# 设置CUDA设备
export CUDA_VISIBLE_DEVICES=$CUDA_ID

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Qwen-32B \
--dataset_name /tmp/zefan/RKV-HS/data/aime24.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/DeepSeek-R1-Distill-Qwen-32B-rkv-aime24-${BUDGET}.jsonl \
--budget $BUDGET \
--method rkv \
--max_length 16384 \
--bsz $BSZ