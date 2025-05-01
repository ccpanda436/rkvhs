export CUDA_VISIBLE_DEVICES=4

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Qwen-32B \
--dataset_name /tmp/zefan/RKV-HS/data/math_5/math_4.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/DeepSeek-R1-Distill-Qwen-32B-fullkv-math-4.jsonl \
--method full \
--max_length 16384 \
--bsz 4