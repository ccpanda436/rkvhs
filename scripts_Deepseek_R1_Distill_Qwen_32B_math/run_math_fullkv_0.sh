export CUDA_VISIBLE_DEVICES=0

python3 code/main.py \
--model_name Qwen/Qwen3-8B \
--dataset_name data/math_5/math_1.jsonl \
--dataset math \
--model_family qwen3 \
--output_dir outputs/DeepSeek-R1-Distill-Qwen-8B-fullkv-math-1.jsonl \
--method full \
--max_length 8192 \
--bsz 4