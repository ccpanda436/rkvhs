export CUDA_VISIBLE_DEVICES=1

python3 code_perf/main.py \
--model_name Qwen/Qwen3-8B \
--dataset_name data/math_5/math_3.jsonl \
--model_family qwen3 \
--output_dir outputs/Qwen3-8B-full-math-16K.jsonl \
--method full \
--max_length 16384 \
--bsz 4