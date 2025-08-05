export CUDA_VISIBLE_DEVICES=0

CUDA_LAUNCH_BLOCKING=1 python3 code_perf/main.py \
--model_name Qwen/Qwen3-8B \
--dataset_name data/math1.jsonl \
--model_family qwen3 \
--output_dir outputs/Qwen3-8B-moba-math-32K.jsonl \
--method moba \
--max_length 8192 \
--bsz 1 \