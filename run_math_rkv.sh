export CUDA_VISIBLE_DEVICES=0

python3 code_perf/main.py \
--model_name Qwen/Qwen3-8B \
--dataset_name data/math.jsonl \
--dataset math \
--model_family qwen3 \
--output_dir outputs/Qwen3-8B-rkv-math500-8K.jsonl \
--budget 2048 \
--method rkv \
--max_length 16384 \
--bsz 4