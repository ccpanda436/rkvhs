export CUDA_VISIBLE_DEVICES=0

python3 code_perf/main.py \
--model_name Qwen/Qwen3-8B \
--dataset_name data/aime24.jsonl \
--model_family qwen3 \
--output_dir outputs/Qwen3-8B-full-aime24-32K.jsonl \
--method full \
--max_length 32768 \
--bsz 2