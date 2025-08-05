export CUDA_VISIBLE_DEVICES=3

python3 code/main.py \
--model_name Qwen/Qwen3-8B \
--dataset_name data/aime24_8/aime24_3.jsonl \
--dataset math \
--model_family qwen3 \
--output_dir outputs/qwen3-8B-aime24-moba-3.jsonl \
--method  moba \
--max_length 32768 \
--bsz 2 \