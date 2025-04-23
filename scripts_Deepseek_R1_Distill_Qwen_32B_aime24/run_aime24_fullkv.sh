export CUDA_VISIBLE_DEVICES=4

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Qwen \
--dataset_name /tmp/zefan/RKV-HS/data/aime24.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/DeepSeek-R1-Distill-Qwen-fullkv-aime24.jsonl \
--max_samples 35 \
--method fullkv \
--max_length 16384 \
--bsz 35