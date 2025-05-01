export CUDA_VISIBLE_DEVICES=4

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Qwen-32B \
--dataset_name /tmp/zefan/RKV-HS/data/aime24_8/aime24_4.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/DeepSeek-R1-Distill-Qwen-32B-fullkv-aime24-4.jsonl \
--method full \
--max_length 32768 \
--bsz 2