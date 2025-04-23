export CUDA_VISIBLE_DEVICES=5

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/Sky-T1-32B-Preview \
--dataset_name /tmp/zefan/RKV-HS/data/aime24.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/Sky-T1-32B-Preview-RKV-aime24-1024.jsonl \
--max_samples 35 \
--budget 1024 \
--method rkv \
--max_length 16384 \
--bsz 35