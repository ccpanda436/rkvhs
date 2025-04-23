export CUDA_VISIBLE_DEVICES=4

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/Sky-T1-32B-Preview \
--dataset_name /tmp/zefan/RKV-HS/data/aime24.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/Sky-T1-32B-Preview-fullkv-aime24.jsonl \
--max_samples 35 \
--method fullkv \
--max_length 16384 \
--bsz 35