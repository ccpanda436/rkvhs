export CUDA_VISIBLE_DEVICES=6

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/Sky-T1-32B-Preview \
--dataset_name /tmp/zefan/RKV-HS/data/aime24_8/aime24_6.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/Sky-T1-32B-Preview-fullkv-aime24-6.jsonl \
--method full \
--max_length 32768 \
--bsz 2