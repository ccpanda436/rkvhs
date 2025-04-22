export CUDA_VISIBLE_DEVICES=6

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/Sky-T1-32B-Preview \
--dataset_name /tmp/zefan/RKV-HS/data/math.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/Sky-T1-32B-Preview-RKV-math-1536.jsonl \
--max_samples 35 \
--budget 1536 \
--method rkv \
--max_length 16384 \
--bsz 35