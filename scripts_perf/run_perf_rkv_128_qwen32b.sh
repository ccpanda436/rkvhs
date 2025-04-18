export CUDA_VISIBLE_DEVICES=7

python3 /tmp/zefan/RKV-HS/code/main_perf.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Qwen-32B \
--dataset_name /tmp/zefan/RKV-HS/data/input_70.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/DS-R-D-Qwen-32B-rkv-70-32768.jsonl \
--max_samples 128 \
--budget 128 \
--method rkv \
--max_length 32768 \
--bsz 12w8