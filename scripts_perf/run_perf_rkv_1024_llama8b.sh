export CUDA_VISIBLE_DEVICES=0

python3 /tmp/zefan/RKV-HS/code/main_perf.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Llama-8B \
--dataset_name /tmp/zefan/RKV-HS/data/input_128.jsonl \
--model_family llama \
--output_dir /tmp/zefan/outputs/DS-R-D-Llama-8B-rkv-128-32768.jsonl \
--max_samples 384 \
--budget 1024 \
--method rkv \
--max_length 32768 \
--bsz 384