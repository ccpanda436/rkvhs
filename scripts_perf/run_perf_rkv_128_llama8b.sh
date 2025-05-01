export CUDA_VISIBLE_DEVICES=4

python3 /tmp/zefan/RKV-HS/code/main_perf.py \
--model_name /tmp/zefan/models/DeepSeek-R1-Distill-Llama-8B \
--dataset_name /tmp/zefan/RKV-HS/data/input_128.jsonl \
--model_family llama \
--output_dir /tmp/zefan/outputs/DS-R-D-Llama-8B-rkv-128-32768.jsonl \
--max_samples 1280 \
--budget 128 \
--method rkv \
--max_length 32768 \
--bsz 1280