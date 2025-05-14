export CUDA_VISIBLE_DEVICES=$1

python3 /tmp/zefan/RKV-HS/code_perf/main.py \
--model_name /tmp/zefan/models/$2 \
--model_family $3 \
--dataset_name /tmp/zefan/RKV-HS/data/input_128.jsonl \
--output_dir /tmp/zefan/outputs_May13/overhead_$2_$3_$4_$5_$6_$7.jsonl \
--metrics_dir /tmp/zefan/outputs_May13/overhead_$2_$3_$4_$5_$6_${7}_metrics.json \
--csv_dir /tmp/zefan/outputs_May13/overhead_$2_$3_$4_$5_$6_${7}_metrics.csv \
--method $4 \
--budget $5 \
--max_length $6 \
--max_samples $7 \
--bsz $7 \
--profiling  > /tmp/zefan/logs_May13/overhead_$2_$3_$4_$5_$6_$7.log 2>&1 &