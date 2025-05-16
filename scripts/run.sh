export CUDA_VISIBLE_DEVICES=$1

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/$2 \
--model_family $3 \
--dataset $4 \
--output_dir /tmp/zefan/outputs_May16/$2-$3-$4-$5-$6-$8.jsonl \
--method $5 \
--budget $6 \
--max_length $7 \
--bsz $8  > /tmp/zefan/logs_May16/logs_$2_$3_$4_$5_$6_$7_$8.log 2>&1 &