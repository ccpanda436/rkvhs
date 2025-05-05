export CUDA_VISIBLE_DEVICES=$1

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/$2 \
--model_family $3 \
--dataset_name /tmp/zefan/RKV-HS/data/$4.jsonl \
--output_dir /tmp/zefan/outputs/$2-$4-$5-$6-$8.jsonl \
--method $5 \
--budget $6 \
--max_length 16384 \
--bsz $7 \
--mix_alpha $8