export CUDA_VISIBLE_DEVICES=$1



for index in 0 1 2 3 4 5 6 7
do
    seed=$(($1 * 8 + ${index}))
    python3 /tmp/zefan/RKV-HS/code/main.py \
    --seed ${seed} \
    --model_name /tmp/zefan/models/$2 \
    --model_family $3 \
    --dataset $4 \
    --output_dir /tmp/zefan/outputs_May16/${seed}-$2-$3-$4-$5-$6-$8.jsonl \
    --method $5 \
    --budget $6 \
    --max_length $7 \
    --bsz $8  > /tmp/zefan/logs_May16/logs_${seed}_$2_$3_$4_$5_$6_$7_$8.log 2>&1 &
    wait
done
