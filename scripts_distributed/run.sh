for index in 0 1 2 3 4 5 6 7; do

    export CUDA_VISIBLE_DEVICES=${index}

    python3 /tmp/zefan/RKV-HS/code/main.py \
    --model_name /tmp/zefan/models/$1 \
    --model_family $2 \
    --dataset_name /tmp/zefan/RKV-HS/data/math_8/$3_${index}.jsonl \
    --output_dir /tmp/zefan/outputs_May05/$1-$3-$4-$5-$7-${index}.jsonl \
    --method $4 \
    --budget $5 \
    --max_length 16384 \
    --bsz $6 \
    --mix_alpha $7  > /tmp/zefan/logs_May05/logs_${1}_${3}_${4}_${5}_${7}_${index}.log 2>&1 &
done

