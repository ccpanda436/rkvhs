index=$1
model=$2
model_family=$3
dataset=$4
method=$5
budgets=($6)  # 拆成数组
bsz=$7
mix_alpha=$8



for budget in "${budgets[@]}"; do

    export CUDA_VISIBLE_DEVICES=${index}

    python3 /tmp/zefan/RKV-HS/code/main.py \
    --model_name /tmp/zefan/models/${model} \
    --model_family ${model_family} \
    --dataset_name /tmp/zefan/RKV-HS/data/${dataset}.jsonl \
    --output_dir /tmp/zefan/outputs_May11/${model}-${dataset}-${method}-${budget}-${bsz}-${mix_alpha}.jsonl \
    --method ${method} \
    --budget ${budget} \
    --max_length 16384 \
    --bsz ${bsz} \
    --mix_alpha ${mix_alpha}  > /tmp/zefan/logs_May11/logs_${model}_${dataset}_${method}_${budget}_${bsz}_${mix_alpha}.log 2>&1 &

    wait
done

