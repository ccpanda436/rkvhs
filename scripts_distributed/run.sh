model=$1
model_family=$2
dataset=$3
method=$4
budgets=($5)  # 拆成数组
bsz=$6
mix_alpha=$7



for budget in "${budgets[@]}"; do
    for index in 0 1 2 3 4 5 6 7; do

        export CUDA_VISIBLE_DEVICES=${index}

        python3 /tmp/zefan/RKV-HS/code/main.py \
        --model_name /tmp/zefan/models/${model} \
        --model_family ${model_family} \
        --dataset_name /tmp/zefan/RKV-HS/data/math_8/${dataset}_${index}.jsonl \
        --output_dir /tmp/zefan/outputs_May05/${model}-${dataset}-${method}-${budget}-${bsz}-${mix_alpha}-${index}.jsonl \
        --method ${method} \
        --budget ${budget} \
        --max_length 16384 \
        --bsz ${bsz} \
        --mix_alpha ${mix_alpha}  > /tmp/zefan/logs_May05/logs_${model}_${dataset}_${method}_${budget}_${bsz}_${mix_alpha}_${index}.log 2>&1 &

    done
    wait
done

