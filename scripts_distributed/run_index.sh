CUDA_VISIBLE_DEVICES=$1
model=$2
model_family=$3
dataset=$4
index=$5
method=$6
budget=$7  # 拆成数组
bsz=$8
mix_alpha=$9



export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}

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

