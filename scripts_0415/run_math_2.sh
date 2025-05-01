export CUDA_VISIBLE_DEVICES=2

python3 /tmp/zefan/RKV-HS/code/main.py \
--model_name /tmp/zefan/models/Sky-T1-32B-Preview \
--dataset_name /tmp/zefan/RKV-HS/data/math_5/math_2.jsonl \
--model_family qwen \
--output_dir /tmp/zefan/outputs/Sky-T1-32B-Preview-full-math-2.jsonl \
--method full \
--bsz 2