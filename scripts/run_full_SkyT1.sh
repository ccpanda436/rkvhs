export CUDA_VISIBLE_DEVICES=0

python3 ./code/main.py \
--model_name /tmp/zefan/models/Sky-T1-32B-Preview \
--dataset_name /tmp/zefan/data/SkyT1.json \
--model_family Qwen \
--output_dir /tmp/zefan/outputs//Sky-T1-32B-Preview-full \
--method full \
--bsz 15 \
--max_samples 500