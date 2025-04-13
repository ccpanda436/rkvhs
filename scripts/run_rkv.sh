export CUDA_VISIBLE_DEVICES=1

python3 ./code/main.py \
--method rkv \
--bsz 150 \
--max_samples 150