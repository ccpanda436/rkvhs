export CUDA_VISIBLE_DEVICES=2

python3 ./code/main.py \
--method rkv \
--bsz 100 \
--max_samples 500 \
--budget 1536