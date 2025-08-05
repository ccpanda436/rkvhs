mkdir -p logs/logs_Deepseek_R1_Distill_Qwen_32B_math
mkdir -p outputs/


bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_0.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_0.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_1.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_1.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_2.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_2.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_3.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_3.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_4.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_4.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1024.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1024.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1536.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1536.log 2>&1 &
bash scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_2048.sh > logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_2048.log 2>&1 &


