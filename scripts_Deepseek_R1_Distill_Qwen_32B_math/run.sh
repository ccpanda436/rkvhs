mkdir -p /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math
mkdir -p /tmp/zefan/outputs/


bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_0.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_0.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_1.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_1.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_2.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_2.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_3.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_3.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_4.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_4.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1024.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1024.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1536.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1536.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_2048.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_2048.log 2>&1 &


