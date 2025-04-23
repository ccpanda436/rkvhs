mkdir -p /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math
mkdir -p /tmp/zefan/outputs/


bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_0.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_0.txt 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_1.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_1.txt 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_2.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_2.txt 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_3.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_3.txt 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_4.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_fullkv_4.txt 2>&1 &


bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1024.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1024.txt 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1536.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_1536.txt 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_2048.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_math/run_math_rkv_2048.txt 2>&1 &


