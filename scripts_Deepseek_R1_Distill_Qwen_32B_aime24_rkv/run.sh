
mkdir -p /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_aime24
mkdir -p /tmp/zefan/outputs


bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_aime24/run_aime24_rkv_1024.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_aime24/run_aime24_rkv_1024.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_aime24/run_aime24_rkv_1536.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_aime24/run_aime24_rkv_1536.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_Deepseek_R1_Distill_Qwen_32B_aime24/run_aime24_rkv_2048.sh > /tmp/zefan/logs/logs_Deepseek_R1_Distill_Qwen_32B_aime24/run_aime24_rkv_2048.log 2>&1 &

