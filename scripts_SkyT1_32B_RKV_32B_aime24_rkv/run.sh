
mkdir -p /tmp/zefan/logs/logs_SkyT1_32B_RKV_32B_aime24
mkdir -p /tmp/zefan/outputs


bash /tmp/zefan/RKV-HS/scripts_SkyT1_32B_RKV_32B_aime24/run_aime24_fullkv.sh > /tmp/zefan/logs/logs_SkyT1_32B_RKV_32B_aime24/run_aime24_fullkv.log 2>&1 &

bash /tmp/zefan/RKV-HS/scripts_SkyT1_32B_RKV_32B_aime24/run_aime24_rkv_1024.sh > /tmp/zefan/logs/logs_SkyT1_32B_RKV_32B_aime24/run_aime24_rkv_1024.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_SkyT1_32B_RKV_32B_aime24/run_aime24_rkv_1536.sh > /tmp/zefan/logs/logs_SkyT1_32B_RKV_32B_aime24/run_aime24_rkv_1536.log 2>&1 &
bash /tmp/zefan/RKV-HS/scripts_SkyT1_32B_RKV_32B_aime24/run_aime24_rkv_2048.sh > /tmp/zefan/logs/logs_SkyT1_32B_RKV_32B_aime24/run_aime24_rkv_2048.log 2>&1 &

