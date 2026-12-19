1. evaluate3_plus.py 生成pt文件
2. /home/gouyuxin/PAFlow/transpt.py 生成results的pt文件
3. /home/gouyuxin/PAFlow/scripts/evaluate.py 完整测试

-----------------------------------------------------------------------------------------------------------------

bash ./scripts/sample.sh
bash ./scripts/sample_i.sh

<!-- CUDA_VISIBLE_DEVICES=1 taskset -c 0 python ./scripts/sample_flow_VP_guide.py --config ./configs/sampling_guide.yml --result_path ./results/official_100 -i 7 -->
<!-- CUDA_VISIBLE_DEVICES=1 taskset -c 0 python ./scripts/evaluate3_plus.py ./results/official_100 -->

CUDA_VISIBLE_DEVICES=1 python ./scripts/evaluate3_plus.py ./results/official_100
python /home/gouyuxin/PAFlow/transpt.py
python /home/gouyuxin/PAFlow/scripts/evaluate.py