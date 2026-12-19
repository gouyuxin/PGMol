#!/bin/bash

# 设置常量
CONFIG_PATH="./configs/sampling_guide.yml"
RESULT_PATH="./results/official_100"
POS_GRAD_W=350.0

# 提前定义 i 的值
SPECIFIC_VALUES=(22 44 49 59 60 70 80 81 85 92 )  # 这里可以加入你需要的所有数字

# 循环遍历指定的 i 值
for i in "${SPECIFIC_VALUES[@]}"
do
  # 执行命令
  CUDA_VISIBLE_DEVICES=1 taskset -c 0 python ./scripts/sample_flow_VP_guide.py --config $CONFIG_PATH --result_path $RESULT_PATH -i $i --pos_grad_w $POS_GRAD_W
  echo "Finished processing i=$i"
done
