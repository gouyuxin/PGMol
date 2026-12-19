#!/bin/bash

# 设置常量
CONFIG_PATH="./configs/sampling_guide.yml"
RESULT_PATH="./results/bond_mini"
POS_GRAD_W=350.0

# 循环从 i = 0 到 99
for i in {0..0}
do
  # 执行命令
  # CUDA_VISIBLE_DEVICES=0 taskset -c 0 python ./scripts/sample_flow_VP_guide_bond_mini.py --config $CONFIG_PATH --result_path $RESULT_PATH -i $i --pos_grad_w $POS_GRAD_W
  CUDA_VISIBLE_DEVICES=0 taskset -c 0 python ./scripts/sample_flow_VP_guide_bond_mini.py --config $CONFIG_PATH --result_path $RESULT_PATH --pos_grad_w $POS_GRAD_W
  echo "Finished processing i=$i"
done