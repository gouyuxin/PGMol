#!/bin/bash

# 设置常量
CONFIG_PATH="./configs/sampling_guide.yml"
RESULT_PATH="./results/bond_binddm"
POS_GRAD_W=350
V_GRAD_W=0
EDGE_GRAD_W=350
BOND_LEN_GRAD_W=1

# 循环从 i = 0 到 99
for i in {0..0}
do
  # 执行命令
  # CUDA_VISIBLE_DEVICES=0 taskset -c 0 python ./scripts/sample_flow_VP_guide_bond_mini.py --config $CONFIG_PATH --result_path $RESULT_PATH -i $i --pos_grad_w $POS_GRAD_W
  CUDA_VISIBLE_DEVICES=1 python ./scripts/sample_flow_VP_guide_bond_lj_safe.py \
    --model_variant guide_bond_binddm \
    --start 53 --end 99 \
    --result_path $RESULT_PATH \
    --bond_guide_mode none --pos_grad_w $POS_GRAD_W

    # --bond_guide_mode none --pos_grad_w $POS_GRAD_W
    # --pos_grad_w $POS_GRAD_W --bond_guide_mode length --bond_len_grad_w $BOND_LEN_GRAD_W 
    # --bond_guide_mode type --edge_grad_w $EDGE_GRAD_W
    # --pos_grad_w $POS_GRAD_W --clash_grad_w 0.05 --burial_grad_w 0 --clash_grad_clip 1.0 
  echo "Finished processing i=$i"
done