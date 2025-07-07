#!/bin/bash

# 这里修改为训练好的模型路径
# 百度服务器
MODEL_PATH=outputs/resize_img_chunk32_70000_day8-layer_-1/checkpoint-24500
DATA_PATH=../datasets/day_8/day1

## 本体测试
#MODEL_PATH=../outputs/qwen_day8_24500
#DATA_PATH=../datasets/rm_lerobot/day1
# 动作块 action_horizon

python scripts/eval_policy.py --plot --action_horizon 32 \
--dataset-path $DATA_PATH \
--embodiment-tag new_embodiment \
--backbone_type qwen2_5_vl \
--data-config realman_multiimg \
--model_path $MODEL_PATH \
--modality_keys arm_right_position_action arm_right_axangle_action hand_right_pose_action \
--trajs 1         # 测试轨迹数