#!/bin/bash
set -x
source /home/jd/miniconda3/bin/activate groot

export PYTHONPATH=$(pwd):$PYTHONPATH

# 解冻VLM,训练day10
MODEL_PATH=/mnt2/finetune_models/zhaolin/groot/ft_vlm_flow_day10_3w

# VLM能力下降,位置泛化性提高
# /mnt2/finetune_models/zhaolin/groot/ft_vlm_flow_day10_7w

python gr00t/inference/inference.py --plot \
--embodiment-tag new_embodiment \
--data-config realman_rightarm \
--model_path $MODEL_PATH \
--prompt "Pick up the cup and place it in the red area." \
--modality_keys arm_right_position_action arm_right_axangle_action hand_right_pose_action \
--steps 15 \
--action_horizon 16
