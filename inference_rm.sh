#!/bin/bash
set -x
source /home/jd/miniconda3/bin/activate groot

export PYTHONPATH=$(pwd):$PYTHONPATH
MODEL_PATH=/mnt2/finetune_models/zhaolin/checkpoint-43000

python gr00t/inference/inference.py --plot \
--embodiment-tag new_embodiment \
--data-config realman_rightarm \
--model_path $MODEL_PATH \
--prompt "Take the cup and raise it" \
--modality_keys arm_right_position_action arm_right_axangle_action hand_right_pose_action