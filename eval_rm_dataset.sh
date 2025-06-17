#!/bin/bash

MODEL_PATH=../outputs/checkpoint-1000

python scripts/eval_policy.py --plot \
--dataset-path ../datasets/take_cup_lerobot62 \
--embodiment-tag new_embodiment \
--data-config realman_rightarm \
--model_path $MODEL_PATH \
--modality_keys arm_right_position_action arm_right_axangle_action hand_right_pose_action