#!/bin/bash

######################################################
# run the simulator
# (libero) robot@robot:~/pi/outputs$ source ~/miniconda3/bin/activate libero
# (libero) robot@robot:~/pi/outputs$ python /home/robot/pi/env/openpi/libero_env.py --args.task-suite-name libero_10
######################################################

python scripts/groot_eval_libero.py \
--server \
--model_path ../outputs/Qwen_ft_flow_libero_long_llm_single_random_DiT_bs16_5w_4.5w \
--embodiment-tag new_embodiment \
--data-config libero_spatial \
--denoising-steps 4 \
--backbone-type qwen2_5_vl \
--backbone_model_name_or_path /home/robot/pi/Qwen2.5-VL-3B-Instruct

# /home/robot/pi/outputs/qwen-random_action_head-freeze_llm-tune_visual-libero_10_no_noops-max_steps_50000-bs_16 \