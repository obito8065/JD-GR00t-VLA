#!/bin/bash

######################################################
# run the simulator
# (libero) robot@robot:~/pi/outputs$ source ~/miniconda3/bin/activate libero
# (libero) robot@robot:~/pi/outputs$ python /home/robot/pi/env/openpi/libero_env.py --args.task-suite-name libero_10
######################################################

set -x

SOURCE_PATH=$(pwd)
export PYTHONPATH=$SOURCE_PATH:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0
# 环境变量控制载入Qwen2.5VL模型
export DEFAULT_EAGLE_PATH=../Qwen2.5-VL-3B-Instruct
python scripts/groot_eval_libero.py \
--server \
--model_path ../outputs/Qwen_ft_on_libero_tune_visual_timeactionhead_5w_step40000 \
--embodiment-tag new_embodiment \
--data-config libero_image_wrist \
--denoising-steps 8 \
--backbone-type qwen2_5_vl \
--use-time-aware-action-head # --port 10001  # --port 9000 # --port 10001 #

# 改变解噪步长 --denoising-steps 8
# Qwen_ft_on_libero_tune_visual_timeactionhead_5w_step40000 0.888

# 新的时间感知动作头: --denoising-steps 4
# Qwen_ft_on_libero_tune_visual_timeactionhead_5w/checkpoint-35000 0.878 0.882 0.882
# Qwen_ft_on_libero_tune_visual_timeactionhead_5w/checkpoint-40000 0.91 0.9 0.89 => 0.9
# Qwen_ft_on_libero_tune_visual_timeactionhead_5w/checkpoint-45000 0.902 0.906 0.888 => 0.898
# Qwen_ft_on_libero_tune_visual_timeactionhead_5w/checkpoint-50000 0.908 0.88 0.882 => 0.89

# Baseline
# qwen-random_action_head-freeze_llm-tune_visual-libero_10_no_noops-max_steps_50000-bs_16 | 0.9

# Dino特征通道融合-性能较差:
# Qwen_ft_on_libero_no_tune_visual_random_dit_dino_5w_bs8_step50000 | 0.672
# Qwen_ft_on_libero_tune_visual_random_dit_5w_step3w | 0.862
# Qwen_ft_on_libero_tune_visual_random_dit_5w_step5w | 0.9
