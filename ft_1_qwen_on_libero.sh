#!/bin/bash
# export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=8
SOURCE_PATH=$(pwd)
export PYTHONPATH=$SOURCE_PATH:$PYTHONPATH
source /vla/miniconda3/bin/activate groot
dataset_list=(
    "/vla/users/zhaolin/datasets/libero/lerobot_libero/libero_10_no_noops/"
)

set -x
BATCH_SIZE=8
VLM_PATH=/vla/users/heqingrong/dataset/pretrained_models/Qwen2.5-VL-3B-Instruct

# pip install av==15.0.0 修复内存爆炸的问题.

##################################################################
########################## Only Ego Image #######################
##################################################################
# 训练LLM+DiT,Ego-Image,随机初始化DiT参数
OUT_NAME=../outputs/Qwen_ft_flow_libero_long_llm_single_random_DiT_bs16_5w

mkdir -p $OUT_NAME

python scripts/gr00t_finetune.py \
--dataset_path ${dataset_list[@]} \
--num-gpus $NUM_GPUS \
--batch-size $BATCH_SIZE \
--output-dir $OUT_NAME \
--max-steps 50000 \
--data-config libero_spatial \
--video-backend torchvision_av \
--dataloader_num_workers 8 \
--base_model_path ../GR00T-N1.5-3B \
--report_to tensorboard \
--action_horizon 16 \
--save_steps 5000 \
--no-instr-use-episode-index \
--tune_visual \
--backbone_type qwen2_5_vl \
--backbone-model-name-or-path $VLM_PATH \
2>&1 | tee -a "${OUT_NAME}/training_log.txt"

# --no-balance-trajectory-weights \
