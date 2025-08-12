#!/bin/bash

echo "############## start pretrain ###############"

NUM_GPUS=1 # 8
BATCH_SIZE=4 # 40
SOURCE_PATH=$(pwd)
export PYTHONPATH=$SOURCE_PATH:$PYTHONPATH

DATASET_DIR=/export1/vla/datasets/lerobot_oxe

dataset_list=(
    $DATASET_DIR/berkeley_fanuc_manipulation_lerobot
    $DATASET_DIR/jaco_play_lerobot
)

OUT_NAME=../outputs/pretrain_debug
mkdir -p $OUT_NAME

python scripts/pretrain.py \
--dataset_path ${dataset_list[@]} \
--num-gpus $NUM_GPUS \
--batch-size $BATCH_SIZE \
--output-dir $OUT_NAME \
--num-train-epochs 1 \
--video-backend torchvision_av \
--dataloader_num_workers 8 \
--base_model_path ../GR00T-N1.5-3B \
--no-balance-trajectory-weights \
--action_horizon 16 \
--report_to tensorboard \
--save_steps 5000 \
--no-instr-use-episode-index