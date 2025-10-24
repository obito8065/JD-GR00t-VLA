#!/bin/bash

SOURCE_PATH=$(pwd)
export PYTHONPATH=$SOURCE_PATH:$PYTHONPATH

# Memory optimization settings
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0
export TORCH_USE_CUDA_DSA=1


DEBUG=false
set -x

dataset_list=(
    "/vla/users/lijiayi/robocasa_datasets/gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000"
)
data_config=(
  "fourier_gr1_arms_waist"
)
embodiment_tag_list=(
  "robocasa"
)

# ==== debug or normal mode switch ====
if [ "$DEBUG" = "true" ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "Debug mode"
    NUM_GPUS=1
    BATCH_SIZE=4
    WORKERS=0
else
    echo "Normal mode"
    export CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
    NUM_GPUS=6
    BATCH_SIZE=25  # Reduced from 8 to 2 to save memory
    WORKERS=8
fi

MAX_STEPS=16000

OUTPUT_DIR=/vla/users/lijiayi/code/GR00T_QwenVLA/outputs_robocasa/PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands/n1.5_pretrain_finetune_on_robocasa_tunevl_v4.1

if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
fi

script_path="$(realpath "$0")"
cp "$script_path" "$OUTPUT_DIR"

# MODELPATH=../GR00T-N1.5-3B
MODELPATH=/vla/users/lijiayi/code/GR00T_QwenVLA/outputs/n1.5_finetune_egohuman_v2.0/checkpoint-10000

python scripts/gr00t_finetune.py \
--dataset_path ${dataset_list[@]} \
--num-gpus $NUM_GPUS \
--batch-size $BATCH_SIZE \
--output-dir ${OUTPUT_DIR} \
--max-steps $MAX_STEPS \
--video-backend torchvision_av \
--dataloader_num_workers 8 \
--base_model_path $MODELPATH \
--report_to wandb \
--action_horizon 16 \
--save_steps 1000 \
--no-instr-use-episode-index \
--data-config "${data_config[@]}" \
--embodiment_tag "${embodiment_tag_list[@]}" \
--backbone_type eagle2_5 \
--tune_visual \
--no-tune-llm \



