#!/bin/bash

SOURCE_PATH=$(pwd)
export PYTHONPATH=$SOURCE_PATH:$PYTHONPATH
# source /vla/miniconda3/bin/activate groot
DEBUG=false
set -x
# export DEFAULT_EAGLE_PATH=../Qwen2.5-VL-3B-Instruct
dataset_list=(
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000"

    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000"


    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
    "/vla/users/lijiayi/robocasa_datasets_full/pick_and_place_lerobot_sampled/gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000"
  )
data_config=(
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
  "fourier_gr1_arms_waist"
)
embodiment_tag_list=(
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
  "robocasa"
)

# ==== debug or normal mode switch ====
if [ "$DEBUG" = "true" ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "Debug mode"
    NUM_GPUS=1
    BATCH_SIZE=8
    WORKERS=0
else
    echo "Normal mode"
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    NUM_GPUS=8
    BATCH_SIZE=60
    WORKERS=8
fi

MAX_STEPS=20000 


OUTPUT_DIR=/vla/users/lijiayi/code/GR00T_QwenVLA/outputs_robocasa/mutitask-12/n1.5_nopretrain_finetune_on_robocasa_tunevl_v1.0

if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
fi

script_path="$(realpath "$0")"
cp "$script_path" "$OUTPUT_DIR"

# MODELPATH=../GR00T-N1.5-3B
MODELPATH=/vla/users/lijiayi/code/GR00T_QwenVLA/gr00t/checkpoint/GR00T-N1.5-3B

python scripts/gr00t_finetune.py \
--dataset_path ${dataset_list[@]} \
--num-gpus $NUM_GPUS \
--batch-size $BATCH_SIZE \
--output-dir ${OUTPUT_DIR} \
--max-steps $MAX_STEPS \
--video-backend torchvision_av \
--dataloader_num_workers 8 \
--base_model_path $MODELPATH \
--report_to tensorboard \
--action_horizon 16 \
--save_steps 2000 \
--no-instr-use-episode-index \
--data-config "${data_config[@]}" \
--embodiment_tag "${embodiment_tag_list[@]}" \
--tune_visual \
--no-tune-llm \
--update_action_head 



