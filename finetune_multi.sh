#/bin/bash

NUM_GPUS=1

dataset_list=(
    "/vla/users/hezeyuan/rm_lerobot/take_cup_zeyuan/"
    "/vla/users/hezeyuan/rm_lerobot/take_cup_zhirui/"
)

set -x
python scripts/gr00t_finetune.py \
--dataset_path ${dataset_list[@]} \
--num-gpus $NUM_GPUS --batch-size 32 \
--output-dir ../outputs/multi_take \
--max-steps 8000 \
--data-config realman_rightarm \
--video-backend torchvision_av \
--dataloader_num_workers 1 \
--base_model_path ../GR00T-N1.5-3B \
--report_to tensorboard