#/bin/bash

python scripts/gr00t_finetune.py \
--dataset_path ../datasets/take_cup_lerobot62 \
--num-gpus 1 --batch-size 10 \
--output-dir ../outputs/take_cup_n1 \
--max-steps 10000 \
--data-config realman_rightarm \
--video-backend torchvision_av \
--dataloader_num_workers 0