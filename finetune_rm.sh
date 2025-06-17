#/bin/bash

python scripts/gr00t_finetune.py \
--dataset_path ../datasets/take_cup_lerobot62 \
--num-gpus 8 --batch-size 32 \
--output-dir ../outputs/take_cup_n1 \
--max-steps 100000 \
--data-config realman_rightarm \
--video-backend torchvision_av \
--dataloader_num_workers 8 \
--base_model_path ../GR00T-N1.5-3B \
--report_to tensorboard