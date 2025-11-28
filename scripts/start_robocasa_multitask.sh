cd /vla/users/lijiayi/code/GR00T_QwenVLA

python3 scripts/batch_robocasa_eval.py \
    --model_path /vla/users/lijiayi/code/GR00T_QwenVLA/output_robocasa_checkpoints/mutitask-12/n1.5_nopretrain_finetune_on_robocasa_tunevl_v1.0/checkpoint-18000 \
    --embodiment_tag robocasa \
    --data_config fourier_gr1_arms_waist \
    --env_names \
        gr1_unified/PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_Env \
        gr1_unified/PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env \
    --base_port 9500 \
    --max_episode_steps 720 \
    --n_envs 2 \
    --n_episodes 30 \
    --base_video_dir /vla/users/lijiayi/code/GR00T_QwenVLA/outputs_robocasa/multitask12_video_dir_nopretrain_18k