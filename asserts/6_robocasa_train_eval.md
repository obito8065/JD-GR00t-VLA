# GR00t-n1.5在robocasa上的微调和评估

## 仿真评测

- **Robocasa-Benchmark**-模型评测
```bash
1. 终端1 运行server，运行模型策略，等待仿真器的输出：
cd GR00T_QwenVLA
conda activate gr00t_p
python3 scripts/inference_service.py \
--server --model_path ./outputs_robocasa/task1/n1.5_nopretrain_finetune_on_robocasa_tunevl_v1/checkpoint-16000  --port 8813 --data_config fourier_gr1_arms_waist  --embodiment_tag robocasa
# 使用上次训练好的embodiment_tag的mlp，不同构型切换不同tag-mlp

2. 终端2 打开模拟器
cd GR00T_QwenVLA
conda activate robocasa
python3 scripts/simulation_service.py --client     --env_name gr1_unified/PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env    --max_episode_steps 720     --port 8813     --n_envs 5     --n_episodes 30     --video_dir ./outputs_robocasa/videos/groot-task1-nopretrain-16K
# n_envs代表五个仿真器并行推理，n_episodes任务测试次数，video_dir测试仿真视频保存路径

