# 训练日志

## 0717 睿尔曼机器人训练
- 消融实验,训练解冻ViT、解冻LLM、完全解冻全参数：
```shell 
bash ft_vlm_flow.sh # 脚本中具有解冻网络模块的参数
# - 目前全参数训练,灵巧手的抓取+位置泛化性能较好
# - 冻住VLM,instruction-following的能力较好
```

## 0717 Libero数据集训练
```shell 
bash ft_on_libero_long.sh # 训练lerobot libero long的数据集
```

## 评测Libero
```bash 
# 运行仿真器
source ~/miniconda3/bin/activate libero

(libero) robot@robot:~/pi/Isaac-GR00T$ python /home/robot/pi/env/openpi/libero_env.py --args.task-suite-name libero_10

# 运行模型开始评测
(groot) robot@robot:~/pi/Isaac-GR00T$ python scripts/groot_eval_libero.py --server --model_path /home/robot/pi/outputs/ft_flow_libero_long_4w --embodiment-tag new_embodiment --data-config libero_spatial --denoising-steps 4

```