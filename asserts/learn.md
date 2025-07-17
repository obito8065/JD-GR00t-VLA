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