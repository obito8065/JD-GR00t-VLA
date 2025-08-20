# NVIDIA VLA 

## 仓库文档
- [数据格式说明](./asserts/1_Data.md)

- [模型训练与评测](./asserts/2_Train.md)

- [Bugs与环境等的记录](./asserts/3_Bugs.md)

- [训练与测试结果记录](./asserts/4_Exps.md)


## 常用脚本说明文档
```bash
eval_on_libero.sh           # 在Libero-Long上评测模型
ft_libero_with_latent.sh    # 在Libero-Long上微调模型(有Representation Alignment)
ft_on_libero_long.sh        # 在Libero-Long上微调模型(无Representation Alignment)
ft_vlm_flow.sh              # 在睿尔曼1k上微调VLA模型(训练LLM+Action Head效果较好)
inference_rm.sh             # 睿尔曼真机推理代码(4090GPU主机)
```
- [旧脚本备份路径](./commands/README.md)

## 预训练
