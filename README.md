# NVIDIA VLA 

## 仓库文档
- [数据格式说明](./asserts/1_Data.md)

- [模型训练与评测](./asserts/2_Train.md)

- [Bugs与环境等的记录](./asserts/3_Bugs.md)

- [训练与测试结果记录](./asserts/4_Exps.md)

- [gr00t-robocasa评测](./asserts/6_robocasa_train_eval.md)

- [gr00t-libero评测](./asserts/7_libero_train_eval.md)

## 常用脚本说明文档
### libero + robocasa 模型训练+评测
```bash
eval_on_libero.sh           # 在Libero-Long上评测模型
ft_libero_with_latent.sh    # 在Libero-Long上微调模型(有Representation Alignment)
ft_on_libero_long.sh        # 在Libero-Long上微调模型(无Representation Alignment)
ft_vlm_flow.sh              # 在睿尔曼1k上微调VLA模型(训练LLM+Action Head效果较好)
inference_rm.sh             # 睿尔曼真机推理代码(4090GPU主机)

sft_1_grootn15_nopretrain_libero_sample.sh  # GR00t-n1.5模型在libero-long上训练模型（无egodex预训练）
sft_1_grootn15_usepretrain_libero_sample.sh  # GR00t-n1.5模型在libero-long上训练模型（加载egodex预训练权重）

sft_robocasa_1_grootn15_nopretrain_robocasa_sample.sh  # GR00t-n1.5模型在robocasa上单任务训练模型（无egodex预训练）
sft_robocasa_1_grootn15_usepretrain_robocasa_sample.sh  # GR00t-n1.5模型在robocasa上单任务训练模型（加载egodex预训练权重）
```


### Egodex人类数据预训练
```bash
pretrain_6_groot15_use_egohuman.sh #在egohuman10000 数据上进行预训练
```

## gr00t-n15单任务消融实验
### 1. gr00t-n15在 libero-long 的单任务消融实验
![libero-long 单任务消融实验](./asserts/GR00t-n15-humanV-libero-ablation.png)

### 2. gr00t-n15在 robocasa 的单任务消融实验
![robocasa 单任务消融实验](./asserts/GR00t-n15-humanV-robocasa-ablation.png)

### 人类数据预训练单任务成功率总结
![robocasa 单任务消融实验](./asserts/VLA-Human_for_benchmarks.png)

## 人类数据预训练实验总结
人类视频数据做预训练的结论利用人类视频作为不同模型的预训练数据，并且在夹爪和灵巧手的操作仿真环境下进行了验证，分析其实验结果，可得出如下结论：

- 人类视频数据作为预训练数据对模型性能整体上是有提升作用，尤其是在任务多样的仿真环境下。但是，有效程度会受到模型架构的影响。
- 对于 Gr00t 类型的模型架构，由于不同的本体有着单独编码器和解码器，不需要动作对齐，也能学习到其中的相通的物理规律知识，可以看出 Gr00t 的测试结果整体比较一致的。
- 对于 Pi0 类型的模型架构，没有针对不同本体的编码器和解码器，如果动作不对齐，学习到共性的知识较难。如果任务场景较为多样，人类视频数据仍能对模型训练提供一定的帮助。
- 针对某些固定场景的任务（LIBERO-Goal），由于人类视频数据与其分布不太一致，并且该场景也不需要太强的泛化能力，核心在于语言指令理解能力。因此，对于 Pi0 这种架构，人类视频数据起不到帮助作用。
- 针对 Pi0.5 的模型，人类视频未起作用，分析核心在于两个因素：人类视频的动作和状态未和下游任务场景对齐、状态作为语言 token 喂入模型，状态所起的作用被放大了。
- 人类视频数据作用的大小受到与微调场景的数据分布一致性的影响。
- 从 Libero 和 RoboCasa 两个不同的 Benchmark 来看，RoboCasa 的数据集分布相比于 Libero 与人类视频数据分布更接近，所以其提升效果也比在 Libero 仿真环境中高。