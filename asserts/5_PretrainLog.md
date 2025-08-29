```yaml
- 0827
 - /vla/users/zhaolin/outputs/Qwen_ft_on_libero_tune_visual_use_pretrainvla_5w/train.log
  - exp-1 使用预训练,训练ViT: bash ft_6_qwen_on_libero_use_pretrain.sh >> ../outputs/Qwen_ft_on_libero_tune_visual_use_pretrainvla_5w/train.log 2>&1

- 0828
  - python scripts/groot_eval_libero.py --server --model_path ../outputs/Qwen_ft_on_libero_tune_visual_use_pretrainvla_5w --embodiment-tag new_embodiment --data-config libero_image_wrist --denoising-steps 4 --backbone-type qwen2_5_vl
    - 使用预训练, 训练ViT的评测结果: INFO:root:Total success rate: 0.86 | checkpoint-50000
    问题: 预训练和微调使用的embodiment id不一致,我们希望去掉embodiment id,转为使用普通的state encoder和action encoder.
  
  - exp-2 使用dino features,训练ViT bash ft_5_qwen_dino_libero.sh | bs16, 25000步等价于bs8的50000步
    ckpt: ../outputs/Qwen_ft_on_libero_tune_visual_random_dit_dino_5w_25000
    - INFO:root:Total success rate: 0.826 | dino embeddings 直接拼接有问题
      思考: 这里训练使用的是 tune_visual, 这样是否有问题? 因为vit训练了, 然后visual tokenizer也训练了, DiT也改动, 这样容易导致分布偏移?
      - 如果引入dino features和visual tokenizer,那么应该不需要tune vit了.
    - 优化方向: dino features在DiT的cross-attention Layer中单独融合，也就是 2 cross-attention layer + 1 self-attn
      或者是把VLM features与dino features一起先通过Perceive融合了
    - 思考: π0未曾使用DiT,也完成了Flow Matching的学习,可以借鉴. lerobot-π0中是使用的self-attention来融合visual-language和actions, 分而治之, 首先self-attention单独学习vl features和
      action features, 然后拼接好后再继续self-attention. 每层反复这样操作.

  - exp-3 使用预训练,不训练ViT的: bash ft_6_qwen_on_libero_use_pretrain.sh >> ../outputs/Qwen_ft_on_libero_no_tune_visual_use_pretrainvla_5w/trainlog.log 2>&1 & 
    - 评测结果: ../outputs/Qwen_ft_on_libero_no_tune_visual_use_pretrainvla_5w_step50000 | Total success rate: 0.78 | 训练50000步,Loss仅下降到0.1左右.
      预训练阶段和微调阶段: VLM都freeze了.

  - exp-4 使用dino features,不训练ViT: bash ft_5_qwen_dino_libero.sh >> ../outputs/Qwen_ft_on_libero_no_tune_visual_random_dit_dino_5w_bs8/trainlog.log 2>&1 &
```