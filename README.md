# Update: fix bugs
```bash 
[rank7]: Check the documentation of torch.load to learn more about types accepted by default with weights_only https://pytorch.org/docs/stable/generated/torch.load.html.
[rank1]: Traceback (most recent call last):
[rank1]:   File "/export/intent/linzhao/code/Isaac-GR00T/scripts/gr00t_finetune.py", line 293, in <module>
[rank1]:     main(config)
[rank1]:   File "/export/intent/linzhao/code/Isaac-GR00T/scripts/gr00t_finetune.py", line 262, in main
[rank1]:     experiment.train()
[rank1]:   File "/export/intent/linzhao/code/Isaac-GR00T/gr00t/experiment/runner.py", line 171, in train
[rank1]:     self.trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
[rank1]:   File "/export/intent/linzhao/code/Isaac-GR00T/gr00t/experiment/trainer.py", line 153, in train
[rank1]:     return super().train(resume_from_checkpoint, trial, ignore_keys_for_eval, **kwargs)
[rank1]:   File "/root/miniforge/envs/groot/lib/python3.10/site-packages/transformers/trainer.py", line 2245, in train
[rank1]:     return inner_training_loop(
[rank1]:   File "/root/miniforge/envs/groot/lib/python3.10/site-packages/transformers/trainer.py", line 2534, in _inner_training_loop
[rank1]:     self._load_rng_state(resume_from_checkpoint)
[rank1]:   File "/root/miniforge/envs/groot/lib/python3.10/site-packages/transformers/trainer.py", line 3130, in _load_rng_state
[rank1]:     checkpoint_rng_state = torch.load(rng_file, weights_only=True)
[rank1]:   File "/root/miniforge/envs/groot/lib/python3.10/site-packages/torch/serialization.py", line 1359, in load
[rank1]:     raise pickle.UnpicklingError(_get_wo_message(str(e))) from None
[rank1]: _pickle.UnpicklingError: Weights only load failed. This file can still be loaded, to do so you have two options, [1mdo those steps only if you trust the source of the checkpoint[0m. 
[rank1]: 	(1) Re-running `torch.load` with `weights_only` set to `False` will likely succeed, but it can result in arbitrary code execution. Do it only if you got the file from a trusted source.
[rank1]: 	(2) Alternatively, to load with `weights_only=True` please check the recommended steps in the following error message.
[rank1]: 	WeightsUnpickler error: Unsupported global: GLOBAL numpy.core.multiarray._reconstruct was not an allowed global by default. Please use `torch.serialization.add_safe_globals([_reconstruct])` to allowlist this global if you trust this class/function.

修改脚本：/export/intent/linzhao/code/Isaac-GR00T/gr00t/experiment/trainer.py Line 3130

        with safe_globals():
            checkpoint_rng_state = torch.load(rng_file, weights_only=False)

防止resume ckpt报错。 
Isaac-GR00T/ft_resizeimg_chunk.sh # --resume  从5w步恢复训练，训练多任务数据到7w步.
```


# 1. Isaac-GR00T 1.5 微调
- 睿尔曼数据微调版本
```bash  
bash finetune_rm.sh 
```

# 2. 评测-微调模型
```bash 
bash eval_rm_dataset.sh 
```

# 3. 数据格式说明
```bash 
数据集格式如下:
datasets/take_cup_lerobot62$ tree -L 2
.
├── data
│ └── chunk-000
├── meta
│ ├── episodes.jsonl
│ ├── info.json
│ ├── modality.json
│ ├── stats.json
│ └── tasks.jsonl
└── videos
    └── chunk-000

----
modality.json 数据如下: (已存放在 infos/demo_meta_rm_take_cup/modality.json 路径下)
{
    "state":{
        "arm_right_position_state":{
            "start":18,
            "end":21
        },
        "arm_right_axangle_state":{
            "start":21,
            "end":24
        },
        "hand_right_pose_state":{
            "start":48,
            "end":54
        }
    },
    "action":{
        "arm_right_position_action":{
            "start":6,
            "end":9
        },
        "arm_right_axangle_action":{
            "start":9,
            "end":12
        },
        "hand_right_pose_action":{
            "start":18,
            "end":24
        }
    },
    "video":{
        "cam_head_left": {
            "original_key": "observation.images.cam_head_left"
            }
    },
    "annotation":{
        "human.action.task_description":{
            "original_key": "task_index"
        }
    }
}
```