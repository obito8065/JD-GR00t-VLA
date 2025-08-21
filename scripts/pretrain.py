import os
import subprocess
import sys
import warnings
warnings.filterwarnings("ignore")
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal

import torch
import tyro
from transformers import TrainingArguments

from gr00t.data.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import DATA_CONFIG_MAP, UnifiedRobotDataConfig, DATASET_WEIGHTS
from gr00t.experiment.runner import TrainRunner
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.transforms import EMBODIMENT_TAG_MAPPING
from gr00t.utils.peft import get_lora_model
import multiprocessing

@dataclass
class ArgsConfig:
    """Configuration for GR00T model fine-tuning."""

    # Dataset parameters
    dataset_path: List[str]
    """Path to the dataset directory or directories"""

    output_dir: str = "/tmp/gr00t"
    """Directory to save model checkpoints."""

    data_config: Literal[tuple(DATA_CONFIG_MAP.keys())] = "fourier_gr1_arms_only"
    """Data configuration name from DATA_CONFIG_MAP, we assume all datasets have the same data config"""

    # Training parameters
    batch_size: int = 32
    """Batch size per GPU for training."""

    max_steps: int = 10000
    """Maximum number of training steps."""

    num_train_epochs: int = 10

    num_gpus: int = 1
    """Number of GPUs to use for training."""

    save_steps: int = 1000
    """Number of steps between saving checkpoints."""

    # Model parameters
    base_model_path: str = "nvidia/GR00T-N1.5-3B"
    """Path or HuggingFace model ID for the base model."""

    tune_llm: bool = False
    """Whether to fine-tune the language model backbone."""

    tune_visual: bool = False
    """Whether to fine-tune the vision tower."""

    tune_projector: bool = True
    """Whether to fine-tune the projector."""

    tune_diffusion_model: bool = True
    """Whether to fine-tune the diffusion model."""

    resume: bool = False
    """Whether to resume from a checkpoint."""

    # Advanced training parameters
    learning_rate: float = 1e-4
    """Learning rate for training."""

    weight_decay: float = 1e-5
    """Weight decay for AdamW optimizer."""

    warmup_ratio: float = 0.05
    """Ratio of total training steps used for warmup."""

    lora_rank: int = 0
    """Rank for the LORA model. If 0, no LORA will be used."""

    lora_alpha: int = 16
    """Alpha value for the LORA model."""

    lora_dropout: float = 0.1
    """Dropout rate for the LORA model."""

    lora_full_model: bool = False
    """Whether to use the full model for LORA. If False, only the action head will be trained."""

    dataloader_num_workers: int = 8
    """Number of workers for data loading."""

    report_to: Literal["wandb", "tensorboard"] = "none"
    """Where to report training metrics (e.g., 'wandb', 'tensorboard')."""

    # Data loading parameters
    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "new_embodiment"
    """Embodiment tag to use for training. e.g. 'new_embodiment', 'gr1'"""

    video_backend: Literal["decord", "torchvision_av"] = "decord"
    """Video backend to use for training. [decord, torchvision_av]"""

    # Mixture dataset parameters
    balance_dataset_weights: bool = True
    """Used in LeRobotMixtureDataset. If True, we will balance the dataset weights, by multiplying the total trajectory to each dataset"""

    # Mixture dataset parameters
    balance_trajectory_weights: bool = True
    """Used in LeRobotMixtureDataset. If True, sample trajectories within a dataset weighted by their length; otherwise, equal weighting."""

    ########### 自定义参数 ##############
    use_multi_size_img: bool = False

    action_horizon: int = 16
    """Action horizon to evaluate."""

    ddp_find_unused_parameters: bool = False

    # raw gr00t code: instr_use_episode_index=False
    instr_use_episode_index: bool = True # tasks.jsonl use episode index, otherwise task index

    enable_latent_embedding: bool = False
    """Whether to enable latent embedding. (SigLip2)"""

    enable_last_action_tokens: bool = False # 采用末尾tokens预测action

    reinitialize_action_head: bool = False # 重新初始化DiT

    merge_metadata: bool = False # 预训练不合并多个数据集的metadata

    ########### qwen2.5-vl ##############
    backbone_type: str = "eagle"
    """VLM backbone. ["eagle", qwen2_5_vl]"""

    backbone_model_name_or_path: str = None
    """Model name or path for VLM backbone."""

    select_layer: int = 12
    """Layer index for VLM feature."""

    dit_num_layers: int = -1
    """Layer num for DiT. -1 means use the default setting (16)."""

#####################################################################################
# main training function
#####################################################################################


def main(config: ArgsConfig):
    """Main training function.
    - GR00T N 1.5 use the same transforms, modality configs, and embodiment tag for all datasets here,
        in reality, you can use dataset from different modalities and embodiment tags
    - Ours: 对不同的数据集使用不同的配置
    """

    # ------------ step 1: load dataset ------------
    embodiment_tag = EmbodimentTag("oxe_unified")

    use_qwen_vl = config.backbone_type == "qwen2_5_vl"

    # 1.2 data loader: we will use either single dataset or mixture dataset
    if len(config.dataset_path) == 1:

        # 1.1 modality configs and transforms
        data_config_cls = UnifiedRobotDataConfig(dataset_type=config.data_config)
        modality_configs = data_config_cls.modality_config()
        transforms = data_config_cls.transform(use_qwen_vl=use_qwen_vl, qwen_path=config.backbone_model_name_or_path)

        train_dataset = LeRobotSingleDataset(
            dataset_path=config.dataset_path[0],
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,  # This will override the dataset's embodiment tag to "new_embodiment"
            video_backend=config.video_backend,
            check_stats=False,
            instr_use_episode_index=config.instr_use_episode_index,
        )
    else:
        single_datasets = []
        for p in config.dataset_path:
            assert os.path.exists(p), f"Dataset path {p} does not exist"

            dataset_type = Path(p).stem # .replace('_lerobot', '')

            # 1.1 modality configs and transforms
            data_config_cls = UnifiedRobotDataConfig(dataset_type=dataset_type)
            modality_configs = data_config_cls.modality_config()
            transforms = data_config_cls.transform(use_qwen_vl=use_qwen_vl, qwen_path=config.backbone_model_name_or_path)

            dataset = LeRobotSingleDataset(
                dataset_path=p,
                modality_configs=modality_configs,
                transforms=transforms,
                embodiment_tag=embodiment_tag,
                video_backend=config.video_backend,
                check_stats=False,
                instr_use_episode_index=config.instr_use_episode_index,
            )
            single_datasets.append(dataset)

        data_mixture = []
        for sub_dataset in single_datasets:
            dataset_weight = DATASET_WEIGHTS[sub_dataset.dataset_name]
            data_mixture.append(
                (sub_dataset, dataset_weight)
            )

        train_dataset = LeRobotMixtureDataset(
            # data_mixture=[
            #     (dataset, 1.0)  # we will use equal weights for all datasets
            #     for dataset in single_datasets
            # ],
            data_mixture=data_mixture,
            mode="train",
            balance_dataset_weights=config.balance_dataset_weights,
            balance_trajectory_weights=config.balance_trajectory_weights,
            seed=42,
            metadata_config={
                "percentile_mixing_method": "weighted_average",
            },
            merge_metadata=config.merge_metadata,
            pretrain=True,
        )
        print(f"Loaded {len(single_datasets)} datasets, with {config.dataset_path} ")

    # ------------ step 2: load model ------------
    if config.backbone_type == "qwen2_5_vl":
        model = GR00T_N1_5.init_model(
            pretrained_model_name_or_path=config.base_model_path,
            tune_llm=config.tune_llm,  # backbone's LLM | False
            tune_visual=config.tune_visual,  # backbone's vision tower | False
            tune_projector=config.tune_projector,  # action head's projector | True
            tune_diffusion_model=config.tune_diffusion_model,  # action head's DiT | True
            reinitialize_action_head=config.reinitialize_action_head,  # 是否重新初始化DiT
            ############## qwen2.5-vl ############
            backbone_type=config.backbone_type,  # backbone type, currently only support qwen2_5_vl, eagle
            backbone_model_name_or_path=config.backbone_model_name_or_path,
            select_layer=config.select_layer,  # select_layer=1 means we will use the first layer of the backbone
        )
    else:
        model = GR00T_N1_5.from_pretrained(
            pretrained_model_name_or_path=config.base_model_path,
            tune_llm=config.tune_llm,  # backbone's LLM | False
            tune_visual=config.tune_visual,  # backbone's vision tower | False
            tune_projector=config.tune_projector,  # action head's projector | True
            tune_diffusion_model=config.tune_diffusion_model,  # action head's DiT | True
            reinitialize_action_head=config.reinitialize_action_head,  # 是否重新初始化DiT
        )

    model.update_action_horizon(config.action_horizon)

    if config.enable_latent_embedding:
        model.enable_latent_alignment(
            M=256, hidden_dim=1536
        )
        train_dataset.update_configs(enable_latent_embedding=config.enable_latent_embedding)

        if config.enable_last_action_tokens:
            model.action_head.update_configs(enable_last_action_tokens=config.enable_last_action_tokens)

        print(f"""########################################
####### enable latent embedding ########
enable_last_action_tokens={config.enable_last_action_tokens}
########################################""")

    # Set the model's compute_dtype to bfloat16
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"

    if config.lora_rank > 0:
        model = get_lora_model(
            model,
            rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            action_head_only=not config.lora_full_model,
        )

    # 检查模型的训练参数和冻住参数
    from scripts.train_utils import info_model
    info_model(model)

    # 2.1 modify training args
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        run_name=None,
        remove_unused_columns=False,
        deepspeed="",
        gradient_checkpointing=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=1,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=config.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10.0,
        num_train_epochs=config.num_train_epochs,
        max_steps=-1, # config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        # evaluation_strategy="no",
        save_total_limit=10,
        report_to=config.report_to,
        seed=42,
        do_eval=False,
        ddp_find_unused_parameters=config.ddp_find_unused_parameters,
        ddp_bucket_cap_mb=100,
        torch_compile_mode=None,
        use_cpu=False,
    )

    # 2.2 run experiment
    experiment = TrainRunner(
        train_dataset=train_dataset,
        model=model,
        training_args=training_args,
        resume_from_checkpoint=config.resume,
    )

    # 2.3 run experiment
    experiment.train()


if __name__ == "__main__":
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)

    # Print the tyro config
    print("\n" + "=" * 50)
    print("GR00T FINE-TUNING CONFIGURATION:")
    print("=" * 50)
    for key, value in vars(config).items():
        print(f"{key}: {value}")
    print("=" * 50 + "\n")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

    # Validate GPU configuration
    assert (
        config.num_gpus <= available_gpus
    ), f"Number of GPUs requested ({config.num_gpus}) is greater than the available GPUs ({available_gpus})"
    assert config.num_gpus > 0, "Number of GPUs must be greater than 0"
    print(f"Using {config.num_gpus} GPUs")

    if config.num_gpus == 1:
        # Single GPU mode - set CUDA_VISIBLE_DEVICES=0
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        # Run the script normally
        main(config)
    else:
        if os.environ.get("IS_TORCHRUN", "0") == "1":
            main(config)
        else:
            # Multi-GPU mode - use torchrun
            script_path = Path(__file__).absolute()
            # Remove any existing CUDA_VISIBLE_DEVICES from environment
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                del os.environ["CUDA_VISIBLE_DEVICES"]

            # Use subprocess.run instead of os.system
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={config.num_gpus}",
                "--nnodes=1",  # default to 1 node for now
                str(script_path),
            ]

            # Convert config to command line arguments
            for key, value in vars(config).items():
                if isinstance(value, bool):
                    # For boolean values, use --flag or --no-flag format
                    if value:
                        cmd.append(f"--{key.replace('_', '-')}")
                    else:
                        cmd.append(f"--no-{key.replace('_', '-')}")
                else:
                    # For non-boolean values, use --key value format
                    cmd.append(f"--{key.replace('_', '-')}")

                    # if the value is a list (e.g. dataset_path), we need to add each element in the list
                    if isinstance(value, list):
                        for v in value:
                            cmd.append(str(v))
                    else:
                        cmd.append(str(value))
            print("Running torchrun command: ", cmd)
            env = os.environ.copy()
            env["IS_TORCHRUN"] = "1"
            sys.exit(subprocess.run(cmd, env=env).returncode)
