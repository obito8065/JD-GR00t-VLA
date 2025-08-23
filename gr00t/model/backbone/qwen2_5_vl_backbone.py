# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os

import torch
from torch import nn
from transformers import Qwen2_5_VLForConditionalGeneration, AutoConfig, AutoModel
from transformers.feature_extraction_utils import BatchFeature


class Qwen2_5_VL_Backbone(nn.Module):
    """

    Qwen Template:
        <|im_start|>system
        {系统指令（可选）}
        <|im_end|>
        <|im_start|>user
        {用户输入（可包含文本+图像）}
        <|im_end|>
        <|im_start|>assistant
        {模型生成的回复}
        <|im_end|>
    e.g.
        <|im_start|>system
        You are a helpful assistant.<|im_end|>
        <|im_start|>user
        <|vision_start|><|image_pad|><|vision_end|>put both moka pots on the stove<|im_end|>
        <|im_start|>assistant
    """
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        select_layer: int = 1,
        reproject_vision: bool = False,
        use_flash_attention: bool = False,
        load_bf16: bool = False,
        eagle_path: str | None = None,
        project_to_dim: int = None,
        backbone_type: str | None = None,
        load_from_pretrained: bool = False,
    ):
        """
        Args:
            tune_llm: whether to tune the LLM model (default: True)
            tune_visual: whether to tune the visual model (default: False)
        """
        super().__init__()
        assert not reproject_vision, "Reproject vision is not implemented here, set to False"

        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        if load_from_pretrained:
            # Load the model from a pretrained checkpoint
            print(f"\n================== Qwen2.5-VL Load from pretrained ====================")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name_or_path, trust_remote_code=True
            )
        else:
            print(f"\n================== Qwen2.5-VL Load from config ====================")
            self.model = Qwen2_5_VLForConditionalGeneration(config)
        
        self.model.lm_head = torch.nn.Identity()
        
        if project_to_dim is not None:
            self.linear = torch.nn.Linear(project_to_dim, 2048)
        else:
            self.linear = torch.nn.Identity()
    
        # needed since we don't use these layers. Also saves compute
        while select_layer > 0 and len(self.model.model.layers) > select_layer:
            self.model.model.layers.pop(-1)
        
        self.select_layer = select_layer

    def set_trainable_parameters(self, tune_llm: bool, tune_visual: bool):
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        for p in self.parameters():
            p.requires_grad = True
        if not tune_llm:
            self.model.model.requires_grad_(False)
            self.model.lm_head.requires_grad_(False)
        else:
            self.model.lm_head.requires_grad_(False)
        if not tune_visual:
            self.model.visual.requires_grad_(False)
            # self.model.mlp1.requires_grad_(False)
        print("############# Backbone: Set Trainable Parameters #############")
        print(f"Tune backbone llm: {self.tune_llm}")
        print(f"Tune backbone visual: {self.tune_visual}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_llm and not tune_visual:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Backbone trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No backbone trainable parameters found.")
        # exit()

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if self.model.model and not self.tune_llm:
                self.model.model.eval()
            if self.model.visual and not self.tune_visual:
                self.model.visual.eval()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def forward_qwen(self, vl_input: BatchFeature) -> BatchFeature:
        eagle_prefix = "eagle_"
        eagle_input = {
            k.removeprefix(eagle_prefix): v
            for k, v in vl_input.items()
            if k.startswith(eagle_prefix)
        }
        # del eagle_input["image_sizes"]

        eagle_output = self.model(**eagle_input, output_hidden_states=True, return_dict=True)
        eagle_features = eagle_output.hidden_states[self.select_layer]

        eagle_features = self.linear(eagle_features)
        return eagle_features, eagle_input["attention_mask"]

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()

        eagle_embeds, eagle_mask = self.forward_qwen(vl_input)

        # YL (TODO HACK): to resolve DDP issue when tune_visual=True
        # Ensure all trainable parameters in vision_model are used in the forward pass for DDP compatibility
        if self.training and self.tune_visual:
            dummy_term = torch.tensor(
                0.0, device=eagle_embeds.device, dtype=eagle_embeds.dtype, requires_grad=True
            )
            for param in self.model.visual.parameters():
                if param.requires_grad:
                    dummy_term = dummy_term + 0.0 * param.sum()
            eagle_embeds = eagle_embeds + dummy_term

        return BatchFeature(
            data={"backbone_features": eagle_embeds, "backbone_attention_mask": eagle_mask}
        )  # [B, T2, hidden_size]
