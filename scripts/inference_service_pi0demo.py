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

from dataclasses import dataclass
from typing import Literal, Any, Dict
import torch
import numpy as np
import tyro

from eval_pi0_server.robot import  RobotInferenceServer,BasePolicy




@dataclass
class ArgsConfig:
    """Command line arguments for the inference service."""

    model_path: str = "pi0model/Pi0-VLA-7B"
    """Path to the model checkpoint directory."""
    
    port: int = 8814
    """The port number for the server."""

    host: str = "localhost"
    """The host address for the server."""

    server: bool = False
    """Whether to run the server."""

    api_token: str = None
    """API token for authentication. If not provided, authentication is disabled."""




#####################################################################################

class Pi0Policy(BasePolicy):
    """
    一个包装了 Pi0 VLA 模型的策略类。
    你需要在这里实现真实的模型加载和推理逻辑。
    """
    def __init__(self, model_path: str):
        """
        初始化函数，加载 Pi0 模型。
        """
        self.model_path = model_path
        # TODO: 在这里加载你的 Pi0 模型
        # self.pi0_model = load_your_pi0_model(model_path)
        print(f"Pi0Policy: Mock model loaded for path '{model_path}'.")

    def _check_state_is_batched(self, obs: Dict[str, Any]) -> bool:
        """ 判断状态是否是批量的，对应simulator的多个并行的n_envs """
        for k, v in obs.items():
            if "state" in k and len(v.shape) < 3:  # (B, Time, Dim)
                return False
        return True
    
        # Helper functions
    def unsqueeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unsqueeze the values of a dictionary.
        This converts the data to be batched of size 1.
        """
        unsqueezed_data = {}
        for k, v in data.items():
            if isinstance(v, np.ndarray):
                unsqueezed_data[k] = np.expand_dims(v, axis=0)
            elif isinstance(v, list):
                unsqueezed_data[k] = np.array(v)
            elif isinstance(v, torch.Tensor):
                unsqueezed_data[k] = v.unsqueeze(0)
            else:
                unsqueezed_data[k] = v
        return unsqueezed_data

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """
        这是核心函数：接收从客户端发来的观测数据，返回动作。
        """
        # print(f"Pi0Policy: Received observation with keys: {observations.keys()}")
        # is_batched = self._check_state_is_batched(observations)
        # if not is_batched:
        #     observations = self.upsqueeze_dict_values(observations)
            
        # # NOTE(YL): ensure keys are all in numpy array
        # for k, v in observations.items():
        #     if not isinstance(v, np.ndarray):
        #         observations[k] = np.array(v)

        """ 这里需要切换成pi0的推理policy"""
        # normalized_input = self.apply_transforms(observations)

        # normalized_action = self._get_action_from_normalized_input(normalized_input)
        # unnormalized_action = self._get_unnormalized_action(normalized_action)
        
        # if not is_batch:
        #     unnormalized_action = squeeze_dict_values(unnormalized_action)
        # return unnormalized_action
        
        
        """ 这里是一个随机生成的动作示例"""
        # --- 返回一个随机动作，用于测试 ---
        # 确保返回的字典结构和 keys 与环境 step() 函数期望的一致
        action_horizon = 16 # 假设动作序列长度为16
        batchsize = 1  # 假设 batch size 为4
        unnormlized_action = {
            "action.left_arm": np.random.rand(batchsize, action_horizon, 7).astype(np.float32),
            "action.right_arm": np.random.rand(batchsize, action_horizon, 7).astype(np.float32),
            "action.left_hand": np.random.rand(batchsize, action_horizon, 6).astype(np.float32),
            "action.right_hand": np.random.rand(batchsize, action_horizon, 6).astype(np.float32),
            "action.waist": np.random.rand(batchsize, action_horizon, 3).astype(np.float32),
            
        }
        # -------------------------------------------

        return unnormlized_action
    

def main(args: ArgsConfig):
    if args.server:
        # Create a policy
        
        policy = Pi0Policy(
            model_path=args.model_path,
            
        )

        # Start the server: server will get observations from client and return actions
        server = RobotInferenceServer(policy, port=args.port, api_token=args.api_token)
        server.run()

    
    else:
        raise ValueError("Please specify --server ")


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    main(config)

