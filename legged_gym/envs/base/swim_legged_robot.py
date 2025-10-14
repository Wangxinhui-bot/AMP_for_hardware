# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import numpy as np
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import *

from .legged_robot import LeggedRobot


class SwimLeggedRobot(LeggedRobot):
    """Legged robot with buoyancy force for swimming simulation"""
    
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        
        # 初始化浮力相关参数
        self.buoyancy_force = getattr(self.cfg.domain_rand, 'buoyancy_force', 0.0)
        self.enable_buoyancy = getattr(self.cfg.domain_rand, 'enable_buoyancy', False)
        self.buoyancy_center_height = getattr(self.cfg.domain_rand, 'buoyancy_center_height', 0.0)
        
        # 获取基座刚体索引
        if self.enable_buoyancy:
            self._init_buoyancy()
    
    def _init_buoyancy(self):
        """Initialize buoyancy force parameters"""
        # 获取基座刚体索引
        try:
            self.base_body_idx = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.actor_handles[0], "base", gymapi.DOMAIN_ACTOR)
        except:
            # 如果找不到"base"，尝试其他可能的名称
            body_names = self.gym.get_asset_rigid_body_names(self.gym.get_actor_asset(self.envs[0], self.actor_handles[0]))
            for name in body_names:
                if "base" in name.lower() or "trunk" in name.lower():
                    self.base_body_idx = self.gym.find_actor_rigid_body_index(
                        self.envs[0], self.actor_handles[0], name, gymapi.DOMAIN_ACTOR)
                    break
            else:
                # 默认使用第一个刚体
                self.base_body_idx = 0
        
        print(f"Buoyancy enabled: force={self.buoyancy_force}N, center_height={self.buoyancy_center_height}m")
    
    def step(self, actions):
        """Override step to add buoyancy force"""
        # 调用父类的step方法
        policy_obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states = super().step(actions)
        
        # 应用浮力
        if self.enable_buoyancy:
            self._apply_buoyancy_force()
        
        return policy_obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states
    
    def _apply_buoyancy_force(self):
        """Apply upward buoyancy force to robot base"""
        if not self.enable_buoyancy or self.buoyancy_force <= 0:
            return
        
        # 计算浮力应用位置（基座位置 + 浮力中心高度）
        buoyancy_pos = self.root_states[:, :3].clone()
        buoyancy_pos[:, 2] += self.buoyancy_center_height
        
        # 创建浮力张量，形状为 (num_envs, num_bodies, 3)
        # 只对基座刚体（索引0）应用浮力
        forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        forces[:, 0, 2] = self.buoyancy_force  # 只对第一个刚体（基座）应用Z轴向上的力
        
        # 创建力位置张量，形状为 (num_envs, num_bodies, 3)
        force_positions = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        force_positions[:, 0, :] = buoyancy_pos  # 只在基座位置应用力
        
        # 使用正确的API方法：apply_rigid_body_force_at_pos_tensors
        self.gym.apply_rigid_body_force_at_pos_tensors(
            self.sim,
            gymtorch.unwrap_tensor(forces),
            gymtorch.unwrap_tensor(force_positions),
            gymapi.ENV_SPACE
        )
    
    def _reset_root_states(self, env_ids):
        """Override reset to handle buoyancy in water environment"""
        # 调用父类方法
        super()._reset_root_states(env_ids)
        
        # 如果启用浮力，调整初始位置到水面附近
        if self.enable_buoyancy and self.buoyancy_center_height > 0:
            # 将机器人基座位置调整到水面附近
            water_surface_height = self.buoyancy_center_height
            self.root_states[env_ids, 2] = water_surface_height
    
    def _reset_root_states_amp(self, env_ids, frames):
        """Override AMP reset to handle buoyancy in water environment"""
        # 调用父类方法
        super()._reset_root_states_amp(env_ids, frames)
        
        # 如果启用浮力，调整初始位置到水面附近
        if self.enable_buoyancy and self.buoyancy_center_height > 0:
            water_surface_height = self.buoyancy_center_height
            self.root_states[env_ids, 2] = water_surface_height
