# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from .legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class SwimLeggedRobotCfg(LeggedRobotCfg):
    """Configuration for swimming legged robot"""
    
    class domain_rand(LeggedRobotCfg.domain_rand):
        # 继承原有的域随机化参数
        randomize_friction = True
        friction_range = [0.25, 1.75]
        randomize_base_mass = True
        added_mass_range = [-1., 1.]
        push_robots = True
        push_interval_s = 15
        max_push_vel_xy = 1.0
        randomize_gains = True
        stiffness_multiplier_range = [0.9, 1.1]
        damping_multiplier_range = [0.9, 1.1]
        
        # 新增浮力相关参数
        enable_buoyancy = True
        buoyancy_force = 50.0  # 浮力大小 (N)
        buoyancy_center_height = 0.2  # 浮力中心高度 (m)
        
        # 可选：浮力随机化
        randomize_buoyancy = False
        buoyancy_force_range = [30.0, 70.0]  # 浮力范围
        buoyancy_center_range = [0.1, 0.3]  # 浮力中心高度范围


class SwimLeggedRobotCfgPPO(LeggedRobotCfgPPO):
    """PPO configuration for swimming legged robot"""
    pass
