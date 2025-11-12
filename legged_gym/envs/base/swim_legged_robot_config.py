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
        buoyancy_force = 50.0  # 满浸没时的最大浮力 (N)
        # 浮力施力点相对质心在本体系的三维偏移 [x, y, z]（m）
        buoyancy_pos_offset = [0.0, 0.0, 0.0]
        buoyancy_body_name = None    # 可选：浮力施加的刚体名（默认为基座）

        # 新增：水面高度与基座几何近似
        water_level = 0.0  # 水面z高度 (m)
        base_half_height = 0.15  # 基座几何近似半高 (m)，用于估计浸没比例

        # 阻力相关参数（流体拖曳）
        enable_drag = True                 # 开启/关闭阻力
        # 仅使用二次阻力：按轴系数 [kx, ky, kz]（N·s^2/m^2）
        drag_quadratic = [0.0, 0.0, 0.0]

        

        # 可视化
        visualize_forces = False           # 是否在viewer中画出施加的力
        visualize_force_scale = 0.01       # 力的可视化缩放（m/N）
        visualize_buoyancy = False         # 是否可视化浮心位置
        visualize_buoyancy_size = 0.05     # 浮心标记尺寸（m）
        visualize_force_thickness = 0.01   # 力矢量粗细（通过平行偏移多画几根线，单位m）
        visualize_water = False            # 是否绘制水面
        visualize_water_size = 1.0        # 水面可视化半尺寸（在x/y方向各 ±size）
        
        # 可选：浮力随机化
        randomize_buoyancy = False
        buoyancy_force_range = [30.0, 70.0]  # 浮力范围
        buoyancy_center_range = [0.1, 0.3]  # 兼容旧参数（可忽略）

        # 调试控制
        disable_actions = False            # 关闭动作输出（将电机力矩置零）
        hold_initial_pose = False          # 持位：将动作置零，用PD围绕default_dof_pos保持
        debug_logging = False              # 调试打印/写文件开关（总开关）


class SwimLeggedRobotCfgPPO(LeggedRobotCfgPPO):
    """PPO configuration for swimming legged robot"""
    pass
