# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from legged_gym.envs.base.swim_legged_robot_config import SwimLeggedRobotCfg, SwimLeggedRobotCfgPPO


class B2SwimCfg(SwimLeggedRobotCfg):
    """B2 robot configuration for swimming simulation"""
    
    class env(SwimLeggedRobotCfg.env):
        num_envs = 4096
        include_history_steps = None
        num_observations = 42
        num_privileged_obs = 48
        reference_state_initialization = False
        reference_state_initialization_prob = 0.85

    class init_state(SwimLeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 1.0]  # 初始位置：与 water_level 保持一致，贴近水面
        default_joint_angles = {
            'FL_hip_joint': 0.0,
            'RL_hip_joint': 0.0,
            'FR_hip_joint': 0.0,
            'RR_hip_joint': 0.0,
            'FL_thigh_joint': 0.9,
            'RL_thigh_joint': 0.9,
            'FR_thigh_joint': 0.9,
            'RR_thigh_joint': 0.9,
            'FL_calf_joint': -1.8,
            'RL_calf_joint': -1.8,
            'FR_calf_joint': -1.8,
            'RR_calf_joint': -1.8,
        }

    class control(SwimLeggedRobotCfg.control):
        control_type = 'P'
        stiffness = {'joint': 80.}
        damping = {'joint': 1.0}
        action_scale = 0.25
        decimation = 6

    class terrain(SwimLeggedRobotCfg.terrain):
        mesh_type = 'plane'
        measure_heights = False

    class asset(SwimLeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/b2/urdf/b2.urdf'
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = [
            "base", "FL_calf", "FR_calf", "RL_calf", "RR_calf",
            "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"]
        self_collisions = 0

    class domain_rand(SwimLeggedRobotCfg.domain_rand):
        # 继承浮力参数
        enable_buoyancy = True
        buoyancy_force = 500.0  # B2机器人的浮力
        buoyancy_pos_offset = [0.0, 0.0, 0.2]  # 将浮力施力点置于质心上方/前方（m）
        

        # 新增：水面与基座几何近似参数
        water_level = 2.0  # 水面z高度 (m)
        base_half_height = 0.22  # B2基座近似半高 (m)
        visualize_water = True
        visualize_water_size = 1.5
        
        # 阻力相关参数（覆盖基础配置）
        enable_drag = False
        drag_quadratic = [10.0, 10.0, 10.0]

        

        # 调试输出
        buoyancy_debug_interval = 50
        # buoyancy_debug_path = '/home/lkn/paddle_rl/1-opensource/AMP_for_hardware/logs/b2_swim_debug.txt'

        # 可视化
        visualize_forces = True
        visualize_force_scale = 1e-3
        # visualize_force_scale = 1
        visualize_buoyancy = True
        visualize_buoyancy_size = 1
        visualize_force_thickness = 0.02
        buoyancy_body_name = 'buoyancy_link'  # 将浮力施加到该刚体上
        
        # 其他域随机化参数
        randomize_friction = False
        friction_range = [0.25, 1.75]
        randomize_base_mass = False
        added_mass_range = [-1., 1.]
        push_robots = False
        push_interval_s = 15
        max_push_vel_xy = 1.0
        randomize_gains = False
        stiffness_multiplier_range = [0.9, 1.1]
        damping_multiplier_range = [0.9, 1.1]

        # 调试：关闭动作输出
        hold_initial_pose = True
        disable_actions = False #直接关掉力矩

    class rewards(SwimLeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.25
        
        class scales(SwimLeggedRobotCfg.rewards.scales):
            termination = 0.0
            tracking_lin_vel = 1.5 * 1. / (.005 * 6)
            tracking_ang_vel = 0.5 * 1. / (.005 * 6)
            lin_vel_z = 0.0
            ang_vel_xy = 0.0
            orientation = 0.0
            torques = 0.0
            dof_vel = 0.0
            dof_acc = 0.0
            base_height = 0.0
            feet_air_time = 0.0
            collision = 0.0
            feet_stumble = 0.0
            action_rate = 0.0
            stand_still = 0.0
            dof_pos_limits = 0.0

    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 4
        resampling_time = 10.
        heading_command = False
        class ranges:
            lin_vel_x = [-1.0, 2.0]
            lin_vel_y = [-0.3, 0.3]
            ang_vel_yaw = [-1.57, 1.57]
            heading = [-3.14, 3.14]


class B2SwimCfgPPO(SwimLeggedRobotCfgPPO):
    """PPO configuration for B2 swimming robot"""
    runner_class_name = 'OnPolicyRunner'
    
    class algorithm(SwimLeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4

    class runner(SwimLeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'b2_swim_example'
        algorithm_class_name = 'PPO'
        policy_class_name = 'ActorCritic'
        max_iterations = 500000

        min_normalized_std = [0.05, 0.02, 0.05] * 4
