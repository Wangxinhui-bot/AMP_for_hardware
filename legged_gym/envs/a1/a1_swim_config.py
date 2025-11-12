# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from legged_gym.envs.base.swim_legged_robot_config import SwimLeggedRobotCfg, SwimLeggedRobotCfgPPO


class A1SwimCfg(SwimLeggedRobotCfg):
    class env(SwimLeggedRobotCfg.env):
        num_envs = 4096
        include_history_steps = None
        episode_length_s = 10
        num_observations = 44  # 增加2个维度：sin(phase) 和 cos(phase)
        num_privileged_obs = 50  # 增加2个维度：sin(phase) 和 cos(phase)
        reference_state_initialization = False
        reference_state_initialization_prob = 0.85

    class init_state(SwimLeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 2.0]
        default_joint_angles = {
            # A1 关节名参考 a1_config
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
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a1/urdf/a1.urdf'
        foot_name = 'foot'
        penalize_contacts_on = ['thigh', 'calf']
        terminate_after_contacts_on = ['base', 'FL_calf', 'FR_calf', 'RL_calf', 'RR_calf', 'FL_thigh', 'FR_thigh', 'RL_thigh', 'RR_thigh']
        self_collisions = 0

    class domain_rand(SwimLeggedRobotCfg.domain_rand):
        # 浮力
        enable_buoyancy = True
        buoyancy_force = 200.0
        buoyancy_pos_offset = [0.0, 0.0, 0.2]
        # buoyancy_body_name = 'buoyancy_link'  # 如未在 a1 urdf 添加，可设为 None

        # 水面与几何近似
        water_level = 2.0
        base_half_height = 0.1

        # 身体阻力（仅二次项，按轴系数）
        enable_drag = True
        drag_quadratic = [1.0, 100.0, 100.0]
        # drag_quadratic = [0.0, 0.0, 100.0]

        # 腿阻力（仅二次项，按轴系数）
        enable_leg_drag = True
        leg_drag_quadratic = [10.0, 0.0, 5.0]
        # leg_drag_quadratic = [0.0, 0.0, 0.0]

        # 可视化
        visualize_forces = True
        visualize_force_scale = 1e-1
        visualize_buoyancy = False
        visualize_buoyancy_size = 0.07
        visualize_force_thickness = 0.02
        # 阻力可视化开关
        visualize_body_drag = True
        visualize_leg_drag = True
        visualize_water = True
        visualize_water_size = 1.5

        # 调试
        buoyancy_debug_interval = 1
        disable_actions = False
        hold_initial_pose = False
        debug_logging = False
        #步态调试（对角步态：FR&RL 同相，FL&RR 反相）
        gait_debug = True
        gait_freq = 1.2
        gait_amp_hip = 0.3
        gait_amp_thigh = 1.57
        gait_amp_calf = 1.57

        

        # 域随机
        randomize_gains = False

    class rewards(SwimLeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.25

        class scales(SwimLeggedRobotCfg.rewards.scales):
            termination = 0.0
            tracking_lin_vel = 1.5 * 1. / (.005 * 6)
            tracking_ang_vel = 0.5 * 1. / (.005 * 6)
            lin_vel_y = 0.0
            lin_vel_z = 0.0
            ang_vel_xy = 0.0
            orientation = 0.0
            torques = 0.0
            dof_vel = 1.0 * 1. / (.005 * 6)*1e-6
            dof_acc = 1.0 * 1. / (.005 * 6)*1e-9
            base_height = 0.0
            feet_air_time = 0.0
            collision = 1.0 * 1. / (.005 * 6)
            feet_stumble = 0.0
            action_rate = 1.0 * 1. / (.005 * 6)*1e-6
            stand_still = 0.0
            dof_pos_limits = 1.0 * 1. / (.005 * 6)
            yaw = -1.0 * 1. / (.005 * 6)  # 惩罚 yaw 偏离初始位置
            gait_tracking = 1.0 * 1. / (.005 * 6)  # 奖励追踪步态生成器生成的步态


    # 覆盖命令范围：固定向前 0.2 m/s，无侧向与偏航
    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 4
        resampling_time = 10.
        heading_command = False
        class ranges:
            # lin_vel_x = [10.0, 10.0]
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [-0, 0]
            heading = [-3.14, 3.14]
            # lin_vel_x = [1.0, 1.0]
            # lin_vel_y = [0.0, 0.0]
            # ang_vel_yaw = [0.0, 0.0]
            # heading = [-3.14, 3.14]


class A1SwimCfgPPO(SwimLeggedRobotCfgPPO):
    runner_class_name = 'OnPolicyRunner'

    class algorithm(SwimLeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4
        # 可按需添加 PPO 相关参数，如 learning_rate、clip_param 等

    class runner(SwimLeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'a1_swim_example'
        algorithm_class_name = 'PPO'
        policy_class_name = 'ActorCritic'
        max_iterations = 500000
        min_normalized_std = [0.05, 0.02, 0.05] * 4


