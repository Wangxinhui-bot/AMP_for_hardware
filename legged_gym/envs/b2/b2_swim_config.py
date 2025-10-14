# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import glob
from legged_gym.envs.base.swim_legged_robot_config import SwimLeggedRobotCfg, SwimLeggedRobotCfgPPO

MOTION_FILES = glob.glob('datasets/mocap_motions/*')


class B2SwimCfg(SwimLeggedRobotCfg):
    """B2 robot configuration for swimming simulation"""
    
    class env(SwimLeggedRobotCfg.env):
        num_envs = 4096
        include_history_steps = None
        num_observations = 42
        num_privileged_obs = 48
        reference_state_initialization = True
        reference_state_initialization_prob = 0.85
        amp_motion_files = MOTION_FILES

    class init_state(SwimLeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.42]  # 初始位置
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
        buoyancy_force = 6000.0  # B2机器人的浮力
        buoyancy_center_height = 0.25  # 浮力中心高度
        
        # 其他域随机化参数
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
    runner_class_name = 'AMPOnPolicyRunner'
    
    class algorithm(SwimLeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        amp_replay_buffer_size = 1000000
        num_learning_epochs = 5
        num_mini_batches = 4

    class runner(SwimLeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'b2_swim_example'
        algorithm_class_name = 'AMPPPO'
        policy_class_name = 'ActorCritic'
        max_iterations = 500000

        amp_reward_coef = 2.0
        amp_motion_files = MOTION_FILES
        amp_num_preload_transitions = 2000000
        amp_task_reward_lerp = 0.3
        amp_discr_hidden_dims = [1024, 512]

        min_normalized_std = [0.05, 0.02, 0.05] * 4
