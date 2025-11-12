# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import os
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
        # 新增：水面与基座几何近似
        self.water_level = getattr(self.cfg.domain_rand, 'water_level', 0.0)
        self.base_half_height = getattr(self.cfg.domain_rand, 'base_half_height', 0.15)
        # 浮力施力点偏置（本体系），正值：+Z 向上，+X 向前
        self.buoyancy_pos_offset = getattr(self.cfg.domain_rand, 'buoyancy_pos_offset', [0.0, 0.0, 0.0])
      # 调试：打印频率（步数间隔）
        self.buoyancy_debug_interval = getattr(self.cfg.domain_rand, 'buoyancy_debug_interval', 5)
        self._buoy_debug_step = 0
        # 调试：输出文件路径（可通过配置覆盖）
        self.buoyancy_debug_path = getattr(self.cfg.domain_rand, 'buoyancy_debug_path', None)
        if self.buoyancy_debug_path is None:
            try:
                from legged_gym import LEGGED_GYM_ROOT_DIR
                self.buoyancy_debug_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 'buoyancy_debug.txt')
            except Exception:
                self.buoyancy_debug_path = os.path.join('logs', 'buoyancy_debug.txt')
        os.makedirs(os.path.dirname(self.buoyancy_debug_path), exist_ok=True)

        

        # 可视化参数
        self.visualize_forces = getattr(self.cfg.domain_rand, 'visualize_forces', False)
        self.visualize_force_scale = getattr(self.cfg.domain_rand, 'visualize_force_scale', 0.1)
        self.visualize_buoyancy = getattr(self.cfg.domain_rand, 'visualize_buoyancy', False)
        self.visualize_buoyancy_size = getattr(self.cfg.domain_rand, 'visualize_buoyancy_size', 0.05)
        self.visualize_force_thickness = getattr(self.cfg.domain_rand, 'visualize_force_thickness', 0.01)
        # 只要有任一可视化开关开启，就启用调试绘制
        if self.visualize_forces or self.visualize_buoyancy or getattr(self.cfg.domain_rand, 'visualize_water', False):
            self.debug_viz = True  # 让基类在每帧调用 _draw_debug_vis
        self._viz_forces = None
        self._viz_force_pos = None
        self._viz_buoy_pos = None
        self._viz_drag_forces = None
        self._viz_drag_pos = None
        # 分开缓存：身体阻力与腿部阻力
        self._viz_drag_forces_body = None
        self._viz_drag_pos_body = None
        self._viz_drag_forces_leg = None
        self._viz_drag_pos_leg = None
        self._viz_buoy_forces = None  # 新增：浮力向量缓存
        self._viz_buoy_force_pos = None  # 新增：浮力作用点缓存（含body维度）
        self._viz_buoy_center = None  # 新增：浮心中心（=作用点）
        self._viz_buoy_column_center = None  # 新增：柱体中心（偏移后的中点）
        self._viz_buoy_z_axis = None   # 新增：本体z轴（世界系）
        self._viz_gravity_force = None  # 新增：重力向量缓存
        self._viz_gravity_pos = None    # 新增：重力作用点缓存
        
        # 水面可视化
        self.visualize_water = getattr(self.cfg.domain_rand, 'visualize_water', False)
        self.visualize_water_size = getattr(self.cfg.domain_rand, 'visualize_water_size', 1.0)
        # 阻力可视化细分开关
        self.visualize_body_drag = getattr(self.cfg.domain_rand, 'visualize_body_drag', False)
        self.visualize_leg_drag = getattr(self.cfg.domain_rand, 'visualize_leg_drag', False)

        # 阻力相关参数（流体拖曳）
        self.enable_drag = getattr(self.cfg.domain_rand, 'enable_drag', True)
        # 仅二次阻力，支持按轴系数
        self.drag_quadratic = getattr(self.cfg.domain_rand, 'drag_quadratic', [0.0, 0.0, 0.0])
        # 取消阻力施力点偏移功能，统一在基座位置施加
        # 阻力调试打印设置（默认为与浮力相同的间隔）
        self.drag_debug_interval = getattr(self.cfg.domain_rand, 'drag_debug_interval', self.buoyancy_debug_interval)
        # 总调试开关
        self.debug_logging = getattr(self.cfg.domain_rand, 'debug_logging', True)
        if not self.debug_logging:
            self.buoyancy_debug_interval = 0
            self.drag_debug_interval = 0
        self._drag_debug_step = 0
        # 腿部阻力调试输出文件
        try:
            from legged_gym import LEGGED_GYM_ROOT_DIR
            self.leg_drag_debug_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 'leg_drag_debug.txt')
        except Exception:
            self.leg_drag_debug_path = os.path.join('logs', 'leg_drag_debug.txt')
        os.makedirs(os.path.dirname(self.leg_drag_debug_path), exist_ok=True)
        
        # 步态调试（对角步态，正弦曲线）
        self.gait_debug = getattr(self.cfg.domain_rand, 'gait_debug', False)
        self.gait_freq = float(getattr(self.cfg.domain_rand, 'gait_freq', 1.0))  # Hz
        # 关节幅值（弧度），可分别控制三类关节
        self.gait_amp_hip = float(getattr(self.cfg.domain_rand, 'gait_amp_hip', 0.3))
        self.gait_amp_thigh = float(getattr(self.cfg.domain_rand, 'gait_amp_thigh', 0.6))
        self.gait_amp_calf = float(getattr(self.cfg.domain_rand, 'gait_amp_calf', 0.6))
        self._time = 0.0
        self._gait_phase = None  # 相位（从观察中提取或计算）
        # 预解析A1关节名索引（若可用）
        self._gait_joint_indices = None
        try:
            name_to_idx = {self.dof_names[i]: i for i in range(self.num_dofs)}
            def get_idx(n):
                return name_to_idx[n] if n in name_to_idx else None
            groups = {
                'FR': {
                    'hip': get_idx('FR_hip_joint'),
                    'thigh': get_idx('FR_thigh_joint'),
                    'calf': get_idx('FR_calf_joint'),
                    'phase': 0.0,
                },
                'RL': {
                    'hip': get_idx('RL_hip_joint'),
                    'thigh': get_idx('RL_thigh_joint'),
                    'calf': get_idx('RL_calf_joint'),
                    'phase': 0.0,
                },
                'FL': {
                    'hip': get_idx('FL_hip_joint'),
                    'thigh': get_idx('FL_thigh_joint'),
                    'calf': get_idx('FL_calf_joint'),
                    'phase': np.pi,
                },
                'RR': {
                    'hip': get_idx('RR_hip_joint'),
                    'thigh': get_idx('RR_thigh_joint'),
                    'calf': get_idx('RR_calf_joint'),
                    'phase': np.pi,
                },
            }
            # 若关键关节均存在则保存
            any_idx = [v[k] for g,v in groups.items() for k in ['hip','thigh','calf'] if v[k] is not None]
            if len(any_idx) > 0:
                self._gait_joint_indices = groups
        except Exception:
            self._gait_joint_indices = None

        
        # 获取基座刚体索引
        if self.enable_buoyancy:
            self._init_buoyancy()
        
        # 缓存阻力施力刚体：FL_hip 与 RR_hip（严格按URDF大小写；找不到则回退到 base；再退回尝试小写）
        def _find_body_idx(name_primary, name_fallback=None):
            try:
                return self.gym.find_actor_rigid_body_index(
                    self.envs[0], self.actor_handles[0], name_primary, gymapi.DOMAIN_ACTOR)
            except Exception:
                if name_fallback is not None:
                    try:
                        return self.gym.find_actor_rigid_body_index(
                            self.envs[0], self.actor_handles[0], name_fallback, gymapi.DOMAIN_ACTOR)
                    except Exception:
                        pass
                return getattr(self, 'base_body_idx', 0)

        self.fl_hip_idx = _find_body_idx("FL_hip", "fl_hip")
        self.rr_hip_idx = _find_body_idx("RR_hip", "rr_hip")

        # 读取腿部独立阻力参数并解析8个刚体索引（FR/FL/RR/RL 的 thigh 与 calf）
        self.enable_leg_drag = getattr(self.cfg.domain_rand, 'enable_leg_drag', False)
        self.leg_drag_quadratic = getattr(self.cfg.domain_rand, 'leg_drag_quadratic', [0.0, 0.0, 0.0])
        self.leg_drag_body_indices = []
        if self.enable_leg_drag:
            leg_body_names = [
                "FR_thigh", "FR_calf",
                "FL_thigh", "FL_calf",
                "RR_thigh", "RR_calf",
                "RL_thigh", "RL_calf",
            ]
            for nm in leg_body_names:
                try:
                    idx = self.gym.find_actor_rigid_body_index(
                        self.envs[0], self.actor_handles[0], nm, gymapi.DOMAIN_ACTOR)
                except Exception:
                    # 小写回退，再不行则用 base
                    try:
                        idx = self.gym.find_actor_rigid_body_index(
                            self.envs[0], self.actor_handles[0], nm.lower(), gymapi.DOMAIN_ACTOR)
                    except Exception:
                        idx = getattr(self, 'base_body_idx', 0)
                self.leg_drag_body_indices.append(idx)
        
        # 读取质量（用于重力可视化）：记录基座质量与总质量
        try:
            env0 = self.envs[0]
            actor0 = self.actor_handles[0]
            body_props = self.gym.get_actor_rigid_body_properties(env0, actor0)
            idx0 = getattr(self, 'base_body_idx', 0)
            self._base_mass = torch.tensor(body_props[idx0].mass, device=self.device, dtype=torch.float32)
            total_mass = 0.0
            for bp in body_props:
                total_mass += float(bp.mass)
            self._total_mass = torch.tensor(total_mass, device=self.device, dtype=torch.float32)
        except Exception:
            self._base_mass = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            self._total_mass = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        
        # 调试：关闭动作输出 / 持位
        self.disable_actions = getattr(self.cfg.domain_rand, 'disable_actions', False)
        self.hold_initial_pose = getattr(self.cfg.domain_rand, 'hold_initial_pose', False)

        # 获取并包装刚体状态张量（用于基座COM位置/姿态/速度）
        try:
            rb_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
            self.rb_states = gymtorch.wrap_tensor(rb_state_tensor)  # shape: (num_envs*num_bodies, 13)
        except Exception:
            self.rb_states = None
       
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
        # # 可选：指定浮力施力的刚体名（例如 b2 的 buoyancy_link）
        # self.buoyancy_body_name = getattr(self.cfg.domain_rand, 'buoyancy_body_name', None)
        # if self.buoyancy_body_name:
        #     try:
        #         self.buoy_body_idx = self.gym.find_actor_rigid_body_index(
        #             self.envs[0], self.actor_handles[0], self.buoyancy_body_name, gymapi.DOMAIN_ACTOR)
        #     except Exception:
        #         self.buoy_body_idx = self.base_body_idx
        # else:
        #     self.buoy_body_idx = self.base_body_idx
        
        if self.debug_logging:
            print(
                f"Buoyancy enabled: F_max={self.buoyancy_force}N, "
                f"water_level={self.water_level}m, base_half_height={self.base_half_height}m"
            )
            print(
                f"Drag enabled={self.enable_drag}, k2(vec)={self.drag_quadratic}"
            )
    
    def _generate_gait(self, phase=None):
        """步态生成器：生成四腿同步划水的期望角度
        
        划水模式：
        - 前1/4周期（0-π/2）：向后划水（产生推进力）
        - 后3/4周期（π/2-2π）：恢复（回到初始位置）
        
        Args:
            phase: 相位值（0 到 2π），如果为 None 则从 _time 计算
        
        Returns:
            torch.Tensor: 期望关节角度，shape (num_envs, num_dof)
        """
        if not self.gait_debug or self._gait_joint_indices is None:
            return None
        
        # 计算当前相位（0 到 2π）
        if phase is None:
            # 如果没有提供相位，从 _time 计算（向后兼容）
            phase_offset = 0.0
            w = 2.0 * np.pi * self.gait_freq
            current_phase = (w * self._time + phase_offset) % (2.0 * np.pi)
        else:
            # 使用提供的相位（从观察中提取）
            current_phase = phase % (2.0 * np.pi)
        
        desired = self.default_dof_pos.repeat(self.num_envs, 1)
        G = self._gait_joint_indices
        
        # 判断当前处于划水阶段还是恢复阶段
        # 0 到 π/2：划水阶段
        # π/2 到 2π：恢复阶段
        is_paddling = current_phase < (np.pi / 2.0)
        
        # 为所有四条腿设置相同的划水动作
        leg_groups = ['FL', 'FR', 'RL', 'RR']
        for leg_name in leg_groups:
            if leg_name in G:
                j_hip = G[leg_name].get('hip')
                j_th = G[leg_name].get('thigh')
                j_cf = G[leg_name].get('calf')
                
                if j_hip is not None:
                    desired[:, j_hip] = self.default_dof_pos[:, j_hip]
                
                if j_th is not None:
                    # thigh 使用与 calf 相同的划水模式：四分之一周期划水，四分之三周期恢复
                    if is_paddling:
                        # 划水阶段：thigh 向后划（从 0 到 amp）
                        paddle_progress = current_phase / (np.pi / 2.0)  # 0 到 1
                        desired[:, j_th] = self.default_dof_pos[:, j_th] + self.gait_amp_thigh * paddle_progress
                    else:
                        # 恢复阶段：thigh 快速回到初始位置
                        recovery_phase = current_phase - (np.pi / 2.0)  # 0 到 3π/2
                        recovery_progress = 1.0 - (recovery_phase / (3.0 * np.pi / 2.0))  # 从 1 到 0
                        recovery_progress = np.clip(recovery_progress, 0.0, 1.0)
                        desired[:, j_th] = self.default_dof_pos[:, j_th] + self.gait_amp_thigh * recovery_progress
                
                if j_cf is not None:
                    if is_paddling:
                        # 划水阶段：calf 向后划（从 0 到 amp）
                        # 使用线性插值：phase 从 0 到 π/2，amp 从 0 到 gait_amp_calf
                        paddle_progress = current_phase / (np.pi / 2.0)  # 0 到 1
                        desired[:, j_cf] = self.default_dof_pos[:, j_cf] + self.gait_amp_calf * paddle_progress
                    else:
                        # 恢复阶段：calf 快速回到初始位置
                        # 使用指数衰减或线性恢复
                        # 简化：直接回到初始位置（或使用平滑过渡）
                        recovery_phase = current_phase - (np.pi / 2.0)  # 0 到 3π/2
                        recovery_progress = 1.0 - (recovery_phase / (3.0 * np.pi / 2.0))  # 从 1 到 0
                        recovery_progress = np.clip(recovery_progress, 0.0, 1.0)
                        desired[:, j_cf] = self.default_dof_pos[:, j_cf] + self.gait_amp_calf * recovery_progress
        
        return desired
    
    def step(self, actions):
        """Override step to apply external forces before simulate in each substep."""
        # actions
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # render
        self.render()

        # substeps (decimation)
        for _ in range(self.cfg.control.decimation):
            # 更新时间（子步dt）并计算相位
            if self.gait_debug:
                self._time += float(self.sim_params.dt)
                # 计算当前相位（0 到 2π）
                phase_offset = 0.0
                w = 2.0 * np.pi * self.gait_freq
                self._gait_phase = (w * self._time + phase_offset) % (2.0 * np.pi)
            # torques from policy / 可选：持位（将动作置零，使PD指向 default_dof_pos）
            if self.hold_initial_pose and not self.gait_debug:
                self.actions = torch.zeros_like(self.actions)
            # 应用步态调试模式：四腿同步划水
            if self.gait_debug:
                # 使用计算的相位
                phase = self._gait_phase if hasattr(self, '_gait_phase') and self._gait_phase is not None else None
                desired = self._generate_gait(phase=phase)
                if desired is not None:
                    # 将期望角度映射为动作（反映到 action_scale 上）
                    action_scale = self.cfg.control.action_scale
                    self.actions = (desired - self.default_dof_pos) / float(action_scale)
                    clip_actions = self.cfg.normalization.clip_actions
                    self.actions = torch.clip(self.actions, -clip_actions, clip_actions)
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            if self.disable_actions:
                self.torques.zero_()
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))

            # refresh root states for force computation at start of substep
            self.gym.refresh_actor_root_state_tensor(self.sim)
            # refresh rigid body states to read COM pose/vel
            if self.rb_states is not None:
                self.gym.refresh_rigid_body_state_tensor(self.sim)
                rb = self.rb_states.view(self.num_envs, self.num_bodies, 13)
                idx = getattr(self, 'buoy_body_idx', getattr(self, 'base_body_idx', 0))
                base_idx = getattr(self, 'base_body_idx', 0)
                # 基座COM位置/姿态（使用 base_body_idx），以及速度
                self._base_com_pos = rb[:, base_idx, 0:3]
                self._base_com_quat = rb[:, base_idx, 3:7]
                self._base_com_lin_vel = rb[:, base_idx, 7:10]

            # compute external forces
            forces_total = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
            force_positions = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
            have_any = False

            # buoyancy
            if self.enable_buoyancy:
                f_buoy, p_buoy = self._compute_buoyancy_force()
                forces_total += f_buoy
                force_positions = torch.where(p_buoy != 0, p_buoy, force_positions)
                have_any = True
                if self.visualize_forces:
                    self._viz_buoy_forces = f_buoy.detach().clone()

            # drag（对指定两个刚体分别计算/施加）
            if self.enable_drag:
                f_drag_total = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
                p_drag_total = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
                # 身体阻力（髋部两个刚体）
                f_body = torch.zeros_like(f_drag_total)
                p_body = torch.zeros_like(p_drag_total)
                for b_idx in [getattr(self, 'fl_hip_idx', getattr(self, 'base_body_idx', 0)),
                              getattr(self, 'rr_hip_idx', getattr(self, 'base_body_idx', 0))]:
                    f_drag_b, p_drag_b = self._compute_drag_force(b_idx, self.drag_quadratic)
                    f_body += f_drag_b
                    # 合并位置：以非零处覆盖
                    p_body = torch.where(p_drag_b != 0, p_drag_b, p_body)

                # 额外：腿部8个刚体的独立阻力
                if getattr(self, 'enable_leg_drag', False) and len(getattr(self, 'leg_drag_body_indices', [])) > 0:
                    f_leg = torch.zeros_like(f_drag_total)
                    p_leg = torch.zeros_like(p_drag_total)
                    for b_idx in self.leg_drag_body_indices:
                        f_leg_b, p_leg_b = self._compute_drag_force(b_idx, self.leg_drag_quadratic)
                     
                        f_leg += f_leg_b
                        p_leg = torch.where(p_leg_b != 0, p_leg_b, p_leg)
                else:
                    f_leg = torch.zeros_like(f_drag_total)
                    p_leg = torch.zeros_like(p_drag_total)

                # 合并总和
                f_drag_total = f_body + f_leg
                p_drag_total = torch.where(p_body != 0, p_body, p_drag_total)
                p_drag_total = torch.where(p_leg != 0, p_leg, p_drag_total)
                forces_total += f_drag_total
                force_positions = torch.where(p_drag_total != 0, p_drag_total, force_positions)
                have_any = True
                if self.visualize_forces:
                    self._viz_drag_forces = f_drag_total.detach().clone()
                    self._viz_drag_pos = p_drag_total.detach().clone()
                    self._viz_drag_forces_body = f_body.detach().clone()
                    self._viz_drag_pos_body = p_body.detach().clone()
                    self._viz_drag_forces_leg = f_leg.detach().clone()
                    self._viz_drag_pos_leg = p_leg.detach().clone()
            else:
                if self.visualize_forces:
                    self._viz_drag_forces = None
                    self._viz_drag_pos = None
                    self._viz_drag_forces_body = None
                    self._viz_drag_pos_body = None
                    self._viz_drag_forces_leg = None
                    self._viz_drag_pos_leg = None

            # 角阻已移除

            # apply forces before simulate
            if have_any:
                self.gym.apply_rigid_body_force_at_pos_tensors(
                    self.sim,
                    gymtorch.unwrap_tensor(forces_total),
                    gymtorch.unwrap_tensor(force_positions),
                    gymapi.ENV_SPACE
                )

            # debug print: buoyancy vs gravity per interval（附带阻力大小与向量）
            if self.debug_logging:
                try:
                    self._buoy_debug_step += 1
                    if self.buoyancy_debug_interval > 0 and (self._buoy_debug_step % self.buoyancy_debug_interval == 0):
                        idx = getattr(self, 'base_body_idx', 0)
                    if self.enable_buoyancy:
                        Fb = f_buoy[:, idx, :]  # from current substep
                    else:
                        Fb = torch.zeros((self.num_envs, 3), device=self.device)
                    g = self.sim_params.gravity
                    g_vec = torch.tensor([g.x, g.y, g.z], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
                    mass_for_viz = self._total_mass if hasattr(self, '_total_mass') else self._base_mass
                    Fg = mass_for_viz * g_vec
                    Fb_norm = torch.norm(Fb, dim=-1)
                    Fg_norm = torch.norm(Fg, dim=-1)
                    fb_mean = float(Fb_norm.mean().item()) if Fb_norm.numel() > 0 else 0.0
                    fg_mean = float(Fg_norm.mean().item()) if Fg_norm.numel() > 0 else 0.0
                    eps = 1e-3
                    if abs(fb_mean - fg_mean) <= eps * max(1.0, fg_mean):
                        rel = "≈"
                    elif fb_mean > fg_mean:
                        rel = ">"
                    else:
                        rel = "<"
                    line1 = f"[Buoy vs Grav] |Fb|_mean={fb_mean:.3f} N, |Fg|_mean={fg_mean:.3f} N, relation: Fb {rel} Fg"
                    print(line1)
                    # 阻力大小与向量（当前子步）
                    if self.enable_drag:
                        try:
                            Fd = f_drag[:, idx, :]
                            Fd_norm = torch.norm(Fd, dim=-1)
                            fd_mean = float(Fd_norm.mean().item()) if Fd_norm.numel() > 0 else 0.0
                            fd_vec0 = Fd[0].detach().tolist() if Fd.shape[0] > 0 else [0.0, 0.0, 0.0]
                            line2 = f"[Drag] |Fd|_mean={fd_mean:.3f} N, Fd_env0=({fd_vec0[0]:.3f},{fd_vec0[1]:.3f},{fd_vec0[2]:.3f})"
                            print(line2)
                        except Exception:
                            line2 = None
                    else:
                        line2 = None
                    with open(self.buoyancy_debug_path, 'a') as f:
                        f.write(line1 + "\n")
                        if line2 is not None:
                            f.write(line2 + "\n")
                except Exception:
                    pass

            # simulate substep
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)

            # cache gravity for viz
            if self.visualize_forces:
                try:
                    g = self.sim_params.gravity
                    g_vec = torch.tensor([g.x, g.y, g.z], device=self.device, dtype=torch.float32).unsqueeze(0).repeat(self.num_envs, 1)
                    mass_for_viz = self._total_mass if hasattr(self, '_total_mass') else self._base_mass
                    F_g = mass_for_viz * g_vec
                    # 使用 actor root 位置作为重力可视化施力点
                    base_pos = self.root_states[:, :3]
                    idx = getattr(self, 'base_body_idx', 0)
                    grav_forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
                    grav_pos = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
                    grav_forces[:, idx, :] = F_g
                    grav_pos[:, idx, :] = base_pos
                    self._viz_gravity_force = grav_forces.detach().clone()
                    self._viz_gravity_pos = grav_pos.detach().clone()
                except Exception:
                    self._viz_gravity_force = None
                    self._viz_gravity_pos = None

        # after physics
        reset_env_ids = self.post_physics_step()

        # observations and returns are prepared in BaseTask.post_physics_step
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.cfg.env.include_history_steps is not None:
            self.obs_buf_history.reset(reset_env_ids, self.obs_buf[reset_env_ids])
            self.obs_buf_history.insert(self.obs_buf)
            policy_obs = self.obs_buf_history.get_obs_vec(np.arange(self.include_history_steps))
        else:
            policy_obs = self.obs_buf
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        return policy_obs, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras, reset_env_ids
    
    def _compute_buoyancy_force(self):
        """Compute buoyancy; return (forces, force_positions) tensors."""
        if not self.enable_buoyancy or self.buoyancy_force <= 0 or self.base_half_height <= 0:
            return (
                torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device),
                torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device),
            )

        # 使用 actor root 位置/姿态 作为浮力施力点与方向参考
        base_pos = self.root_states[:, :3]
        base_quat = self.root_states[:, 3:7]
        base_z = base_pos[:, 2]
        half_h = torch.as_tensor(self.base_half_height, device=self.device)

        # 本体轴到世界轴
        ex = torch.tensor([1.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        ey = torch.tensor([0.0, 1.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        ez = torch.tensor([0.0, 0.0, 1.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
        x_axis = quat_rotate(base_quat, ex)
        y_axis = quat_rotate(base_quat, ey)
        z_axis = quat_rotate(base_quat, ez)

        # 将柱体的几何中点沿本体Z轴偏移（本体系绑定），得到三维中心点
        off = self.buoyancy_pos_offset
        if isinstance(off, (list, tuple)):
            off = torch.tensor(off, dtype=torch.float32, device=self.device)
        # 支持 shape 为 (3,) 或 (num_envs,3)
        if off.dim() == 1:
            ox, oy, oz = off[0], off[1], off[2]
            center_pos = base_pos + ox * x_axis + oy * y_axis + oz * z_axis
        else:
            # (num_envs,3)
            center_pos = base_pos + off[:, 0:1] * x_axis + off[:, 1:2] * y_axis + off[:, 2:3] * z_axis
        center_z = center_pos[:, 2]

        # 顶/底基于偏移后的中心点在世界系z的坐标
        top = center_z + half_h
        bottom = center_z - half_h

        # 浸没比例：水面相对底部的上升高度 / 全高
        denom = (2.0 * half_h)
        submerged = (self.water_level - bottom) / denom
        submerged = torch.clamp(submerged, 0.0, 1.0)

        # 浮力大小
        Fz = self.buoyancy_force * submerged

        # 浮心高度（矩形柱近似）：bottom + submerged * half_h（均在世界系z）
        z_force = bottom + submerged * half_h

        # 组装力与作用点张量，仅作用于基座刚体
        idx = getattr(self, 'buoy_body_idx', getattr(self, 'base_body_idx', 0))
        forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        forces[:, idx, 2] = Fz

        # 施力点：从偏移后的中心点沿本体Z轴到浮心
        dz_world = (z_force - center_z).unsqueeze(-1) * z_axis
        buoy_center = center_pos + dz_world
        buoy_pos = buoy_center
        force_positions = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        force_positions[:, idx, :] = buoy_pos

        # 可视化缓存：浮力矢量与作用点、浮心中心（使用作用点），以及柱体
        if self.visualize_forces:
            self._viz_buoy_forces = forces.detach().clone()
            self._viz_buoy_force_pos = force_positions.detach().clone()
        if self.visualize_forces or self.visualize_buoyancy:
            self._viz_buoy_center = buoy_pos.detach().clone()
            self._viz_buoy_column_center = buoy_center.detach().clone()
            self._viz_buoy_z_axis = z_axis.detach().clone()
        return forces, force_positions

    def _compute_drag_force(self, body_idx, k2):
        """Compute hydrodynamic quadratic drag for a specific rigid body with per-axis coefficients; return (forces, force_positions)."""
        # k2: scalar or [kx, ky, kz]
        def _nonzero_any(arr):
            try:
                return any(abs(float(x)) > 0 for x in (arr if isinstance(arr, (list, tuple)) else [arr]))
            except Exception:
                return True
        if not self.enable_drag or not _nonzero_any(k2):
            return (
                torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device),
                torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device),
            )

        # 目标刚体世界系线速度（优先用刚体COM速度）
        if self.rb_states is not None:
            rb = self.rb_states.view(self.num_envs, self.num_bodies, 13)
            lin_vel = rb[:, body_idx, 7:10]
            body_pos = rb[:, body_idx, 0:3]
        else:
            lin_vel = self.root_states[:, 7:10]
            body_pos = self.root_states[:, 0:3]

        # 计算浸没比例（使用该刚体的z与同样的几何半高近似）
        base_z = body_pos[:, 2]
        half_h = torch.as_tensor(self.base_half_height, device=self.device)
        top = base_z + half_h
        bottom = base_z - half_h
        # 二值浸没：完全出水（水面<=底面）为0，其余（部分或完全入水）为1
        wl = torch.as_tensor(self.water_level, device=self.device)
        submerged = torch.where(wl <= bottom, torch.zeros_like(base_z), torch.ones_like(base_z))

        # 阻力模型：F = -1/2 * (k2_xyz ⊙ v ⊙ |v|)（逐分量）
        v = lin_vel.clone()
        if isinstance(k2, (list, tuple)):
            k2_vec = torch.tensor(k2, dtype=torch.float32, device=self.device).view(1, 3)
        else:
            k2_vec = torch.tensor([float(k2)]*3, dtype=torch.float32, device=self.device).view(1, 3)
        F_drag = -0.5 * (k2_vec * v * torch.abs(v))
        F_drag = F_drag * submerged.unsqueeze(-1)

        # 仅在该刚体上施力
        forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        pos = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        forces[:, body_idx, :] = F_drag
        pos[:, body_idx, :] = body_pos

        # 周期性打印/写入阻力调试信息（通用）
        if self.drag_debug_interval > 0:
            self._drag_debug_step += 1
            if self._drag_debug_step % self.drag_debug_interval == 0:
                try:
                    v_norm_scalar = float(torch.norm(v, dim=-1, keepdim=True).mean()) if v.numel() > 0 else 0.0
                    line = (
                        f"[Drag Debug] wl={float(self.water_level):.3f}, half_h={float(self.base_half_height):.3f}, "
                        f"|v|_mean={v_norm_scalar:.3f}, "
                        f"submerged[min,mean,max]=({float(submerged.min()):.3f},{float(submerged.mean()):.3f},{float(submerged.max()):.3f}), "
                        f"Fdrag[min,mean,max]=({float(F_drag.min()):.3f},{float(F_drag.mean()):.3f},{float(F_drag.max()):.3f}), "
                        f"any_zero={(submerged<=0).any().item()}"
                    )
                    print(line)
                    with open(self.buoyancy_debug_path, 'a') as f:
                        f.write(line + "\n")
                except Exception:
                    pass
        # 若该刚体属于腿部集合，则额外记录腿部日志
        if self.debug_logging and self.drag_debug_interval > 0 and getattr(self, 'enable_leg_drag', False) and hasattr(self, 'leg_drag_body_indices') and (body_idx in self.leg_drag_body_indices):
            try:
                v0 = v[0].detach().tolist() if v.shape[0] > 0 else [0.0, 0.0, 0.0]
                f0 = F_drag[0].detach().tolist() if F_drag.shape[0] > 0 else [0.0, 0.0, 0.0]
                v_mean = float(torch.norm(v, dim=-1).mean().item()) if v.numel() > 0 else 0.0
                f_mean = float(torch.norm(F_drag, dim=-1).mean().item()) if F_drag.numel() > 0 else 0.0
                line = (
                    f"[LegDrag] body_idx={int(body_idx)} v_env0=({v0[0]:.3f},{v0[1]:.3f},{v0[2]:.3f}) "
                    f"F_env0=({f0[0]:.3f},{f0[1]:.3f},{f0[2]:.3f}) "
                    f"|v|_mean={v_mean:.3f} |F|_mean={f_mean:.3f}"
                )
                with open(self.leg_drag_debug_path, 'a') as f:
                    f.write(line + "\n")
            except Exception:
                pass
        return forces, pos
    
    def _reset_root_states(self, env_ids):
        """Override reset to handle buoyancy in water environment"""
        # 调用父类方法
        super()._reset_root_states(env_ids)
        
        # 不再强制覆盖z坐标，让init_state.pos生效
    

    def _draw_debug_vis(self):
        """Draw force vectors as lines in the viewer."""
        # 仅当 viewer 存在时绘制
        if self.viewer is None:
            return
        scale = float(self.visualize_force_scale)
        color_buoy = gymapi.Vec3(0.1, 0.8, 0.1)  # green for buoyancy only
        color_drag = gymapi.Vec3(0.1, 0.3, 0.9)  # blue for body drag
        color_leg_drag = gymapi.Vec3(0.9, 0.2, 0.6)  # magenta for leg drag
        color_gravity = gymapi.Vec3(0.95, 0.55, 0.1)  # orange for gravity
        color_column_full = gymapi.Vec3(0.7, 0.7, 0.7)  # gray for full column
        color_column_sub = gymapi.Vec3(0.1, 0.6, 0.9)   # blue-ish for submerged part
        max_envs_to_draw = min(self.num_envs, 32)
        # 清除上一帧的线段
        self.gym.clear_lines(self.viewer)
        for i in range(max_envs_to_draw):
            idx = getattr(self, 'base_body_idx', 0)

            # 画身体阻力（蓝色）
            if self.visualize_body_drag and self._viz_drag_forces_body is not None and self._viz_drag_pos_body is not None:
                for b_idx in [getattr(self, 'fl_hip_idx', idx), getattr(self, 'rr_hip_idx', idx)]:
                    try:
                        f_d = self._viz_drag_forces_body[i, b_idx, :].cpu().numpy()
                        p_d = self._viz_drag_pos_body[i, b_idx, :].cpu().numpy()
                        end_d = p_d + scale * f_d
                        self._draw_force_line(self.viewer, self.envs[i], p_d, end_d, color_drag, self.visualize_force_thickness)
                    except Exception:
                        pass
            # 画腿部阻力（洋红色）
            if self.visualize_leg_drag and self._viz_drag_forces_leg is not None and self._viz_drag_pos_leg is not None:
                if hasattr(self, 'leg_drag_body_indices'):
                    for b_idx in self.leg_drag_body_indices:
                        try:
                            f_d = self._viz_drag_forces_leg[i, b_idx, :].cpu().numpy()
                            p_d = self._viz_drag_pos_leg[i, b_idx, :].cpu().numpy()
                            end_d = p_d + scale * f_d
                            self._draw_force_line(self.viewer, self.envs[i], p_d, end_d, color_leg_drag, self.visualize_force_thickness)
                        except Exception:
                            pass

            # 画重力（橙色）——随浮力可视化总开关
            if self.visualize_buoyancy and self._viz_gravity_force is not None and self._viz_gravity_pos is not None:
                f_g = self._viz_gravity_force[i, idx, :].cpu().numpy()
                p_g = self._viz_gravity_pos[i, idx, :].cpu().numpy()
                end_g = p_g + scale * f_g
                self._draw_force_line(self.viewer, self.envs[i], p_g, end_g, color_gravity, self.visualize_force_thickness)

            # 画浮力（绿色），使用浮力施加的刚体索引（可能为 buoyancy_link）
            if self.visualize_buoyancy and self._viz_buoy_forces is not None and self._viz_buoy_force_pos is not None:
                b_idx = getattr(self, 'buoy_body_idx', idx)
                f_b = self._viz_buoy_forces[i, b_idx, :].cpu().numpy()
                p_b = self._viz_buoy_force_pos[i, b_idx, :].cpu().numpy()
                end_b = p_b + scale * f_b
                self._draw_force_line(self.viewer, self.envs[i], p_b, end_b, color_buoy, self.visualize_force_thickness)

            # 画浮心中心（红色），使用缓存的浮心中心
            if self.visualize_buoyancy and self._viz_buoy_center is not None:
                c = self._viz_buoy_center[i, :].cpu().numpy()
                s = float(self.visualize_buoyancy_size)
                buoy_verts = np.array([
                    [c[0]-s, c[1], c[2]], [c[0]+s, c[1], c[2]],
                    [c[0], c[1]-s, c[2]], [c[0], c[1]+s, c[2]],
                    [c[0], c[1], c[2]-s], [c[0], c[1], c[2]+s],
                ], dtype=np.float32)
                buoy_colors = np.array([[0.9,0.1,0.1]]*6, dtype=np.float32)
                self.gym.add_lines(self.viewer, self.envs[i], 3, buoy_verts, buoy_colors)

            # 角阻力可视化已禁用

            # 画浮力柱体外轮廓（矩形框）：顶/底矩形 + 4条竖直边（仅在可视化浮力时）
            if self.visualize_buoyancy and (self._viz_buoy_column_center is not None) and (self._viz_buoy_z_axis is not None):
                try:
                    center = self._viz_buoy_column_center[i, :].cpu().numpy()
                    z_axis = self._viz_buoy_z_axis[i, :].cpu().numpy()
                    z_axis_norm = np.linalg.norm(z_axis)
                    if z_axis_norm < 1e-6:
                        continue
                    z_axis = z_axis / z_axis_norm
                    # 构造与 z_axis 正交的两条轴，用于外轮廓矩形
                    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    if abs(np.dot(z_axis, up)) > 0.95:
                        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    x_dir = np.cross(z_axis, up); x_dir /= (np.linalg.norm(x_dir) + 1e-9)
                    y_dir = np.cross(z_axis, x_dir); y_dir /= (np.linalg.norm(y_dir) + 1e-9)
                    half_h = float(self.base_half_height)
                    r = float(self.visualize_buoyancy_size)  # 作为横向半宽
                    top_c = center + half_h * z_axis
                    bot_c = center - half_h * z_axis
                    # 顶/底四角
                    top_corners = [
                        top_c + r*x_dir + r*y_dir,
                        top_c - r*x_dir + r*y_dir,
                        top_c - r*x_dir - r*y_dir,
                        top_c + r*x_dir - r*y_dir,
                    ]
                    bot_corners = [
                        bot_c + r*x_dir + r*y_dir,
                        bot_c - r*x_dir + r*y_dir,
                        bot_c - r*x_dir - r*y_dir,
                        bot_c + r*x_dir - r*y_dir,
                    ]
                    # 组装线段：顶矩形4边、底矩形4边、竖直4边
                    segs = []
                    # 顶面
                    for j in range(4):
                        a = top_corners[j]; b = top_corners[(j+1)%4]
                        segs.extend([a, b])
                    # 底面
                    for j in range(4):
                        a = bot_corners[j]; b = bot_corners[(j+1)%4]
                        segs.extend([a, b])
                    # 竖边
                    for j in range(4):
                        a = bot_corners[j]; b = top_corners[j]
                        segs.extend([a, b])
                    verts_np = np.array(segs, dtype=np.float32)
                    colors_np = np.array([[color_column_full.x, color_column_full.y, color_column_full.z]]*(len(segs)), dtype=np.float32)
                    self.gym.add_lines(self.viewer, self.envs[i], len(segs)//2, verts_np, colors_np)
                except Exception:
                    pass

            # 画水面（十字线/小方框），固定在世界坐标系下的初始位置，z=water_level
            if getattr(self, 'visualize_water', False):
                try:
                    wl = float(self.water_level)
                    size = float(self.visualize_water_size)
                    # 中心使用环境初始位置（env_origins）的 x,y，固定在世界坐标系下
                    env_origin = self.env_origins[i].detach().cpu().numpy()
                    cx, cy = float(env_origin[0]), float(env_origin[1])
                    # 十字线：x向与y向
                    verts_list = [
                        [cx - size, cy, wl], [cx + size, cy, wl],
                        [cx, cy - size, wl], [cx, cy + size, wl]
                    ]
                    colors_list = [[0.2, 0.6, 1.0]] * 4
                    # 外框方形（可选，增强可见性）
                    verts_list.extend([
                        [cx - size, cy - size, wl], [cx + size, cy - size, wl],
                        [cx + size, cy - size, wl], [cx + size, cy + size, wl],
                        [cx + size, cy + size, wl], [cx - size, cy + size, wl],
                        [cx - size, cy + size, wl], [cx - size, cy - size, wl],
                    ])
                    colors_list.extend([[0.2, 0.6, 1.0]] * 8)

                    verts_np = np.array(verts_list, dtype=np.float32)
                    colors_np = np.array(colors_list, dtype=np.float32)
                    self.gym.add_lines(self.viewer, self.envs[i], len(verts_np)//2, verts_np, colors_np)
                except Exception:
                    pass
    
    def _draw_force_line(self, viewer, env, p, end, color, thickness):
        """Helper: draw a force vector line with thickness."""
        f = end - p
        f_norm = np.linalg.norm(f)
        if f_norm < 1e-6:
            # 力太小，画细线
            verts_np = np.array([
                [float(p[0]), float(p[1]), float(p[2])],
                [float(end[0]), float(end[1]), float(end[2])],
            ], dtype=np.float32)
            colors_np = np.array([[color.x, color.y, color.z]]*2, dtype=np.float32)
            self.gym.add_lines(viewer, env, 1, verts_np, colors_np)
        else:
            n = f / f_norm
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if abs(np.dot(n, up)) > 0.95:
                up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            perp1 = np.cross(n, up)
            perp1 /= (np.linalg.norm(perp1) + 1e-9)
            perp2 = np.cross(n, perp1)
            offsets = [np.zeros(3, dtype=np.float32),
                       thickness*perp1, -thickness*perp1,
                       thickness*perp2, -thickness*perp2]
            # 组装多条线
            verts_list = []
            colors_list = []
            for off in offsets:
                p0 = p + off
                p1 = end + off
                verts_list.extend([[float(p0[0]), float(p0[1]), float(p0[2])],
                                   [float(p1[0]), float(p1[1]), float(p1[2])]])
                colors_list.extend([[color.x, color.y, color.z], [color.x, color.y, color.z]])
            verts_np = np.array(verts_list, dtype=np.float32)
            colors_np = np.array(colors_list, dtype=np.float32)
            self.gym.add_lines(viewer, env, len(offsets), verts_np, colors_np)
    
    def compute_observations(self):
        """重写观察计算，添加相位信息（sin 和 cos）"""
        # 在调用父类前，若 noise_scale_vec 已被扩展（>48），先截断为基础48维，避免父类加噪声时报维度不匹配
        if self.add_noise and self.noise_scale_vec.shape[0] > 48:
            self.noise_scale_vec = self.noise_scale_vec[:48]
        # 先调用父类的观察计算（此时 privileged_obs_buf 是原始大小，noise_scale_vec 也是原始大小）
        super().compute_observations()
        
        # 将相位编码为 sin 和 cos（周期性编码）并添加到观察中
        if self.gait_debug and hasattr(self, '_gait_phase') and self._gait_phase is not None:
            current_phase = self._gait_phase
            
            # 将相位编码为 sin 和 cos（周期性编码）
            phase_sin = torch.sin(torch.tensor(current_phase, device=self.device)).unsqueeze(0).repeat(self.num_envs, 1)
            phase_cos = torch.cos(torch.tensor(current_phase, device=self.device)).unsqueeze(0).repeat(self.num_envs, 1)
            
            # 添加到观察中
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf, phase_sin, phase_cos), dim=-1)
            if self.num_obs == self.num_privileged_obs - 6:
                # 如果策略观察移除了速度，也需要添加相位
                self.obs_buf = torch.cat((self.obs_buf, phase_sin, phase_cos), dim=-1)
            else:
                self.obs_buf = torch.cat((self.obs_buf, phase_sin, phase_cos), dim=-1)
        else:
            # 如果步态未启用，添加零相位
            phase_sin = torch.zeros(self.num_envs, 1, device=self.device)
            phase_cos = torch.ones(self.num_envs, 1, device=self.device)  # cos(0) = 1
            self.privileged_obs_buf = torch.cat((self.privileged_obs_buf, phase_sin, phase_cos), dim=-1)
            if self.num_obs == self.num_privileged_obs - 6:
                self.obs_buf = torch.cat((self.obs_buf, phase_sin, phase_cos), dim=-1)
            else:
                self.obs_buf = torch.cat((self.obs_buf, phase_sin, phase_cos), dim=-1)
        
        # 在添加相位后，扩展 noise_scale_vec 以匹配新的观察空间大小（用于下次调用）
        if self.add_noise and self.privileged_obs_buf.shape[1] > self.noise_scale_vec.shape[0]:
            # 为相位维度添加噪声尺度（通常相位不需要噪声或使用很小的噪声）
            additional_dims = self.privileged_obs_buf.shape[1] - self.noise_scale_vec.shape[0]
            phase_noise_scale = torch.zeros(additional_dims, device=self.device)
            self.noise_scale_vec = torch.cat((self.noise_scale_vec, phase_noise_scale), dim=0)
    
    def _reward_gait_tracking(self):
        """奖励追踪 _generate_gait 生成的步态
        
        比较当前关节角度与期望步态角度的差异，使用指数衰减奖励追踪。
        """
        # 获取期望步态角度（使用存储的相位）
        phase = self._gait_phase if hasattr(self, '_gait_phase') and self._gait_phase is not None else None
        desired = self._generate_gait(phase=phase)
        if desired is None:
            # 如果步态生成器未启用，返回零奖励
            return torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        
        # 计算关节角度误差
        dof_pos_error = torch.square(self.dof_pos - desired)
        # 对所有关节求和
        total_error = torch.sum(dof_pos_error, dim=1)
        # 使用指数衰减奖励追踪（类似 tracking_lin_vel）
        # 使用 tracking_sigma 作为误差尺度
        return torch.exp(-total_error / self.cfg.rewards.tracking_sigma)
    
    def check_termination(self):
        """仅启用超时重置；其余终止条件保持关闭。"""
        # 仅根据超时标志重置
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        self.reset_buf[:] = self.time_out_buf 
