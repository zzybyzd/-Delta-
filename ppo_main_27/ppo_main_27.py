# 1-把静态障碍物DQN改成PPO，指定生成图片名字，加入最大步数限制
# 2-随时停止都可以生成图片文件
# 3-隐去最大步数设定；新增def make_transition_dict，收集一定波次再更新；调大熵系数
# 4-更改actor网络，让其更稳定，现在基本上完全随机了，走了很多步，熵总是最大
#   熵参数改回0.01，重新加入max_step = 250
#   累计轮次更新改为累计步数更新
#   无障碍物到达终点，不是很收敛
# 5-更改奖励函数，成功训练出效果还不错的无障碍物到达终点，收敛
#    # 1. 距离进展奖励：靠近目标为正，远离目标为负
#    progress = (self.prev_de - de) / de0_safe
#    reward_progress = self.reward_progress_coef * progress
#    # 2. 当前距离惩罚：越远越差
#    reward_distance = -self.reward_distance_coef * (de / de0_safe)
#    # 3. 每步小惩罚：鼓励更短路径
#    reward_step = -self.reward_step_penalty
#    reward = reward_progress + reward_distance + reward_step
#    done = False
#    # 4. 成功奖励：中等尺度，不要再用100000
#    success = de <= self.success_radius
#    if success:
#        reward += self.reward_success
#        done = True
#    # 5. 安全边界惩罚
#    out_of_workspace = (
#            z < -386 or
#            x < -180 or x > 180 or
#            y < -180 or y > 180
#    )
#    if out_of_workspace:
#        reward -= self.reward_fail
#        done = True
# 6-达到timeout终止项目，但不直接截断价值，同时确保advantage不继续连到新episode
#   即timeout结束，critic 仍然可以看 next_state 的价值，但advantage不继续连到新episode
#   作用不大
# 7-状态归一化，取得巨大成功！
#   网络需要知道的是智能体距离目标点有多远，偏差方向是什么
#   学得更快，成功率更高，训练更稳定
# 8-明确累计轮次和更新轮次
#   更改critic网络，加入规范层以及tanh层,统一两个网络初始化，有效降低critic_loss，其余效果小幅提升
# 9-entropy_coef 自适应调节
#   增加 approx_kl、clip_fraction、entropy_coef 日志
#   效果略有提升，非常小，同时可以看出ppo动作更新保守，很少截断
#   如果后续任务复杂可以调整：actor_lr = 2e-4,epochs = 4
# 10-一些测试，动态障碍物函数加入，一条直线上的sin，固定中心，有振幅在y轴上
#    碰撞检测雏形
#    状态输入从六维改到15维，加入智能体与障碍物相对三维位置、速度，中心距离，接近速度，ttc
#    完整接入项目，加入碰撞惩罚-40，碰撞时成功不计为成功
#    小成
# 11-加入网络参数保存
# 12-20% episode：固定 phase=0.0
#    30% episode：phase=0.0 附近扰动
#    50% episode：全局随机 phase
#    成功率0.9955
# 13-设置两个超参数来确定训练模型和加载模型，贯通文件
#    障碍物：随机相位，随机周期，随机中心位置，随机幅值
#    成功率0.9945
# 14-"easy": {
#                     "base_pos": [25.0, -60.0, -345.0],
#                     "amp": [0.0, 35.0, 0.0],
#                     "period": 80.0
#                 },
#
#                 "medium": {
#                     "base_x_range": [20.0, 30.0],
#                     "base_y_range": [-67.0, -53.0],
#                     "base_z_range": [-345.0, -345.0],
#                     "amp_y_range": [30.0, 40.0],
#                     "period_range": [70.0, 90.0]
#                 },
#
#                 "hard": {
#                     "base_x_range": [15.0, 35.0],
#                     "base_y_range": [-75.0, -45.0],
#                     "base_z_range": [-345.0, -345.0],
#                     "amp_y_range": [25.0, 45.0],
#                     "period_range": [60.0, 100.0]
#                 }
#    设计函数让障碍物在界内运动
# 15-使用障碍物靠近惩罚和ttc惩罚
#        # ===== near-clearance / TTC 连续安全惩罚：ppo_main_15 启用 =====
#     "use_obstacle_near_penalty": True,
#     "obstacle_near_clearance": 12.0,
#     "obstacle_near_penalty_coef": 0.8,
#
#     "use_ttc_penalty": True,
#     "ttc_threshold": 8.0,
#     "ttc_penalty_coef": 0.4,
#
#     near_ratio = (obstacle_near_clearance - clearance) / obstacle_near_clearance
#     reward_obstacle_near = -obstacle_near_penalty_coef * near_ratio ** 2
#
#     ttc_ratio = (self.ttc_threshold - ttc) / self.ttc_threshold
#     ttc_ratio = float(np.clip(ttc_ratio, 0.0, 1.0))
#     reward_ttc = -self.ttc_penalty_coef * (ttc_ratio ** 2)
# 16-只是加载15模型，重新训练
# 17-加载16模型，重新训练，没太多效果
# 18-near_risk = 0.7 * near_ratio + 0.3 * near_ratio ** 2
#    ttc_risk = 0.7 * ttc_ratio + 0.3 * ttc_ratio ** 2
#    joint_risk = near_ratio * ttc_ratio
#    safety_penalty = -(
#     near_coef * near_risk
#     + ttc_coef * ttc_risk
#     + joint_coef * joint_risk
#    )
#    safety_penalty = clip(safety_penalty, -safety_penalty_max, 0)
#
#    "use_obstacle_near_penalty": True,
#    "obstacle_near_clearance": 15.0,
#    "obstacle_near_penalty_coef": 1.0,
#    "use_ttc_penalty": True,
#    "ttc_threshold": 10.0,
#    "ttc_penalty_coef": 0.6,
#    "obstacle_joint_penalty_coef": 0.5,
#    "reward_obstacle_safety_penalty_max": 2.5
#    训练结果稍微好一点点
# 19-暂时屏蔽动态障碍物，状态输入仍为15维，但障碍物9维填为0
#    目标点随机设置在z = -345 平面上，x ， y范围在[-100 , 100]
# 20-随机目标加动态障碍物
#    加载19的actor，重置critic和optimizer
#    效果很不好
# 21-加载20网络重新训练，效果提升，但总体效果还是不好
# 22-近距离/TTC安全惩罚：小幅增强
#    碰撞终止惩罚：从 40 提到 60
#    风险门控 guidance reward
#     clearance < 40 或 TTC < 18 时，风险门控开始打开。
#     如果末端速度朝障碍物方向运动：惩罚。
#     如果末端速度远离障碍物：少量奖励。
#     如果 clearance 比上一步变大：奖励。
#     如果 clearance 比上一步变小：惩罚。
#     如果高风险时仍然获得正的 progress reward：削弱这部分正奖励。
#     成功率0.8855，有提升
# 23-补充日志
#    成功率92.45
# 24-加载23模型，训练10000轮次
#    成功率96.4
# 25-不加载模型，从零训练，训练10000轮次
#    设计目标：
#     1. 将目标/机器人状态与障碍物风险状态分开编码；
#     2. 使用风险门控增强高风险状态下的障碍物特征影响；
#     3. 显式建模 goal_feat 与 obs_feat 的交互；
#     4. 输出 26 个离散动作的 logits。
#    状态约定：
#     state[:6]  : 机器人/目标相关状态
#     state[6:]  : 障碍物相关状态，共 9 维
#
#     1. 目标/机器人分支
#      输入：state[:6]
#      作用：学习如何到达目标
#     2. 障碍物/风险分支
#      输入：state[6:]
#      作用：学习障碍物相对位置、相对速度、clearance、TTC 等风险信息
#     3. 风险门控分支
#      输出 risk_gate，范围 0~1
#      risk_gate 越大，说明障碍物风险特征越应该影响动作选择
#     4. 目标-障碍物交互映射
#      把 obs_feat 投影到 goal_feat 同维度，用于 element-wise interaction
#     5. 融合动作头
#    成功率91.27
# 26-加载25模型，训练2000轮次，成功率0.988，很棒
# 27-加载26模型
#
#
#

import random
from tqdm import tqdm
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import time
import numpy as np
import socket
import math
import pandas as pd
import json
import os



class DynamicSphereObstacle:
    def __init__(
        self,
        base_pos,
        amp,
        period,
        radius,
        phase=0.0,
        dt=1.0,
        mode="sin"
    ):
        """
        动态球形障碍物。

        参数说明：
        base_pos:
            障碍物运动中心位置 [x, y, z]。
            可以理解为障碍物围绕哪个中心点来回运动。

        amp:
            三个方向的运动幅值 [amp_x, amp_y, amp_z]。
            例如 [0, 35, 0] 表示只在 y 方向来回摆动，最大偏离中心 35。

        period:
            运动周期，单位先理解为环境 step 数。
            例如 period=80 表示 80 个 step 完成一次完整往复周期。

        radius:
            障碍物球半径。
            以后碰撞检测会用到。

        phase:
            初始相位。
            phase=0 表示每次从固定位置开始。
            后面可以随机 phase，让障碍物每轮从不同位置开始。

        dt:
            每个环境 step 对应的时间间隔。
            第一版用 1.0 即可。

        mode:
            运动模式。
            第一版只支持 "sin"，即正弦往复运动。
        """
        self.base_pos = np.array(base_pos, dtype=np.float32)
        self.amp = np.array(amp, dtype=np.float32)
        self.period = period
        self.radius = radius
        self.phase = phase
        self.dt = dt
        self.mode = mode

        # 角速度 omega = 2π / 周期
        self.omega = 2.0 * math.pi / max(period, 1e-6)

    def state(self, step_count):
        """
        输入：
            step_count: 当前环境步数

        输出：
            pos: 当前障碍物中心位置 [x, y, z]
            vel: 当前障碍物中心速度 [vx, vy, vz]
        """
        t = step_count * self.dt

        if self.mode == "sin":
            angle = self.omega * t + self.phase

            # 位置公式：base_pos + amp * sin(angle)
            pos = self.base_pos + self.amp * np.sin(angle)

            # 速度是位置对时间的导数：
            # d/dt [amp * sin(omega*t + phase)]
            # = amp * omega * cos(omega*t + phase)
            vel = self.amp * self.omega * np.cos(angle)

            return pos.astype(np.float32), vel.astype(np.float32)

        raise ValueError(f"未知障碍物运动模式: {self.mode}")


# def test_dynamic_obstacle():
#     """
#     单独测试动态障碍物运动是否正常。
#     暂时不接入 DeltaEnv，不影响 PPO 训练。
#     """
#     obstacle = DynamicSphereObstacle(
#         base_pos=[25.0, -60.0, -345.0],
#         amp=[0.0, 35.0, 0.0],
#         period=80,
#         radius=8.0,
#         phase=0.0,
#         dt=1.0,
#         mode="sin"
#     )
#
#     print("===== 动态障碍物测试 =====")
#     for step in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
#         pos, vel = obstacle.state(step)
#         print(
#             f"step={step:3d} | "
#             f"pos=({pos[0]:8.3f}, {pos[1]:8.3f}, {pos[2]:8.3f}) | "
#             f"vel=({vel[0]:8.3f}, {vel[1]:8.3f}, {vel[2]:8.3f})"
#         )


# def test_agent_start_position_with_obstacle():
#     """
#     同时测试智能体起点、目标点、动态障碍物初始位置。
#     """
#     n0 = 0
#     n1 = 0
#     n2 = 0
#
#     x, z, y = robot(n0, n1, n2)
#     ee_pos = np.array([x, y, z], dtype=np.float32)
#
#     xd = 49.37
#     yd = -81.39
#     zd = -345.0
#     goal_pos = np.array([xd, yd, zd], dtype=np.float32)
#
#     obstacle = DynamicSphereObstacle(
#         base_pos=[25.0, -60.0, -345.0],
#         amp=[0.0, 35.0, 0.0],
#         period=80,
#         radius=8.0,
#         phase=0.0,
#         dt=1.0,
#         mode="sin"
#     )
#
#     obs_pos, obs_vel = obstacle.state(step_count=0)
#
#     dist_to_goal = np.linalg.norm(goal_pos - ee_pos)
#     dist_to_obstacle = np.linalg.norm(obs_pos - ee_pos)
#     dist_obstacle_to_goal = np.linalg.norm(goal_pos - obs_pos)
#
#     print("===== 智能体起点 + 障碍物初始位置测试 =====")
#     print(f"初始角度: n0={n0}, n1={n1}, n2={n2}")
#     print(f"末端起点 ee_pos:      x={ee_pos[0]:8.3f}, y={ee_pos[1]:8.3f}, z={ee_pos[2]:8.3f}")
#     print(f"目标点 goal_pos:      x={goal_pos[0]:8.3f}, y={goal_pos[1]:8.3f}, z={goal_pos[2]:8.3f}")
#     print(f"障碍物 obs_pos:       x={obs_pos[0]:8.3f}, y={obs_pos[1]:8.3f}, z={obs_pos[2]:8.3f}")
#     print(f"障碍物 obs_vel:       x={obs_vel[0]:8.3f}, y={obs_vel[1]:8.3f}, z={obs_vel[2]:8.3f}")
#
#     print(f"起点到目标距离:       {dist_to_goal:8.3f}")
#     print(f"起点到障碍物距离:     {dist_to_obstacle:8.3f}")
#     print(f"障碍物到目标距离:     {dist_obstacle_to_goal:8.3f}")


# def test_env_obstacle():
#     """
#     测试 DeltaEnv 内部挂载的动态障碍物。
#     不执行 robot，不训练 PPO，只测试 env.step_count 和 obstacle 的关系。
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== DeltaEnv 内部动态障碍物测试 =====")
#
#     for step in [0, 10, 20, 30, 40, 50, 60, 70, 80]:
#         env.step_count = step
#         obs_pos, obs_vel = env._get_obstacle_state()
#
#         print(
#             f"env.step_count={step:3d} | "
#             f"obs_pos=({obs_pos[0]:8.3f}, {obs_pos[1]:8.3f}, {obs_pos[2]:8.3f}) | "
#             f"obs_vel=({obs_vel[0]:8.3f}, {obs_vel[1]:8.3f}, {obs_vel[2]:8.3f})"
#         )


# def test_env_obstacle_risk():
#     """
#     测试末端执行器与动态障碍物之间的几何风险。
#
#     当前测试不改变训练：
#         不改 reward
#         不改 done
#         不改 state
#         不训练 PPO
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== 末端-动态障碍物几何风险测试 =====")
#     print(
#         f"ee_radius={env.ee_radius}, "
#         f"obstacle_radius={env.obstacle.radius}, "
#         f"safety_margin={env.safety_margin}, "
#         f"collision_radius={env.ee_radius + env.obstacle.radius + env.safety_margin}"
#     )
#
#     state = env.reset()
#
#     # reset 后的障碍物状态
#     obs_pos, obs_vel = env._get_obstacle_state()
#
#     # reset 后的末端位置
#     x, z, y = robot(env.n0, env.n1, env.n2)
#
#     # 注意：这里必须是 [x, y, z]，不要写成 [x, z, y]
#     ee_pos = np.array([x, y, z], dtype=np.float32)
#
#     risk_info = env._compute_obstacle_risk(ee_pos, obs_pos)
#
#     print(
#         f"reset | step_count={env.step_count:3d} | "
#         f"ee=({ee_pos[0]:8.3f}, {ee_pos[1]:8.3f}, {ee_pos[2]:8.3f}) | "
#         f"obs=({obs_pos[0]:8.3f}, {obs_pos[1]:8.3f}, {obs_pos[2]:8.3f}) | "
#         f"center_dist={risk_info['center_dist']:8.3f} | "
#         f"collision_radius={risk_info['collision_radius']:8.3f} | "
#         f"clearance={risk_info['clearance']:8.3f} | "
#         f"danger={risk_info['in_danger_zone']}"
#     )
#
#     # 固定动作测试：action=0 对应 [1,1,1]
#     test_action = 0
#
#     for k in range(1, 31):
#         next_state, reward, done, info = env.step(test_action)
#
#         obs_pos, obs_vel = env._get_obstacle_state()
#
#         # 这里也必须保持 [x, y, z] 顺序
#         ee_pos = np.array([info["x"], info["y"], info["z"]], dtype=np.float32)
#
#         risk_info = env._compute_obstacle_risk(ee_pos, obs_pos)
#
#         print(
#             f"step={k:3d} | "
#             f"env.step_count={env.step_count:3d} | "
#             f"ee=({ee_pos[0]:8.3f}, {ee_pos[1]:8.3f}, {ee_pos[2]:8.3f}) | "
#             f"obs=({obs_pos[0]:8.3f}, {obs_pos[1]:8.3f}, {obs_pos[2]:8.3f}) | "
#             f"center_dist={risk_info['center_dist']:8.3f} | "
#             f"clearance={risk_info['clearance']:8.3f} | "
#             f"danger={risk_info['in_danger_zone']} | "
#             f"reward={reward:8.3f} | "
#             f"done={done}"
#         )
#
#         if done:
#             print("测试中途 done=True，说明固定动作触发了成功或越界。")
#             break


# def test_env_agent_obstacle_sync():
#     """
#     测试智能体 step 与动态障碍物 step_count 是否同步。
#
#     只测试：
#         1. env.reset() 后智能体起点
#         2. 连续执行固定动作后，末端位置如何变化
#         3. 动态障碍物是否随 env.step_count 同步变化
#         4. 末端和障碍物之间的距离
#     不改状态、不改奖励、不训练 PPO。
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== 智能体-动态障碍物同步测试 =====")
#
#     state = env.reset()
#
#     # reset 后，step_count = 0
#     obs_pos, obs_vel = env._get_obstacle_state()
#
#     # reset 里没有直接返回 x,y,z，所以这里再用 robot(0,0,0) 看起点
#     x, z, y = robot(env.n0, env.n1, env.n2)
#     ee_pos = np.array([x, y, z], dtype=np.float32)
#
#     dist_ee_obs = np.linalg.norm(obs_pos - ee_pos)
#
#     print(
#         f"reset | step_count={env.step_count:3d} | "
#         f"ee=({ee_pos[0]:8.3f}, {ee_pos[1]:8.3f}, {ee_pos[2]:8.3f}) | "
#         f"obs=({obs_pos[0]:8.3f}, {obs_pos[1]:8.3f}, {obs_pos[2]:8.3f}) | "
#         f"dist_ee_obs={dist_ee_obs:8.3f}"
#     )
#
#     # 固定动作测试
#     # action=0 对应 [1,1,1]
#     # 这里只是测试同步，不代表训练时应该一直用这个动作
#     test_action = 0
#
#     for k in range(1, 11):
#         next_state, reward, done, info = env.step(test_action)
#
#         obs_pos, obs_vel = env._get_obstacle_state()
#         ee_pos = np.array([info["x"], info["y"], info["z"]], dtype=np.float32)
#
#         dist_ee_obs = np.linalg.norm(obs_pos - ee_pos)
#
#         print(
#             f"step={k:3d} | "
#             f"env.step_count={env.step_count:3d} | "
#             f"ee=({ee_pos[0]:8.3f}, {ee_pos[1]:8.3f}, {ee_pos[2]:8.3f}) | "
#             f"obs=({obs_pos[0]:8.3f}, {obs_pos[1]:8.3f}, {obs_pos[2]:8.3f}) | "
#             f"obs_vel=({obs_vel[0]:7.3f}, {obs_vel[1]:7.3f}, {obs_vel[2]:7.3f}) | "
#             f"dist_ee_obs={dist_ee_obs:8.3f} | "
#             f"reward={reward:8.3f} | "
#             f"done={done}"
#         )
#
#         if done:
#             print("测试中途 done=True，说明固定动作触发了成功或越界。")
#             break
#
#
# def test_obstacle_risk_boundary_cases():
#     """
#     测试 _compute_obstacle_risk() 的边界情况。
#
#     目的：
#         验证 danger=False 和 danger=True 都能正常出现。
#
#     不训练 PPO。
#     不改变 reward。
#     不改变 done。
#     不改变 state。
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     env.reset()
#
#     obs_pos, obs_vel = env._get_obstacle_state()
#
#     collision_radius = (
#         env.ee_radius +
#         env.obstacle.radius +
#         env.safety_margin
#     )
#
#     print("===== 障碍物风险边界测试 =====")
#     print(f"obs_pos={obs_pos}")
#     print(f"ee_radius={env.ee_radius}")
#     print(f"obstacle_radius={env.obstacle.radius}")
#     print(f"safety_margin={env.safety_margin}")
#     print(f"collision_radius={collision_radius}")
#
#     test_cases = {
#         "完全重合，必然危险": obs_pos.copy(),
#
#         "刚好在安全边界上": obs_pos + np.array(
#             [collision_radius, 0.0, 0.0],
#             dtype=np.float32
#         ),
#
#         "边界外 5 个单位，应该安全": obs_pos + np.array(
#             [collision_radius + 5.0, 0.0, 0.0],
#             dtype=np.float32
#         ),
#
#         "边界内 5 个单位，应该危险": obs_pos + np.array(
#             [collision_radius - 5.0, 0.0, 0.0],
#             dtype=np.float32
#         )
#     }
#
#     for name, ee_pos in test_cases.items():
#         risk_info = env._compute_obstacle_risk(ee_pos, obs_pos)
#
#         print(
#             f"{name} | "
#             f"ee=({ee_pos[0]:8.3f}, {ee_pos[1]:8.3f}, {ee_pos[2]:8.3f}) | "
#             f"center_dist={risk_info['center_dist']:8.3f} | "
#             f"collision_radius={risk_info['collision_radius']:8.3f} | "
#             f"clearance={risk_info['clearance']:8.3f} | "
#             f"danger={risk_info['in_danger_zone']}"
#         )
#
#
# def test_step_info_with_obstacle_risk():
#     """
#     测试 env.step() 返回的 info 中是否已经包含动态障碍物风险信息。
#
#     当前测试：
#         不训练 PPO
#         不改变 reward
#         不改变 done
#         不改变 state
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== step() 返回 info 的动态障碍物风险测试 =====")
#
#     state = env.reset()
#
#     test_action = 0
#
#     for k in range(1, 11):
#         next_state, reward, done, info = env.step(test_action)
#
#         print(
#             f"step={k:3d} | "
#             f"env.step_count={env.step_count:3d} | "
#             f"ee=({info['x']:8.3f}, {info['y']:8.3f}, {info['z']:8.3f}) | "
#             f"obs=({info['obstacle_x']:8.3f}, {info['obstacle_y']:8.3f}, {info['obstacle_z']:8.3f}) | "
#             f"center_dist={info['obstacle_center_dist']:8.3f} | "
#             f"clearance={info['obstacle_clearance']:8.3f} | "
#             f"danger={info['obstacle_in_danger_zone']} | "
#             f"reward={reward:8.3f} | "
#             f"done={done}"
#         )
#
#         if done:
#             print("测试中途 done=True，说明固定动作触发了成功或越界。")
#             break
#
#
# def test_ee_velocity_tracking():
#     """
#     测试 prev_ee_pos 是否能正确记录上一时刻末端位置，
#     并估计末端速度 ee_vel。
#
#     当前测试：
#         不训练 PPO
#         不改变 reward
#         不改变 done
#         不改变 state
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== 末端速度跟踪测试 =====")
#
#     env.reset()
#
#     print(f"reset 后 prev_ee_pos = {env.prev_ee_pos}")
#
#     test_action = 0
#
#     for k in range(1, 11):
#         prev_ee_pos_before_step = env.prev_ee_pos.copy()
#
#         next_state, reward, done, info = env.step(test_action)
#
#         current_ee_pos = np.array(
#             [info["x"], info["y"], info["z"]],
#             dtype=np.float32
#         )
#
#         ee_vel = current_ee_pos - prev_ee_pos_before_step
#
#         print(
#             f"step={k:3d} | "
#             f"prev=({prev_ee_pos_before_step[0]:8.3f}, {prev_ee_pos_before_step[1]:8.3f}, {prev_ee_pos_before_step[2]:8.3f}) | "
#             f"curr=({current_ee_pos[0]:8.3f}, {current_ee_pos[1]:8.3f}, {current_ee_pos[2]:8.3f}) | "
#             f"ee_vel=({ee_vel[0]:8.3f}, {ee_vel[1]:8.3f}, {ee_vel[2]:8.3f}) | "
#             f"env.prev_ee_pos=({env.prev_ee_pos[0]:8.3f}, {env.prev_ee_pos[1]:8.3f}, {env.prev_ee_pos[2]:8.3f})"
#         )
#
#         if done:
#             print("测试中途 done=True。")
#             break
#
#
# def test_obstacle_features():
#     """
#     测试动态障碍物状态特征是否计算正常。
#
#     当前测试：
#         不训练 PPO
#         不改变 reward
#         不改变 done
#         不改变 state_dim
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== 动态障碍物状态特征测试 =====")
#
#     env.reset()
#
#     test_action = 0
#
#     for k in range(1, 11):
#         next_state, reward, done, info = env.step(test_action)
#
#         features = info["obstacle_features"]
#         features_str = ", ".join([f"{v: .3f}" for v in features])
#
#         print(
#             f"step={k:3d} | "
#             f"env.step_count={env.step_count:3d} | "
#             f"ee=({info['x']:8.3f}, {info['y']:8.3f}, {info['z']:8.3f}) | "
#             f"obs=({info['obstacle_x']:8.3f}, {info['obstacle_y']:8.3f}, {info['obstacle_z']:8.3f}) | "
#             f"ee_vel=({info['obstacle_ee_vel_x']:7.3f}, {info['obstacle_ee_vel_y']:7.3f}, {info['obstacle_ee_vel_z']:7.3f}) | "
#             f"rel_pos=({info['obstacle_rel_pos_x']:7.3f}, {info['obstacle_rel_pos_y']:7.3f}, {info['obstacle_rel_pos_z']:7.3f}) | "
#             f"rel_vel=({info['obstacle_rel_vel_x']:7.3f}, {info['obstacle_rel_vel_y']:7.3f}, {info['obstacle_rel_vel_z']:7.3f}) | "
#             f"clearance={info['obstacle_clearance']:7.3f} | "
#             f"closing_speed={info['obstacle_closing_speed']:7.3f} | "
#             f"ttc={info['obstacle_ttc']:7.3f} | "
#             f"feature_dim={info['obstacle_feature_dim']}"
#         )
#
#         print(f"    obstacle_features=[{features_str}]")
#
#         if done:
#             print("测试中途 done=True。")
#             break
#
#
# def test_state_with_obstacle_features():
#     """
#     测试 _get_state() 是否已经成功接入动态障碍物特征。
#
#     当前测试：
#         不训练 PPO
#         不改变 reward
#         不改变 done
#         只检查 state 维度和 state 内容
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     print("===== 动态障碍物状态维度测试 =====")
#
#     state = env.reset()
#
#     print(f"reset 后 state_dim = {len(state)}")
#     print(f"reset 后 base_state(前6维) = {[round(v, 4) for v in state[:6]]}")
#     print(f"reset 后 obstacle_state(后9维) = {[round(v, 4) for v in state[6:]]}")
#
#     test_action = 0
#
#     for k in range(1, 11):
#         next_state, reward, done, info = env.step(test_action)
#
#         base_state = next_state[:6]
#         obstacle_state = next_state[6:]
#
#         print(
#             f"step={k:3d} | "
#             f"env.step_count={env.step_count:3d} | "
#             f"state_dim={len(next_state):2d} | "
#             f"base_dim={len(base_state):1d} | "
#             f"obstacle_dim={len(obstacle_state):1d} | "
#             f"reward={reward:8.3f} | "
#             f"done={done}"
#         )
#
#         print(f"    base_state     = {[round(v, 4) for v in base_state]}")
#         print(f"    obstacle_state = {[round(v, 4) for v in obstacle_state]}")
#
#         if done:
#             print("测试中途 done=True。")
#             break
#
#
# def test_obstacle_param_curriculum():
#     """
#     测试 ppo_main_14 障碍物参数课程随机化是否正常。
#
#     只测试 env.reset() 后的参数变化。
#     不训练 PPO。
#     不执行 env.step()。
#     """
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0,
#
#         use_dynamic_obstacle=True,
#         obstacle_base_pos=[25.0, -60.0, -345.0],
#         obstacle_amp=[0.0, 35.0, 0.0],
#         obstacle_period=80,
#         obstacle_radius=8.0,
#         obstacle_phase=0.0,
#         obstacle_dt=1.0,
#         obstacle_mode="sin",
#
#         ee_radius=5.0,
#         safety_margin=3.0,
#         obstacle_pos_scale=100.0,
#         obstacle_vel_scale=10.0,
#         ttc_max=50.0,
#
#         obstacle_collision_done=True,
#         reward_obstacle_collision=40.0,
#
#         use_obstacle_near_penalty=False,
#         obstacle_near_clearance=10.0,
#         obstacle_near_penalty_coef=0.0,
#         use_ttc_penalty=False,
#         ttc_threshold=10.0,
#         ttc_penalty_coef=0.0,
#
#         randomize_obstacle_phase=True,
#         obstacle_phase_mode="mixture",
#         fixed_phase=0.0,
#         fixed_phase_prob=0.2,
#         hard_phase_prob=0.3,
#         hard_phase_std=0.25,
#
#         randomize_obstacle_params=True,
#         obstacle_param_curriculum_mode="three_level",
#         obstacle_param_curriculum_config={
#             "easy_prob": 0.2,
#             "medium_prob": 0.4,
#             "hard_prob": 0.4,
#
#             "easy": {
#                 "base_pos": [25.0, -60.0, -345.0],
#                 "amp": [0.0, 35.0, 0.0],
#                 "period": 80.0
#             },
#
#             "medium": {
#                 "base_x_range": [20.0, 30.0],
#                 "base_y_range": [-67.0, -53.0],
#                 "base_z_range": [-345.0, -345.0],
#                 "amp_y_range": [30.0, 40.0],
#                 "period_range": [70.0, 90.0]
#             },
#
#             "hard": {
#                 "base_x_range": [15.0, 35.0],
#                 "base_y_range": [-75.0, -45.0],
#                 "base_z_range": [-345.0, -345.0],
#                 "amp_y_range": [25.0, 45.0],
#                 "period_range": [60.0, 100.0]
#             }
#         }
#     )
#
#     print("===== ppo_main_14 障碍物参数课程随机化测试 =====")
#
#     for ep in range(1, 21):
#         env.reset()
#
#         print(
#             f"ep={ep:02d} | "
#             f"level={env.current_obstacle_curriculum_level:6s} | "
#             f"phase={env.current_obstacle_phase:7.3f} | "
#             f"base=({env.current_obstacle_base_pos[0]:7.2f}, "
#             f"{env.current_obstacle_base_pos[1]:7.2f}, "
#             f"{env.current_obstacle_base_pos[2]:7.2f}) | "
#             f"amp=({env.current_obstacle_amp[0]:6.2f}, "
#             f"{env.current_obstacle_amp[1]:6.2f}, "
#             f"{env.current_obstacle_amp[2]:6.2f}) | "
#             f"period={env.current_obstacle_period:6.1f} | "
#             f"omega={env.obstacle.omega:7.4f}"
#         )
#
#
# def test_obstacle_velocity_scale(env_factory, num_tests=200, steps_per_episode=None):
#     """
#     测试 obstacle_vel_scale 是否合适。
#
#     重点观察：
#         1. obs_vel 的真实范围；
#         2. obs_vel / obstacle_vel_scale 后是否大多落在合理范围；
#         3. 不依赖 PPO，不训练网络；
#         4. 不依赖全局变量 up/down/reward_config/obstacle_config 的定义顺序。
#
#     注意：
#         这个测试主要检查障碍物自身速度尺度。
#         它不会模拟智能体真实运动速度 ee_vel。
#     """
#     env = env_factory()
#
#     if steps_per_episode is None:
#         steps_per_episode = env.episode_max_steps
#
#     obs_vel_norms = []
#     obs_vel_components = []
#     normed_obs_vel_components = []
#
#     # 额外记录每个方向，方便看是不是 y 或 z 方向过大
#     obs_vx_values = []
#     obs_vy_values = []
#     obs_vz_values = []
#
#     for ep in range(num_tests):
#         env.reset()
#
#         for step in range(steps_per_episode):
#             # 关键：手动推进 step_count，测试完整障碍物运动周期
#             env.step_count = step
#
#             obs_pos, obs_vel = env._get_obstacle_state()
#
#             obs_vel = np.array(obs_vel, dtype=np.float32)
#
#             obs_vel_norms.append(float(np.linalg.norm(obs_vel)))
#             obs_vel_components.extend([
#                 float(obs_vel[0]),
#                 float(obs_vel[1]),
#                 float(obs_vel[2])
#             ])
#
#             normed_obs_vel = obs_vel / max(env.obstacle_vel_scale, 1e-6)
#             normed_obs_vel_components.extend([
#                 float(normed_obs_vel[0]),
#                 float(normed_obs_vel[1]),
#                 float(normed_obs_vel[2])
#             ])
#
#             obs_vx_values.append(float(obs_vel[0]))
#             obs_vy_values.append(float(obs_vel[1]))
#             obs_vz_values.append(float(obs_vel[2]))
#
#     obs_vel_norms = np.array(obs_vel_norms, dtype=np.float32)
#     obs_vel_components = np.array(obs_vel_components, dtype=np.float32)
#     normed_obs_vel_components = np.array(normed_obs_vel_components, dtype=np.float32)
#
#     print("===== obstacle_vel_scale 合理性测试：障碍物自身速度 =====")
#     print(f"测试 episode 数: {num_tests}")
#     print(f"每个 episode 测试步数: {steps_per_episode}")
#     print(f"obstacle_vel_scale = {env.obstacle_vel_scale}")
#
#     print("\n--- obs_vel norm ---")
#     print(f"mean = {np.mean(obs_vel_norms):.3f}")
#     print(f"max  = {np.max(obs_vel_norms):.3f}")
#     print(f"p95  = {np.percentile(obs_vel_norms, 95):.3f}")
#     print(f"p99  = {np.percentile(obs_vel_norms, 99):.3f}")
#
#     print("\n--- obs_vel component abs ---")
#     print(f"mean_abs = {np.mean(np.abs(obs_vel_components)):.3f}")
#     print(f"max_abs  = {np.max(np.abs(obs_vel_components)):.3f}")
#     print(f"p95_abs  = {np.percentile(np.abs(obs_vel_components), 95):.3f}")
#     print(f"p99_abs  = {np.percentile(np.abs(obs_vel_components), 99):.3f}")
#
#     print("\n--- normed obs_vel component abs ---")
#     print(f"mean_abs = {np.mean(np.abs(normed_obs_vel_components)):.3f}")
#     print(f"max_abs  = {np.max(np.abs(normed_obs_vel_components)):.3f}")
#     print(f"p95_abs  = {np.percentile(np.abs(normed_obs_vel_components), 95):.3f}")
#     print(f"p99_abs  = {np.percentile(np.abs(normed_obs_vel_components), 99):.3f}")
#
#     print("\n--- 每个方向速度范围 ---")
#     print(f"vx: min={np.min(obs_vx_values):.3f}, max={np.max(obs_vx_values):.3f}")
#     print(f"vy: min={np.min(obs_vy_values):.3f}, max={np.max(obs_vy_values):.3f}")
#     print(f"vz: min={np.min(obs_vz_values):.3f}, max={np.max(obs_vz_values):.3f}")
#
#     p95_normed = np.percentile(np.abs(normed_obs_vel_components), 95)
#
#     print("\n--- 判断建议 ---")
#     if p95_normed < 0.2:
#         print("速度特征偏小：obstacle_vel_scale 可能偏大，速度信息进入网络后比较弱。")
#     elif p95_normed <= 1.0:
#         print("很好：绝大多数归一化速度分量落在 1 以内，obstacle_vel_scale 当前比较合适。")
#     elif p95_normed <= 1.5:
#         print("可以接受：速度分量略大，但一般不需要立刻调整。")
#     else:
#         print("偏大：归一化速度分量较大，后续可以考虑适当增大 obstacle_vel_scale。")
#
#
# def test_obstacle_workspace_safety(env_factory, num_tests=500, steps_per_episode=None):
#     """
#     测试障碍物完整球体是否始终处于三维安全盒子内。
#
#     改进点：
#         1. 不再无限刷屏；
#         2. 统计每个 curriculum level 的出界次数；
#         3. 只打印前若干个出界样例；
#         4. 使用容差避免浮点数边界误差。
#     """
#     env = env_factory()
#
#     if steps_per_episode is None:
#         steps_per_episode = env.episode_max_steps
#
#     workspace_bounds = env._get_default_obstacle_workspace_bounds()
#     boundary_margin = 2.0
#     tol = 1e-5
#
#     violation_count = 0
#     max_print_examples = 20
#     violation_examples = []
#
#     episode_count_by_level = {}
#     violation_count_by_level = {}
#
#     min_records = {"x": [], "y": [], "z": []}
#     max_records = {"x": [], "y": [], "z": []}
#
#     for ep in range(num_tests):
#         env.reset()
#
#         level = (
#             env.current_obstacle_curriculum_level
#             if env.current_obstacle_curriculum_level is not None
#             else "unknown"
#         )
#
#         episode_count_by_level[level] = episode_count_by_level.get(level, 0) + 1
#
#         for step in range(steps_per_episode):
#             env.step_count = step
#
#             obs_pos, obs_vel = env._get_obstacle_state()
#             radius = float(env.obstacle.radius)
#
#             values = {
#                 "x": float(obs_pos[0]),
#                 "y": float(obs_pos[1]),
#                 "z": float(obs_pos[2])
#             }
#
#             for axis in ["x", "y", "z"]:
#                 low, high = workspace_bounds[axis]
#
#                 sphere_min = values[axis] - radius - boundary_margin
#                 sphere_max = values[axis] + radius + boundary_margin
#
#                 min_records[axis].append(sphere_min)
#                 max_records[axis].append(sphere_max)
#
#                 violated = (
#                     sphere_min < low - tol or
#                     sphere_max > high + tol
#                 )
#
#                 if violated:
#                     violation_count += 1
#                     violation_count_by_level[level] = (
#                         violation_count_by_level.get(level, 0) + 1
#                     )
#
#                     if len(violation_examples) < max_print_examples:
#                         violation_examples.append(
#                             {
#                                 "ep": ep,
#                                 "step": step,
#                                 "level": level,
#                                 "axis": axis,
#                                 "center": values[axis],
#                                 "radius": radius,
#                                 "sphere_min": sphere_min,
#                                 "sphere_max": sphere_max,
#                                 "bound": (low, high)
#                             }
#                         )
#
#     print("===== 障碍物完整球体边界安全测试 =====")
#     print(f"测试 episode 数: {num_tests}")
#     print(f"每个 episode 测试步数: {steps_per_episode}")
#     print(f"出界次数: {violation_count}")
#
#     print("\n--- 各课程 level 的 episode 数 ---")
#     for level, count in episode_count_by_level.items():
#         print(f"{level}: {count}")
#
#     print("\n--- 各课程 level 的出界次数 ---")
#     if len(violation_count_by_level) == 0:
#         print("无出界。")
#     else:
#         for level, count in violation_count_by_level.items():
#             print(f"{level}: {count}")
#
#     print("\n--- 前若干个出界样例 ---")
#     if len(violation_examples) == 0:
#         print("无出界样例。")
#     else:
#         for item in violation_examples:
#             print(
#                 f"ep={item['ep']}, step={item['step']}, "
#                 f"level={item['level']}, axis={item['axis']}, "
#                 f"center={item['center']:.3f}, "
#                 f"radius={item['radius']:.3f}, "
#                 f"sphere_min={item['sphere_min']:.3f}, "
#                 f"sphere_max={item['sphere_max']:.3f}, "
#                 f"bound={item['bound']}"
#             )
#
#     print("\n--- 三轴球体边界统计 ---")
#     for axis in ["x", "y", "z"]:
#         print(
#             f"{axis}: "
#             f"球体最小边界={min(min_records[axis]):.3f}, "
#             f"球体最大边界={max(max_records[axis]):.3f}, "
#             f"安全范围={workspace_bounds[axis]}"
#         )
#
#     if violation_count == 0:
#         print("\n通过：障碍物完整球体在所有测试 episode 中均未出界。")
#     else:
#         print("\n未通过：请优先查看各 level 出界次数。")
#
#
# def test_random_target_dynamic_obstacle_state():
#     """
#     ppo_main_20 测试：
#         随机目标 + 动态障碍物重新接入
#         检查状态维度、障碍物特征、目标点、障碍物参数是否正常。
#     """
#     env = DeltaEnv(
#         up=up,
#         down=down,
#         episode_max_steps=episode_max_steps,
#         use_state_norm=use_state_norm,
#         **reward_config,
#         **target_config,
#         **obstacle_config
#     )
#
#     print("===== ppo_main_20：随机目标 + 动态障碍物状态测试 =====")
#
#     for ep in range(1, 6):
#         state = env.reset()
#
#         print(
#             f"ep={ep:02d} | "
#             f"target=({env.xd:8.3f}, {env.yd:8.3f}, {env.zd:8.3f}) | "
#             f"obs_level={env.current_obstacle_curriculum_level} | "
#             f"phase={env.current_obstacle_phase} | "
#             f"state_dim={len(state)} | "
#             f"base_dim={len(state[:6])} | "
#             f"obs_dim={len(state[6:])}"
#         )
#
#         print(f"    base_state     = {[round(v, 4) for v in state[:6]]}")
#         print(f"    obstacle_state = {[round(v, 4) for v in state[6:]]}")
#
#         if len(state) != 15:
#             raise ValueError(f"状态维度错误：当前为 {len(state)}，期望为 15")
#
#         if all(abs(v) < 1e-8 for v in state[6:]):
#             raise ValueError("后9维障碍物状态全为0，说明 mask_obstacle_features 可能没有关闭。")
#
#         next_state, reward, done, info = env.step(0)
#
#         print(
#             f"    after step | "
#             f"clearance={info.get('obstacle_clearance')} | "
#             f"center_dist={info.get('obstacle_center_dist')} | "
#             f"ttc={info.get('obstacle_ttc')} | "
#             f"collision={info.get('obstacle_collision')} | "
#             f"reward={reward:.3f} | "
#             f"done={done}"
#         )
#
#         if info.get("obstacle_clearance") is None:
#             raise ValueError("obstacle_clearance 为 None，说明障碍物信息没有正常写入 info。")
#
#         if not np.isfinite(info.get("obstacle_clearance")):
#             raise ValueError("obstacle_clearance 不是有限数，说明动态障碍物可能没有真正启用。")
#
#     print("测试通过：随机目标正常，动态障碍物正常，状态为15维，后9维为真实特征。")


class DeltaEnv:
    def __init__(
            self,
            up,
            down,
            episode_max_steps,

            # ===== 奖励函数超参数 =====
            reward_progress_coef=20.0,
            reward_distance_coef=1.0,
            reward_step_penalty=0.02,
            reward_success=50.0,
            reward_fail=30.0,
            success_radius=5.0,

            # ===== 随机目标点参数：ppo_main_19 新增 =====
            randomize_target=False,
            target_base_pos=None,
            target_x_range=None,
            target_y_range=None,
            target_z_fixed=-345.0,
            target_keep_default_prob=0.2,

            use_state_norm=True,

            # ===== 动态障碍物参数 =====
            use_dynamic_obstacle=True,

            # ===== 障碍物状态占位参数：随机目标无障碍阶段使用 =====
            keep_obstacle_state_dim=False,
            mask_obstacle_features=False,

            obstacle_base_pos=None,
            obstacle_amp=None,
            obstacle_period=80,
            obstacle_radius=8.0,
            obstacle_phase=0.0,
            obstacle_dt=1.0,
            obstacle_mode="sin",

            # ===== 几何风险检测参数 =====
            ee_radius=5.0,
            safety_margin=3.0,

            # ===== 动态障碍物状态特征归一化参数 =====
            obstacle_pos_scale=100.0,
            obstacle_vel_scale=10.0,
            ttc_max=50.0,

            # ===== collision v1：碰撞终止与安全奖励参数 =====
            obstacle_collision_done=True,
            reward_obstacle_collision=40.0,

            # ===== 预留：近距离/TTC惩罚参数，v1先不启用，只记录到config =====
            use_obstacle_near_penalty=False,
            obstacle_near_clearance=10.0,
            obstacle_near_penalty_coef=0.0,
            use_ttc_penalty=False,
            ttc_threshold=10.0,
            ttc_penalty_coef=0.0,

            # ppo_main_18：near + TTC 联合风险项与单步安全惩罚上限
            obstacle_joint_penalty_coef=0.0,
            reward_obstacle_safety_penalty_max=2.5,

            # ===== ppo_main_22：风险门控势场塑形奖励 =====
            use_risk_guidance_reward=False,

            risk_guidance_clearance=40.0,
            risk_guidance_ttc=18.0,
            risk_guidance_ee_vel_scale=10.0,

            reward_obstacle_approach_coef=1.2,
            reward_obstacle_escape_coef=0.15,
            reward_clearance_recovery_coef=2.5,
            reward_risk_progress_relax_coef=0.7,

            reward_obstacle_guidance_clip_neg=2.5,
            reward_obstacle_guidance_clip_pos=0.8,

            # ===== obstacle phase curriculum =====
            randomize_obstacle_phase=False,
            obstacle_phase_mode="fixed",  # "fixed" / "uniform" / "mixture"
            fixed_phase=0.0,
            hard_phase_prob=0.3,
            fixed_phase_prob=0.2,
            hard_phase_std=0.25,

            # ===== obstacle parameter curriculum：ppo_main_14 新增 =====
            randomize_obstacle_params=False,
            obstacle_param_curriculum_mode="fixed",  # "fixed" / "three_level"
            obstacle_param_curriculum_config=None
    ):
        self.n0 = 0
        self.n1 = 0
        self.n2 = 0
        self.up = up
        self.down = down
        self.episode_max_steps = episode_max_steps
        self.step_count = 0

        # 目标点
        # self.xd = 49.37
        # self.yd = -81.39
        # self.zd = -345

        # 起点 ee_pos:      x=   0.023, y=   0.000, z=-271.465

        # ===== 目标点：默认目标 + 每个 episode 当前目标 =====
        if target_base_pos is None:
            target_base_pos = [49.37, -81.39, -345.0]

        self.default_target_pos = np.array(target_base_pos, dtype=np.float32)

        self.xd = float(self.default_target_pos[0])
        self.yd = float(self.default_target_pos[1])
        self.zd = float(self.default_target_pos[2])

        # ===== 随机目标点参数 =====
        self.randomize_target = randomize_target

        if target_x_range is None:
            target_x_range = [-100.0, 100.0]

        if target_y_range is None:
            target_y_range = [-100.0, 100.0]

        self.target_x_range = target_x_range
        self.target_y_range = target_y_range
        self.target_z_fixed = float(target_z_fixed)
        self.target_keep_default_prob = float(target_keep_default_prob)

        # 当前 episode 实际使用的目标点，后面写入日志
        self.current_target_pos = np.array(
            [self.xd, self.yd, self.zd],
            dtype=np.float32
        )

        # ===== 保存奖励函数超参数 =====
        self.reward_progress_coef = reward_progress_coef
        self.reward_distance_coef = reward_distance_coef
        self.reward_step_penalty = reward_step_penalty
        self.reward_success = reward_success
        self.reward_fail = reward_fail
        self.success_radius = success_radius

        self.use_state_norm = use_state_norm

        self.de0 = None
        self.prev_de = None

        # 上一时刻末端位置，用于后续估计末端速度
        self.prev_ee_pos = None

        # ===== 动态障碍物：当前阶段已接入状态，但暂时不影响 reward 和 done =====
        self.use_dynamic_obstacle = use_dynamic_obstacle

        # ===== 障碍物状态占位参数 =====
        self.keep_obstacle_state_dim = keep_obstacle_state_dim
        self.mask_obstacle_features = mask_obstacle_features

        if obstacle_base_pos is None:
            obstacle_base_pos = [25.0, -60.0, -345.0]

        if obstacle_amp is None:
            obstacle_amp = [0.0, 35.0, 0.0]

        # ===== ppo_main_13：保存默认障碍物参数，easy 课程会使用这组参数 =====
        self.default_obstacle_base_pos = np.array(obstacle_base_pos, dtype=np.float32)
        self.default_obstacle_amp = np.array(obstacle_amp, dtype=np.float32)
        self.default_obstacle_period = float(obstacle_period)
        self.default_obstacle_radius = float(obstacle_radius)

        self.obstacle = DynamicSphereObstacle(
            base_pos=obstacle_base_pos,
            amp=obstacle_amp,
            period=obstacle_period,
            radius=obstacle_radius,
            phase=obstacle_phase,
            dt=obstacle_dt,
            mode=obstacle_mode
        )

        # ===== 几何风险检测参数 =====
        self.ee_radius = ee_radius
        self.safety_margin = safety_margin

        # ===== 动态障碍物状态特征归一化参数 =====
        self.obstacle_pos_scale = obstacle_pos_scale
        self.obstacle_vel_scale = obstacle_vel_scale
        self.ttc_max = ttc_max

        # ===== collision v1：碰撞终止与安全奖励参数 =====
        self.obstacle_collision_done = obstacle_collision_done
        self.reward_obstacle_collision = reward_obstacle_collision

        # ===== 近距离/TTC惩罚参数 =====
        self.use_obstacle_near_penalty = use_obstacle_near_penalty
        self.obstacle_near_clearance = obstacle_near_clearance
        self.obstacle_near_penalty_coef = obstacle_near_penalty_coef
        self.use_ttc_penalty = use_ttc_penalty
        self.ttc_threshold = ttc_threshold
        self.ttc_penalty_coef = ttc_penalty_coef
        self.obstacle_joint_penalty_coef = obstacle_joint_penalty_coef
        self.reward_obstacle_safety_penalty_max = reward_obstacle_safety_penalty_max

        # ===== ppo_main_22：风险门控势场塑形奖励参数 =====
        self.use_risk_guidance_reward = use_risk_guidance_reward

        self.risk_guidance_clearance = float(risk_guidance_clearance)
        self.risk_guidance_ttc = float(risk_guidance_ttc)
        self.risk_guidance_ee_vel_scale = float(risk_guidance_ee_vel_scale)

        self.reward_obstacle_approach_coef = float(reward_obstacle_approach_coef)
        self.reward_obstacle_escape_coef = float(reward_obstacle_escape_coef)
        self.reward_clearance_recovery_coef = float(reward_clearance_recovery_coef)
        self.reward_risk_progress_relax_coef = float(reward_risk_progress_relax_coef)

        self.reward_obstacle_guidance_clip_neg = float(reward_obstacle_guidance_clip_neg)
        self.reward_obstacle_guidance_clip_pos = float(reward_obstacle_guidance_clip_pos)

        self.prev_obstacle_clearance = None

        # ===== obstacle phase curriculum =====
        self.randomize_obstacle_phase = randomize_obstacle_phase
        self.obstacle_phase_mode = obstacle_phase_mode
        self.fixed_phase = fixed_phase
        self.hard_phase_prob = hard_phase_prob
        self.fixed_phase_prob = fixed_phase_prob
        self.hard_phase_std = hard_phase_std

        # 当前 episode 实际使用的 obstacle phase
        self.current_obstacle_phase = None

        # ===== ppo_main_13：obstacle parameter curriculum =====
        self.randomize_obstacle_params = randomize_obstacle_params
        self.obstacle_param_curriculum_mode = obstacle_param_curriculum_mode

        if obstacle_param_curriculum_config is None:
            obstacle_param_curriculum_config = {
                "easy_prob": 0.2,
                "medium_prob": 0.4,
                "hard_prob": 0.4,

                "easy": {
                    "base_pos": [25.0, -60.0, -345.0],
                    "amp": [0.0, 35.0, 0.0],
                    "period": 80.0
                },

                "medium": {
                    "base_x_range": [20.0, 30.0],
                    "base_y_range": [-67.0, -53.0],
                    "base_z_range": [-345.0, -345.0],
                    "amp_y_range": [30.0, 40.0],
                    "period_range": [70.0, 90.0]
                },

                "hard": {
                    "base_x_range": [15.0, 35.0],
                    "base_y_range": [-75.0, -45.0],
                    "base_z_range": [-345.0, -345.0],
                    "amp_y_range": [25.0, 45.0],
                    "period_range": [60.0, 100.0]
                }
            }

        self.obstacle_param_curriculum_config = obstacle_param_curriculum_config

        # 当前 episode 实际使用的障碍物参数，后面写入日志
        self.current_obstacle_curriculum_level = "fixed"
        self.current_obstacle_base_pos = self.default_obstacle_base_pos.copy()
        self.current_obstacle_amp = self.default_obstacle_amp.copy()
        self.current_obstacle_period = float(self.default_obstacle_period)
        self.current_obstacle_radius = float(self.default_obstacle_radius)

    def _distance_to_goal(self, x, y, z):
        return math.sqrt(
            (x - self.xd) ** 2 +
            (y - self.yd) ** 2 +
            (z - self.zd) ** 2
        )

    def _sample_target_pos(self):
        """
        每个 episode 采样一个目标点。

        当前阶段：
            x 在 target_x_range 内随机；
            y 在 target_y_range 内随机；
            z 固定为 target_z_fixed；
            target_keep_default_prob=0.0 时，不保留原目标点。
        """
        if not self.randomize_target:
            return self.default_target_pos.copy()

        # 保留原目标点的概率。
        # 当前随机目标训练阶段建议设为 0.0。
        if random.random() < self.target_keep_default_prob:
            return self.default_target_pos.copy()

        x = random.uniform(float(self.target_x_range[0]), float(self.target_x_range[1]))
        y = random.uniform(float(self.target_y_range[0]), float(self.target_y_range[1]))
        z = float(self.target_z_fixed)

        return np.array([x, y, z], dtype=np.float32)


    def _reset_target_randomization(self):
        """
        reset 时更新当前 episode 的目标点。

        关键：
            必须在计算 de0、prev_de 之前执行；
            如果后续重新打开动态障碍物，也应在障碍物路径走廊采样之前执行。
        """
        target_pos = self._sample_target_pos()

        self.xd = float(target_pos[0])
        self.yd = float(target_pos[1])
        self.zd = float(target_pos[2])

        self.current_target_pos = target_pos.copy()

    def set_obstacle_phase(self, phase):
        """
        设置动态障碍物的初始相位。

        phase 单位是弧度。
        固定 phase=0.0 表示复现训练时的障碍物初始状态。
        随机 phase in [0, 2*pi] 表示每个 episode 障碍物从不同运动相位开始。
        """
        if not self.use_dynamic_obstacle:
            return

        self.obstacle.phase = float(phase)

    def _wrap_phase(self, phase):
        """
        将 phase 规整到 [0, 2*pi)。
        """
        return float(phase % (2.0 * math.pi))

    def _sample_range(self, value_range):
        """
        从 [low, high] 中均匀采样一个 float。
        """
        low, high = value_range
        return random.uniform(float(low), float(high))

    def _get_default_obstacle_workspace_bounds(self):
        """
        ppo_main_15：统一定义障碍物活动安全盒子。

        注意：
            这里约束的是障碍物完整球体的活动空间，
            不是末端执行器的完整 workspace。

        z 轴按照当前任务的有效运动深度设置：
            起点附近 z ≈ -271
            目标点 z = -345
        所以写成 [-345.0, -271.0]。
        """
        return {
            "x": [-180.0, 180.0],
            "y": [-180.0, 180.0],
            "z": [-345.0, -271.0]
        }

    def _clip_base_pos_for_bounded_obstacle_motion(
            self,
            base_pos,
            amp,
            radius,
            workspace_bounds=None,
            boundary_margin=2.0
    ):
        """
        根据三维安全盒子、障碍物半径、运动幅值，修正 base_pos。

        目标：
            保证障碍物完整球体在整个正弦运动周期内都不出界。

        对任意一个轴 axis，都满足：
            center_axis(t) = base_axis + amp_axis * sin(...)
            workspace_low <= center_axis(t) - radius - margin
            center_axis(t) + radius + margin <= workspace_high

        等价于 base_axis 必须落在：
            [workspace_low + abs(amp_axis) + radius + margin,
             workspace_high - abs(amp_axis) - radius - margin]
        """
        if workspace_bounds is None:
            workspace_bounds = self._get_default_obstacle_workspace_bounds()

        base_pos = np.array(base_pos, dtype=np.float32)
        amp = np.array(amp, dtype=np.float32)

        axis_names = ["x", "y", "z"]

        for i, axis in enumerate(axis_names):
            low, high = workspace_bounds[axis]

            reach = abs(float(amp[i])) + float(radius) + float(boundary_margin)

            safe_low = float(low) + reach
            safe_high = float(high) - reach

            if safe_low > safe_high:
                raise ValueError(
                    f"障碍物在 {axis} 轴上的运动范围无法放入安全盒子。"
                    f" axis={axis}, "
                    f" workspace=({low}, {high}), "
                    f" amp={amp[i]}, "
                    f" radius={radius}, "
                    f" boundary_margin={boundary_margin}, "
                    f" safe_low={safe_low}, "
                    f" safe_high={safe_high}"
                )

            base_pos[i] = np.clip(base_pos[i], safe_low, safe_high)

        return base_pos.astype(np.float32)

    def _make_bounded_obstacle_params(
            self,
            level_name,
            base_pos,
            amp,
            period,
            workspace_bounds=None,
            boundary_margin=2.0
    ):
        """
        将一组固定障碍物参数转换成“完整球体不出界”的安全参数。

        用途：
            1. fixed/default 障碍物；
            2. easy 障碍物；
            3. 以后任何手动指定 base_pos/amp 的障碍物。

        关键点：
            即使 base_pos 写成 z=-345，
            这里也会根据 radius、amp、boundary_margin 自动把中心修正到安全范围内。
        """
        radius = float(self.default_obstacle_radius)

        if workspace_bounds is None:
            workspace_bounds = self._get_default_obstacle_workspace_bounds()

        base_pos = self._clip_base_pos_for_bounded_obstacle_motion(
            base_pos=base_pos,
            amp=amp,
            radius=radius,
            workspace_bounds=workspace_bounds,
            boundary_margin=boundary_margin
        )

        return {
            "level": level_name,
            "base_pos": np.array(base_pos, dtype=np.float32),
            "amp": np.array(amp, dtype=np.float32),
            "period": float(period),
            "radius": radius
        }

    def _sample_path_corridor_obstacle_params(self, level_cfg, level_name):
        """
        路径走廊采样 + 三轴有界动态障碍物。

        特点：
            1. 障碍物沿起点-终点路径附近采样；
            2. 障碍物可以在 x/y/z 三轴运动；
            3. 障碍物半径固定不变；
            4. x/y/z 都使用统一的安全盒子约束；
            5. 自动修正 base_pos，保证完整球体不出界。
        """

        # 当前项目中的末端起点和目标点
        start_pos = np.array([0.0227, 0.0, -271.4648], dtype=np.float32)
        goal_pos = np.array([self.xd, self.yd, self.zd], dtype=np.float32)

        # alpha 表示障碍物放在起点-终点路径的哪个进度位置
        alpha = self._sample_range(level_cfg["alpha_range"])
        path_point = start_pos + alpha * (goal_pos - start_pos)

        # 先围绕路径点生成一个原始 base_pos
        base_pos_raw = np.array([
            path_point[0] + self._sample_range(level_cfg["offset_x_range"]),
            path_point[1] + self._sample_range(level_cfg["offset_y_range"]),
            path_point[2] + self._sample_range(level_cfg["offset_z_range"])
        ], dtype=np.float32)

        # 三轴运动幅值
        amp = np.array([
            self._sample_range(level_cfg.get("amp_x_range", [0.0, 0.0])),
            self._sample_range(level_cfg.get("amp_y_range", [0.0, 0.0])),
            self._sample_range(level_cfg.get("amp_z_range", [0.0, 0.0]))
        ], dtype=np.float32)

        # 半径固定，不在课程里随机变大
        radius = float(self.default_obstacle_radius)

        # 三维安全盒子
        workspace_bounds = level_cfg.get(
            "workspace_bounds",
            self._get_default_obstacle_workspace_bounds()
        )

        boundary_margin = float(level_cfg.get("boundary_margin", 2.0))

        # 核心：修正 base_pos，确保完整球体在整个运动周期内不出界
        base_pos = self._clip_base_pos_for_bounded_obstacle_motion(
            base_pos=base_pos_raw,
            amp=amp,
            radius=radius,
            workspace_bounds=workspace_bounds,
            boundary_margin=boundary_margin
        )

        period = float(round(self._sample_range(level_cfg["period_range"])))

        return {
            "level": level_name,
            "base_pos": base_pos,
            "amp": amp,
            "period": period,
            "radius": radius
        }

    def _sample_obstacle_params(self):
        """
        路径走廊 + 三轴有界动态障碍物采样。

        相比 ppo_main_14 原始版本：
            1. 不再让 medium/hard 固定在 z=-345；
            2. medium/hard 沿起点-目标路径采样；
            3. x/y/z 都可以运动；
            4. x/y/z 都使用同一套安全盒子约束；
            5. 障碍物半径固定，不引入 radius_range。
        """
        cfg = self.obstacle_param_curriculum_config

        # 不启用参数随机化，直接返回默认障碍物
        if (not self.randomize_obstacle_params) or self.obstacle_param_curriculum_mode == "fixed":
            return {
                "level": "fixed",
                "base_pos": self.default_obstacle_base_pos.copy(),
                "amp": self.default_obstacle_amp.copy(),
                "period": float(self.default_obstacle_period),
                "radius": float(self.default_obstacle_radius)
            }

        if self.obstacle_param_curriculum_mode != "three_level":
            raise ValueError(
                f"未知 obstacle_param_curriculum_mode: {self.obstacle_param_curriculum_mode}"
            )

        easy_prob = float(cfg.get("easy_prob", 0.15))
        medium_prob = float(cfg.get("medium_prob", 0.40))
        hard_prob = float(cfg.get("hard_prob", 0.45))

        prob_sum = max(easy_prob + medium_prob + hard_prob, 1e-8)
        easy_prob = easy_prob / prob_sum
        medium_prob = medium_prob / prob_sum
        hard_prob = hard_prob / prob_sum

        r = random.random()

        # ===== easy：保留旧任务，防止策略遗忘 =====
        if r < easy_prob:
            easy_cfg = cfg["easy"]

            return {
                "level": "easy",
                "base_pos": np.array(easy_cfg["base_pos"], dtype=np.float32),
                "amp": np.array(easy_cfg["amp"], dtype=np.float32),
                "period": float(easy_cfg["period"]),
                "radius": float(self.default_obstacle_radius)
            }

        # ===== medium：路径中后段 + 三轴有界运动 =====
        if r < easy_prob + medium_prob:
            return self._sample_path_corridor_obstacle_params(
                level_cfg=cfg["medium"],
                level_name="medium"
            )

        # ===== hard：更贴近主路径 + 更强三轴有界运动 =====
        return self._sample_path_corridor_obstacle_params(
            level_cfg=cfg["hard"],
            level_name="hard"
        )

    def _reset_obstacle_param_randomization(self):
        """
        ppo_main_14：每个 episode reset 时随机化障碍物运动参数。

        注意：
            修改 period 后，必须重新计算 omega。
            否则障碍物速度和位置会继续使用旧周期。
        """
        if not self.use_dynamic_obstacle:
            self.current_obstacle_curriculum_level = None
            self.current_obstacle_base_pos = None
            self.current_obstacle_amp = None
            self.current_obstacle_period = None
            self.current_obstacle_radius = None
            return

        params = self._sample_obstacle_params()

        self.current_obstacle_curriculum_level = params["level"]
        self.current_obstacle_base_pos = np.array(params["base_pos"], dtype=np.float32)
        self.current_obstacle_amp = np.array(params["amp"], dtype=np.float32)
        self.current_obstacle_period = float(params["period"])
        self.current_obstacle_radius = float(params["radius"])

        # 真正写入障碍物对象
        self.obstacle.base_pos = self.current_obstacle_base_pos.copy()
        self.obstacle.amp = self.current_obstacle_amp.copy()
        self.obstacle.period = self.current_obstacle_period
        self.obstacle.radius = self.current_obstacle_radius

        # 关键：period 改了以后必须重算 omega
        self.obstacle.omega = 2.0 * math.pi / max(self.obstacle.period, 1e-6)


    def _sample_obstacle_phase(self):
        """
        为每个 episode 采样 obstacle phase。

        mode:
            fixed:
                始终使用 fixed_phase。

            uniform:
                在 [0, 2*pi) 均匀随机。

            mixture:
                混合采样：
                    一部分固定 phase=0.0；
                    一部分在 phase=0.0 附近采样 hard phase；
                    一部分全局 uniform phase。
        """
        if self.obstacle_phase_mode == "fixed":
            return self._wrap_phase(self.fixed_phase)

        if self.obstacle_phase_mode == "uniform":
            return random.uniform(0.0, 2.0 * math.pi)

        if self.obstacle_phase_mode == "mixture":
            r = random.random()

            # 1. 固定 phase=0.0，专门照顾当前发现的困难点
            if r < self.fixed_phase_prob:
                return self._wrap_phase(self.fixed_phase)

            # 2. phase=0.0 附近的 hard phase
            if r < self.fixed_phase_prob + self.hard_phase_prob:
                phase = random.gauss(self.fixed_phase, self.hard_phase_std)
                return self._wrap_phase(phase)

            # 3. 其余情况全局均匀采样
            return random.uniform(0.0, 2.0 * math.pi)

        raise ValueError(f"未知 obstacle_phase_mode: {self.obstacle_phase_mode}")

    def _reset_obstacle_randomization(self):
        """
        每个 episode reset 时调用。
        目前只随机 phase，后续可以扩展 amp、period、base_pos。
        """
        if not self.use_dynamic_obstacle:
            self.current_obstacle_phase = None
            return

        if self.randomize_obstacle_phase:
            phase = self._sample_obstacle_phase()
        else:
            phase = self.fixed_phase

        self.current_obstacle_phase = float(phase)
        self.obstacle.phase = self.current_obstacle_phase

    def _get_obstacle_state(self):
        """
        获取当前 step_count 下动态障碍物的位置和速度。

        当前阶段：
            只用于测试，不参与状态、不参与奖励、不参与碰撞检测。
        """
        if not self.use_dynamic_obstacle:
            return None, None

        obs_pos, obs_vel = self.obstacle.state(self.step_count)
        return obs_pos, obs_vel

    def _compute_obstacle_risk(self, ee_pos, obs_pos):
        """
        计算末端执行器与动态障碍物之间的几何风险。

        当前阶段：
            只计算，不改变 reward；
            只计算，不改变 done；
            只计算，不改变 state；
            只用于测试。
        """
        ee_pos = np.array(ee_pos, dtype=np.float32)
        obs_pos = np.array(obs_pos, dtype=np.float32)

        # 1. 末端中心到障碍物中心的距离
        center_dist = np.linalg.norm(obs_pos - ee_pos)

        # 2. 安全碰撞半径
        collision_radius = (
                self.ee_radius +
                self.obstacle.radius +
                self.safety_margin
        )

        # 3. 安全余量
        clearance = center_dist - collision_radius

        # 4. 是否进入危险区
        in_danger_zone = clearance <= 0.0

        risk_info = {
            "center_dist": float(center_dist),
            "collision_radius": float(collision_radius),
            "clearance": float(clearance),
            "in_danger_zone": bool(in_danger_zone)
        }

        return risk_info

    def _get_obstacle_features(self, ee_pos):
        """
        构造动态障碍物相关状态特征。

        当前阶段：
            只计算特征，不接入 _get_state；
            只用于测试，不改变 PPO 输入维度。

        输入：
            ee_pos:
                当前末端执行器位置 [x, y, z]

        输出：
            features:
                9维动态障碍物特征：
                [
                    rel_pos_x_norm,
                    rel_pos_y_norm,
                    rel_pos_z_norm,

                    rel_vel_x_norm,
                    rel_vel_y_norm,
                    rel_vel_z_norm,

                    clearance_norm,
                    closing_speed_norm,
                    ttc_norm
                ]

            debug_info:
                未归一化的中间量，方便打印检查。
        """
        ee_pos = np.array(ee_pos, dtype=np.float32)

        # 当前障碍物位置和速度
        obs_pos, obs_vel = self._get_obstacle_state()

        # 如果没有上一时刻末端位置，就认为末端速度为0
        if self.prev_ee_pos is None:
            ee_vel = np.zeros(3, dtype=np.float32)
        else:
            ee_vel = ee_pos - self.prev_ee_pos

        # 障碍物相对末端的位置
        # 含义：从末端指向障碍物的向量
        rel_pos = obs_pos - ee_pos

        # 障碍物相对末端的速度
        # 含义：障碍物相对于末端怎么运动
        rel_vel = obs_vel - ee_vel

        # 几何风险
        risk_info = self._compute_obstacle_risk(
            ee_pos=ee_pos,
            obs_pos=obs_pos
        )

        clearance = risk_info["clearance"]

        # 计算接近速度 closing_speed
        center_dist = risk_info["center_dist"]

        if center_dist < 1e-6:
            unit_rel_pos = np.zeros(3, dtype=np.float32)
        else:
            unit_rel_pos = rel_pos / center_dist

        # closing_speed > 0 表示二者正在接近
        # closing_speed < 0 表示二者正在远离
        closing_speed = -float(np.dot(rel_vel, unit_rel_pos))

        # 预计碰撞时间 ttc
        if closing_speed > 1e-6:
            ttc = clearance / closing_speed
        else:
            ttc = self.ttc_max

        ttc = float(np.clip(ttc, 0.0, self.ttc_max))

        features = [
            rel_pos[0] / self.obstacle_pos_scale,
            rel_pos[1] / self.obstacle_pos_scale,
            rel_pos[2] / self.obstacle_pos_scale,

            rel_vel[0] / self.obstacle_vel_scale,
            rel_vel[1] / self.obstacle_vel_scale,
            rel_vel[2] / self.obstacle_vel_scale,

            clearance / self.obstacle_pos_scale,
            closing_speed / self.obstacle_vel_scale,
            ttc / self.ttc_max
        ]

        debug_info = {
            "obs_pos": obs_pos,
            "obs_vel": obs_vel,
            "ee_vel": ee_vel,
            "rel_pos": rel_pos,
            "rel_vel": rel_vel,
            "center_dist": risk_info["center_dist"],
            "clearance": clearance,
            "closing_speed": closing_speed,
            "ttc": ttc,
            "features": features
        }

        return features, debug_info

    def _compute_obstacle_safety_penalties(
            self,
            clearance,
            ttc,
            closing_speed,
            obstacle_collision
    ):
        """
        ppo_main_18：动态障碍物连续安全惩罚。

        设计：
            1. near 用于几何距离太近；
            2. TTC 用于正在接近且预计碰撞时间短；
            3. joint risk 用于同时“太近 + 快撞”的高危状态；
            4. 使用线性 + 平方混合曲线，保留平滑性，同时增强早期风险提醒；
            5. 单步安全惩罚做上限裁剪，避免破坏 PPO reward 尺度。
        """
        reward_obstacle_near = 0.0
        reward_ttc = 0.0
        reward_joint = 0.0

        near_active = False
        ttc_active = False
        joint_active = False

        clearance = float(clearance)
        ttc = float(ttc)
        closing_speed = float(closing_speed)

        # 已经碰撞时，只使用 collision penalty，避免同一步重复叠加。
        if obstacle_collision:
            return {
                "reward_obstacle_near": 0.0,
                "reward_ttc": 0.0,
                "reward_obstacle_joint": 0.0,
                "reward_obstacle_safety_penalty": 0.0,
                "obstacle_near_penalty_active": False,
                "obstacle_ttc_penalty_active": False,
                "obstacle_joint_penalty_active": False,
                "obstacle_near_ratio": 0.0,
                "obstacle_ttc_ratio": 0.0,
                "obstacle_joint_ratio": 0.0
            }

        # ===== 1. near-clearance risk =====
        near_ratio = 0.0
        if (
                self.use_obstacle_near_penalty and
                self.obstacle_near_penalty_coef > 0.0 and
                self.obstacle_near_clearance > 1e-6 and
                0.0 < clearance < self.obstacle_near_clearance
        ):
            near_ratio = (
                                 self.obstacle_near_clearance - clearance
                         ) / self.obstacle_near_clearance

            near_ratio = float(np.clip(near_ratio, 0.0, 1.0))

            # 线性 + 平方混合：比纯平方更早产生有效信号
            near_risk = 0.7 * near_ratio + 0.3 * (near_ratio ** 2)

            reward_obstacle_near = -self.obstacle_near_penalty_coef * near_risk
            near_active = True

        # ===== 2. TTC risk =====
        ttc_ratio = 0.0
        if (
                self.use_ttc_penalty and
                self.ttc_penalty_coef > 0.0 and
                self.ttc_threshold > 1e-6 and
                closing_speed > 1e-6 and
                0.0 < ttc < self.ttc_threshold
        ):
            ttc_ratio = (
                                self.ttc_threshold - ttc
                        ) / self.ttc_threshold

            ttc_ratio = float(np.clip(ttc_ratio, 0.0, 1.0))

            # TTC 同样使用混合曲线
            ttc_risk = 0.7 * ttc_ratio + 0.3 * (ttc_ratio ** 2)

            reward_ttc = -self.ttc_penalty_coef * ttc_risk
            ttc_active = True

        # ===== 3. joint risk：又近又正在快速接近 =====
        joint_ratio = near_ratio * ttc_ratio

        if (
                self.obstacle_joint_penalty_coef > 0.0 and
                joint_ratio > 1e-6
        ):
            reward_joint = -self.obstacle_joint_penalty_coef * joint_ratio
            joint_active = True

        reward_obstacle_safety_penalty_raw = (
                reward_obstacle_near +
                reward_ttc +
                reward_joint
        )

        # ===== 4. 单步惩罚上限 =====
        max_penalty = float(self.reward_obstacle_safety_penalty_max)

        if max_penalty > 0.0:
            reward_obstacle_safety_penalty = float(
                np.clip(
                    reward_obstacle_safety_penalty_raw,
                    -max_penalty,
                    0.0
                )
            )
        else:
            reward_obstacle_safety_penalty = float(
                reward_obstacle_safety_penalty_raw
            )

        return {
            "reward_obstacle_near": float(reward_obstacle_near),
            "reward_ttc": float(reward_ttc),
            "reward_obstacle_joint": float(reward_joint),
            "reward_obstacle_safety_penalty": float(reward_obstacle_safety_penalty),

            "obstacle_near_penalty_active": bool(near_active),
            "obstacle_ttc_penalty_active": bool(ttc_active),
            "obstacle_joint_penalty_active": bool(joint_active),

            "obstacle_near_ratio": float(near_ratio),
            "obstacle_ttc_ratio": float(ttc_ratio),
            "obstacle_joint_ratio": float(joint_ratio)
        }

    def _compute_risk_guidance_reward(
            self,
            clearance,
            ttc,
            closing_speed,
            ee_vel,
            rel_pos,
            reward_progress,
            obstacle_collision
    ):
        """
        ppo_main_22：风险门控势场塑形奖励。

        核心目标：
            平时追目标；
            高风险时优先恢复 clearance；
            防止智能体顶着障碍物继续冲目标。
        """
        info = {
            "risk_guidance_active": False,

            "risk_guidance_clearance_risk": 0.0,
            "risk_guidance_ttc_risk": 0.0,
            "risk_guidance_gate": 0.0,

            "reward_obstacle_approach": 0.0,
            "reward_obstacle_escape": 0.0,
            "reward_clearance_recovery": 0.0,
            "reward_risk_progress_relax": 0.0,

            "reward_obstacle_guidance_raw": 0.0,
            "reward_obstacle_guidance": 0.0,

            "ee_speed_to_obstacle": 0.0,
            "clearance_delta": 0.0
        }

        if (not self.use_risk_guidance_reward) or obstacle_collision:
            return info

        clearance = float(clearance)
        ttc = float(ttc)
        closing_speed = float(closing_speed)
        reward_progress = float(reward_progress)

        ee_vel = np.array(ee_vel, dtype=np.float32)
        rel_pos = np.array(rel_pos, dtype=np.float32)

        # 1. clearance 风险：提前到 40 开始门控
        clearance_risk = 0.0
        if self.risk_guidance_clearance > 1e-6:
            clearance_risk = (
                    self.risk_guidance_clearance - clearance
            ) / self.risk_guidance_clearance
            clearance_risk = float(np.clip(clearance_risk, 0.0, 1.0))

        # 2. TTC 风险：只有正在接近时才启用
        ttc_risk = 0.0
        if (
                self.risk_guidance_ttc > 1e-6 and
                closing_speed > 1e-6 and
                0.0 < ttc < self.risk_guidance_ttc
        ):
            ttc_risk = (
                    self.risk_guidance_ttc - ttc
            ) / self.risk_guidance_ttc
            ttc_risk = float(np.clip(ttc_risk, 0.0, 1.0))

        # 3. 联合风险门控：任一风险高，gate 都会变大
        risk_gate = 1.0 - (1.0 - clearance_risk) * (1.0 - ttc_risk)
        risk_gate = float(np.clip(risk_gate, 0.0, 1.0))

        if risk_gate <= 1e-6:
            return info

        # 4. 判断末端速度是否朝障碍物方向
        rel_norm = float(np.linalg.norm(rel_pos))
        if rel_norm < 1e-6:
            unit_to_obstacle = np.zeros(3, dtype=np.float32)
        else:
            unit_to_obstacle = rel_pos / rel_norm

        # rel_pos = obs_pos - ee_pos
        # dot > 0：末端朝障碍物运动
        # dot < 0：末端远离障碍物运动
        ee_speed_to_obstacle = float(np.dot(ee_vel, unit_to_obstacle))

        ee_speed_to_obstacle_norm = (
                ee_speed_to_obstacle /
                max(self.risk_guidance_ee_vel_scale, 1e-6)
        )

        approach_ratio = float(np.clip(ee_speed_to_obstacle_norm, 0.0, 1.0))
        escape_ratio = float(np.clip(-ee_speed_to_obstacle_norm, 0.0, 1.0))

        reward_obstacle_approach = (
                -self.reward_obstacle_approach_coef *
                risk_gate *
                approach_ratio
        )

        reward_obstacle_escape = (
                self.reward_obstacle_escape_coef *
                risk_gate *
                escape_ratio
        )

        # 5. clearance recovery：奖励安全距离恢复
        if self.prev_obstacle_clearance is None:
            clearance_delta = 0.0
        else:
            clearance_delta = clearance - float(self.prev_obstacle_clearance)

        clearance_delta_norm = (
                clearance_delta /
                max(self.risk_guidance_clearance, 1e-6)
        )
        clearance_delta_norm = float(np.clip(clearance_delta_norm, -1.0, 1.0))

        reward_clearance_recovery = (
                self.reward_clearance_recovery_coef *
                risk_gate *
                clearance_delta_norm
        )

        # 6. 高风险时削弱正向目标进展奖励
        if reward_progress > 0.0:
            reward_risk_progress_relax = (
                    -self.reward_risk_progress_relax_coef *
                    risk_gate *
                    reward_progress
            )
        else:
            reward_risk_progress_relax = 0.0

        reward_obstacle_guidance_raw = (
                reward_obstacle_approach +
                reward_obstacle_escape +
                reward_clearance_recovery +
                reward_risk_progress_relax
        )

        # 7. 非对称裁剪：负向可以强一点，正向奖励必须保守
        reward_obstacle_guidance = float(
            np.clip(
                reward_obstacle_guidance_raw,
                -self.reward_obstacle_guidance_clip_neg,
                self.reward_obstacle_guidance_clip_pos
            )
        )

        info.update({
            "risk_guidance_active": True,

            "risk_guidance_clearance_risk": float(clearance_risk),
            "risk_guidance_ttc_risk": float(ttc_risk),
            "risk_guidance_gate": float(risk_gate),

            "reward_obstacle_approach": float(reward_obstacle_approach),
            "reward_obstacle_escape": float(reward_obstacle_escape),
            "reward_clearance_recovery": float(reward_clearance_recovery),
            "reward_risk_progress_relax": float(reward_risk_progress_relax),

            "reward_obstacle_guidance_raw": float(reward_obstacle_guidance_raw),
            "reward_obstacle_guidance": float(reward_obstacle_guidance),

            "ee_speed_to_obstacle": float(ee_speed_to_obstacle),
            "clearance_delta": float(clearance_delta)
        })

        return info

    def _angle_to_norm(self, angle):
        """
        将角度从 [down, up] 归一化到大约 [-1, 1]
        例如 down=-10, up=90，则中心为40，半范围为50
        """
        center = (self.up + self.down) / 2.0
        half_range = (self.up - self.down) / 2.0
        return (angle - center) / max(half_range, 1e-6)

    def _get_state(self, x, y, z):
        """
        构造给 PPO 网络使用的状态。

        动态障碍物版本：

        基础 6 维：
            [
                归一化角度 n0,
                归一化角度 n1,
                归一化角度 n2,
                相对目标点的 x 偏差 / 初始距离,
                相对目标点的 y 偏差 / 初始距离,
                相对目标点的 z 偏差 / 初始距离
            ]

        动态障碍物 9 维：
            [
                障碍物相对末端 x / obstacle_pos_scale,
                障碍物相对末端 y / obstacle_pos_scale,
                障碍物相对末端 z / obstacle_pos_scale,

                障碍物相对末端速度 vx / obstacle_vel_scale,
                障碍物相对末端速度 vy / obstacle_vel_scale,
                障碍物相对末端速度 vz / obstacle_vel_scale,

                clearance / obstacle_pos_scale,
                closing_speed / obstacle_vel_scale,
                ttc / ttc_max
            ]

        总维度：
            use_dynamic_obstacle=False -> 6
            use_dynamic_obstacle=True  -> 15
        """
        if not self.use_state_norm:
            base_state = [self.n0, self.n1, self.n2, x, y, z]
        else:
            de0_safe = max(self.de0 if self.de0 is not None else 1.0, 1e-6)

            base_state = [
                self._angle_to_norm(self.n0),
                self._angle_to_norm(self.n1),
                self._angle_to_norm(self.n2),
                (x - self.xd) / de0_safe,
                (y - self.yd) / de0_safe,
                (z - self.zd) / de0_safe
            ]

        # =========================================================
        # 随机目标无障碍阶段：
        #   use_dynamic_obstacle=False
        #   keep_obstacle_state_dim=True
        #   返回 6维 base_state + 9维全0占位 = 15维
        # =========================================================
        if not self.use_dynamic_obstacle:
            if self.keep_obstacle_state_dim:
                obstacle_features = [0.0] * 9
                state = base_state + obstacle_features
            else:
                state = base_state

            state = [float(v) for v in state]
            return state

        # 注意：统一使用 [x, y, z]，不要写成 [x, z, y]
        ee_pos = np.array([x, y, z], dtype=np.float32)

        # 如果开启 mask，则即使 use_dynamic_obstacle=True，也把后9维置零
        # 当前阶段主要用于无障碍随机目标训练；后续重新加入障碍物时改为 False
        if self.mask_obstacle_features:
            obstacle_features = [0.0] * 9
        else:
            obstacle_features, _ = self._get_obstacle_features(ee_pos)

        state = base_state + obstacle_features

        # 统一转成普通 float，避免 state 里混入 np.float32 / np.float64
        state = [float(v) for v in state]

        return state

    def step(self, action):
        self.step_count += 1

        change = [
            [1, 1, 1], [1, 1, 0], [1, 1, -1], [1, 0, 1], [1, 0, 0], [1, 0, -1], [1, -1, 1],
            [1, -1, 0], [1, -1, -1], [0, 1, 1], [0, 1, 0], [0, 1, -1], [0, 0, 1],
            [0, 0, -1], [0, -1, 1], [0, -1, 0], [0, -1, -1], [-1, 1, 1], [-1, 1, 0], [-1, 1, -1],
            [-1, 0, 1], [-1, 0, 0], [-1, 0, -1], [-1, -1, 1], [-1, -1, 0], [-1, -1, -1]
        ]

        self.n0 = min(self.up, max(self.down, self.n0 + change[action][0]))
        self.n1 = min(self.up, max(self.down, self.n1 + change[action][1]))
        self.n2 = min(self.up, max(self.down, self.n2 + change[action][2]))

        x, z, y = robot(self.n0, self.n1, self.n2)

        de = self._distance_to_goal(x, y, z)

        # 返回给 PPO 的状态使用归一化状态
        next_state = self._get_state(x, y, z)

        # 防止除零
        de0_safe = max(self.de0, 1e-6)

        # 1. 距离进展奖励：靠近目标为正，远离目标为负
        progress = (self.prev_de - de) / de0_safe
        reward_progress = self.reward_progress_coef * progress

        # 2. 当前距离惩罚：越远越差
        reward_distance = -self.reward_distance_coef * (de / de0_safe)

        # 3. 每步小惩罚：鼓励更短路径
        reward_step = -self.reward_step_penalty

        reward = reward_progress + reward_distance + reward_step

        # =========================
        # collision v1：障碍物风险计算 + 碰撞终止 + obstacle_info记录
        # =========================
        obstacle_collision = False
        obstacle_collision_reward = 0.0

        # ===== 无障碍/屏蔽障碍物阶段的默认占位信息 =====
        # 这样即使 use_dynamic_obstacle=False，后续日志字段也不会缺失。
        obstacle_info = {
            "obstacle_collision_reward": 0.0,

            "obstacle_x": None,
            "obstacle_y": None,
            "obstacle_z": None,

            "obstacle_center_dist": float("inf"),
            "obstacle_collision_radius": 0.0,
            "obstacle_clearance": float("inf"),
            "obstacle_in_danger_zone": False,

            "reward_obstacle_near": 0.0,
            "reward_ttc": 0.0,
            "reward_obstacle_safety_penalty": 0.0,

            "obstacle_near_penalty_active": False,
            "obstacle_ttc_penalty_active": False,

            "obstacle_near_ratio": 0.0,
            "obstacle_ttc_ratio": 0.0,
            "obstacle_joint_ratio": 0.0,

            "obstacle_near_clearance_threshold": float(self.obstacle_near_clearance),
            "obstacle_ttc_threshold": float(self.ttc_threshold),
            "obstacle_joint_penalty_coef": float(self.obstacle_joint_penalty_coef),
            "reward_obstacle_safety_penalty_max": float(self.reward_obstacle_safety_penalty_max),

            "obstacle_ee_vel_x": 0.0,
            "obstacle_ee_vel_y": 0.0,
            "obstacle_ee_vel_z": 0.0,

            "obstacle_rel_pos_x": 0.0,
            "obstacle_rel_pos_y": 0.0,
            "obstacle_rel_pos_z": 0.0,

            "obstacle_rel_vel_x": 0.0,
            "obstacle_rel_vel_y": 0.0,
            "obstacle_rel_vel_z": 0.0,

            "obstacle_closing_speed": 0.0,
            "obstacle_ttc": float(self.ttc_max),

            "obstacle_feature_dim": 9,
            "obstacle_features": [0.0] * 9
        }

        safety_penalty_info = {
            "reward_obstacle_near": 0.0,
            "reward_ttc": 0.0,
            "reward_obstacle_safety_penalty": 0.0,
            "obstacle_near_penalty_active": False,
            "obstacle_ttc_penalty_active": False,
            "obstacle_near_ratio": 0.0,
            "obstacle_ttc_ratio": 0.0
        }

        # 先计算与障碍物无关的基础终止条件
        raw_goal_success = de <= self.success_radius

        out_of_workspace = (
                z < -386 or
                x < -180 or x > 180 or
                y < -180 or y > 180
        )

        done = False
        terminal_reason = "not_terminal"

        if self.use_dynamic_obstacle:
            obs_pos, obs_vel = self._get_obstacle_state()

            # 注意：这里必须使用 [x, y, z]，不要写成 [x, z, y]
            ee_pos = np.array([x, y, z], dtype=np.float32)

            risk_info = self._compute_obstacle_risk(
                ee_pos=ee_pos,
                obs_pos=obs_pos
            )

            obstacle_features, obstacle_feature_debug = self._get_obstacle_features(
                ee_pos=ee_pos
            )

            # collision v1：进入几何危险区就视为碰撞
            obstacle_collision = bool(
                self.obstacle_collision_done and
                risk_info["in_danger_zone"]
            )

            if obstacle_collision:
                obstacle_collision_reward = -self.reward_obstacle_collision
                reward += obstacle_collision_reward

            safety_penalty_info = self._compute_obstacle_safety_penalties(
                clearance=risk_info["clearance"],
                ttc=obstacle_feature_debug["ttc"],
                closing_speed=obstacle_feature_debug["closing_speed"],
                obstacle_collision=obstacle_collision
            )
            reward += safety_penalty_info["reward_obstacle_safety_penalty"]

            risk_guidance_info = self._compute_risk_guidance_reward(
                clearance=risk_info["clearance"],
                ttc=obstacle_feature_debug["ttc"],
                closing_speed=obstacle_feature_debug["closing_speed"],
                ee_vel=obstacle_feature_debug["ee_vel"],
                rel_pos=obstacle_feature_debug["rel_pos"],
                reward_progress=reward_progress,
                obstacle_collision=obstacle_collision
            )

            reward += risk_guidance_info["reward_obstacle_guidance"]

            obstacle_info = {
                "obstacle_x": float(obs_pos[0]),
                "obstacle_y": float(obs_pos[1]),
                "obstacle_z": float(obs_pos[2]),

                "obstacle_vx": float(obs_vel[0]),
                "obstacle_vy": float(obs_vel[1]),
                "obstacle_vz": float(obs_vel[2]),

                "obstacle_center_dist": risk_info["center_dist"],
                "obstacle_collision_radius": risk_info["collision_radius"],
                "obstacle_clearance": risk_info["clearance"],
                "obstacle_in_danger_zone": risk_info["in_danger_zone"],

                # collision v1新增日志
                "obstacle_collision": obstacle_collision,
                "reward_obstacle_collision": float(obstacle_collision_reward),

                # near-clearance / TTC 连续安全惩罚日志
                "reward_obstacle_near": safety_penalty_info["reward_obstacle_near"],
                "reward_ttc": safety_penalty_info["reward_ttc"],
                "reward_obstacle_joint": safety_penalty_info["reward_obstacle_joint"],
                "reward_obstacle_safety_penalty": safety_penalty_info["reward_obstacle_safety_penalty"],

                "obstacle_near_penalty_active": safety_penalty_info["obstacle_near_penalty_active"],
                "obstacle_ttc_penalty_active": safety_penalty_info["obstacle_ttc_penalty_active"],
                "obstacle_joint_penalty_active": safety_penalty_info["obstacle_joint_penalty_active"],

                "obstacle_near_ratio": safety_penalty_info["obstacle_near_ratio"],
                "obstacle_ttc_ratio": safety_penalty_info["obstacle_ttc_ratio"],
                "obstacle_joint_ratio": safety_penalty_info["obstacle_joint_ratio"],

                "obstacle_near_clearance_threshold": float(self.obstacle_near_clearance),
                "obstacle_ttc_threshold": float(self.ttc_threshold),
                "obstacle_joint_penalty_coef": float(self.obstacle_joint_penalty_coef),
                "reward_obstacle_safety_penalty_max": float(self.reward_obstacle_safety_penalty_max),

                # ===== 未归一化调试量 =====
                "obstacle_ee_vel_x": float(obstacle_feature_debug["ee_vel"][0]),
                "obstacle_ee_vel_y": float(obstacle_feature_debug["ee_vel"][1]),
                "obstacle_ee_vel_z": float(obstacle_feature_debug["ee_vel"][2]),

                "obstacle_rel_pos_x": float(obstacle_feature_debug["rel_pos"][0]),
                "obstacle_rel_pos_y": float(obstacle_feature_debug["rel_pos"][1]),
                "obstacle_rel_pos_z": float(obstacle_feature_debug["rel_pos"][2]),

                "obstacle_rel_vel_x": float(obstacle_feature_debug["rel_vel"][0]),
                "obstacle_rel_vel_y": float(obstacle_feature_debug["rel_vel"][1]),
                "obstacle_rel_vel_z": float(obstacle_feature_debug["rel_vel"][2]),

                "obstacle_closing_speed": float(obstacle_feature_debug["closing_speed"]),
                "obstacle_ttc": float(obstacle_feature_debug["ttc"]),

                # ===== 归一化后真正准备给 PPO 用的 9维障碍物特征 =====
                "obstacle_feature_dim": len(obstacle_features),
                "obstacle_features": [float(v) for v in obstacle_features],

                # ===== ppo_main_22：风险门控 guidance reward 日志 =====
                "risk_guidance_active": risk_guidance_info["risk_guidance_active"],
                "risk_guidance_clearance_risk": risk_guidance_info["risk_guidance_clearance_risk"],
                "risk_guidance_ttc_risk": risk_guidance_info["risk_guidance_ttc_risk"],
                "risk_guidance_gate": risk_guidance_info["risk_guidance_gate"],

                "reward_obstacle_approach": risk_guidance_info["reward_obstacle_approach"],
                "reward_obstacle_escape": risk_guidance_info["reward_obstacle_escape"],
                "reward_clearance_recovery": risk_guidance_info["reward_clearance_recovery"],
                "reward_risk_progress_relax": risk_guidance_info["reward_risk_progress_relax"],

                "reward_obstacle_guidance_raw": risk_guidance_info["reward_obstacle_guidance_raw"],
                "reward_obstacle_guidance": risk_guidance_info["reward_obstacle_guidance"],

                "ee_speed_to_obstacle": risk_guidance_info["ee_speed_to_obstacle"],
                "clearance_delta": risk_guidance_info["clearance_delta"]
            }

        # =========================
        # 终止逻辑：collision 优先级最高
        # =========================
        safe_success = raw_goal_success and (not obstacle_collision)

        if obstacle_collision:
            done = True
            terminal_reason = "obstacle_collision"
        elif safe_success:
            reward += self.reward_success
            done = True
            terminal_reason = "safe_success"
        elif out_of_workspace:
            reward -= self.reward_fail
            done = True
            terminal_reason = "out_of_workspace"

        # success 现在专指安全成功，而不是单纯到达目标球
        success = safe_success

        # 记录本步关键信息
        info = {
            "success": success,
            "safe_success": safe_success,        # 表示有没有安全到达目标
            "raw_goal_success": raw_goal_success,        # 只表示有没有到达目标
            "obstacle_collision": obstacle_collision,        # 表示有没有撞障碍物
            "out_of_workspace": out_of_workspace,
            "terminal_reason": terminal_reason,
            "distance": de,
            "x": x,
            "y": y,
            "z": z,

            # ===== 当前 episode 目标点 =====
            "target_x": self.xd,
            "target_y": self.yd,
            "target_z": self.zd,
            "target_offset_xy_from_default": float(
                math.sqrt(
                    (self.xd - float(self.default_target_pos[0])) ** 2 +
                    (self.yd - float(self.default_target_pos[1])) ** 2
                )
            ),

            # ===== 记录本 episode 的障碍物初始相位 =====
            "obstacle_phase": self.current_obstacle_phase,

            # ===== ppo_main_14：记录当前 episode 的障碍物参数 =====
            "obstacle_curriculum_level": self.current_obstacle_curriculum_level,

            "obstacle_base_x": (
                float(self.current_obstacle_base_pos[0])
                if self.current_obstacle_base_pos is not None else None
            ),
            "obstacle_base_y": (
                float(self.current_obstacle_base_pos[1])
                if self.current_obstacle_base_pos is not None else None
            ),
            "obstacle_base_z": (
                float(self.current_obstacle_base_pos[2])
                if self.current_obstacle_base_pos is not None else None
            ),

            "obstacle_amp_x": (
                float(self.current_obstacle_amp[0])
                if self.current_obstacle_amp is not None else None
            ),
            "obstacle_amp_y": (
                float(self.current_obstacle_amp[1])
                if self.current_obstacle_amp is not None else None
            ),
            "obstacle_amp_z": (
                float(self.current_obstacle_amp[2])
                if self.current_obstacle_amp is not None else None
            ),

            "obstacle_period_current": self.current_obstacle_period,
            "obstacle_radius_current": self.current_obstacle_radius,

            "reward_progress": float(reward_progress),
            "reward_distance": float(reward_distance),
            "reward_step": float(reward_step)
        }

        # 把障碍物信息合并进 info
        info.update(obstacle_info)

        self.prev_de = de

        if self.use_dynamic_obstacle:
            self.prev_obstacle_clearance = float(
                obstacle_info.get(
                    "obstacle_clearance",
                    self.prev_obstacle_clearance
                )
            )

        # 更新上一时刻末端位置，供下一步计算 ee_vel 使用
        # 注意：统一使用 [x, y, z]，不要写成 [x, z, y]
        self.prev_ee_pos = np.array([x, y, z], dtype=np.float32).copy()

        return next_state, reward, done, info

    def reset(self):
        self.n0 = 0
        self.n1 = 0
        self.n2 = 0
        self.step_count = 0

        # ===== 每个 episode 先随机目标点 =====
        self._reset_target_randomization()

        # 每个 episode 开始时，先采样本轮障碍物参数，再采样本轮障碍物相位
        # 顺序很重要：先改 period/base/amp，再设置 phase
        self._reset_obstacle_param_randomization()
        self._reset_obstacle_randomization()

        x, z, y = robot(self.n0, self.n1, self.n2)

        # 注意：统一使用 [x, y, z]，不要写成 [x, z, y]
        ee_pos = np.array([x, y, z], dtype=np.float32)
        self.prev_ee_pos = ee_pos.copy()

        if self.use_dynamic_obstacle:
            obs_pos, _ = self._get_obstacle_state()
            risk_info = self._compute_obstacle_risk(
                ee_pos=ee_pos,
                obs_pos=obs_pos
            )
            self.prev_obstacle_clearance = float(risk_info["clearance"])
        else:
            self.prev_obstacle_clearance = None

        # 当前初始状态到目标点的距离
        de = self._distance_to_goal(x, y, z)

        # 本轮初始距离，用于奖励归一化，也用于状态归一化
        self.de0 = de

        # 上一步距离。刚 reset 时还没有上一步，所以设为初始距离
        self.prev_de = de

        # reset 返回归一化后的初始状态
        state = self._get_state(x, y, z)

        return state


def robot(a, b, c):
    n0_1 = str(a)
    n1_1 = str(b)
    n2_1 = str(c)
    j = ','
    str_1 = n0_1 + j + n1_1 + j + n2_1

    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    localaddr = ("127.0.0.1", 7788)
    udp_socket.bind(localaddr)

    send_data = str_1
    udp_socket.sendto(send_data.encode("utf-8"), ("127.0.0.1", 12502))
    recv_data = udp_socket.recvfrom(1024)

    recv_msg = recv_data[0]
    recv_msg = recv_msg.decode("utf-8")

    b = recv_msg.rsplit('|', 18)
    de = np.zeros(30)
    de_robot = [[0] * 3 for _ in range(10)]
    for i in range(10):
        c = b[i].rsplit(',', 2)
        for j in range(3):
            c[j] = float(c[j])
            de[j] = c[j]
            de_robot[i][j] = de[j]
    udp_socket.close()
    return de_robot[9][0], de_robot[9][1], de_robot[9][2]


def moving_average(a, window_size):
    cumulative_sum = np.cumsum(np.insert(a, 0, 0))
    middle = (cumulative_sum[window_size:] - cumulative_sum[:-window_size]) / window_size
    r = np.arange(1, window_size - 1, 2)
    begin = np.cumsum(a[:window_size - 1])[::2] / r
    end = (np.cumsum(a[:-window_size:-1])[::2] / r)[::-1]
    return np.concatenate((begin, middle, end))


def save_training_results(
        return_list,
        plot_name_prefix="ppo_delta",
        excel_file="DELTAreturn_PPO.xlsx",
        output_dir=None
):
    """
    保存训练曲线和 return 数据。

    关键改动：
        output_dir 统一控制所有输出路径；
        不再依赖当前工作目录；
        图片和 Excel 都保存到 output_dir。
    """
    if len(return_list) == 0:
        print("当前没有可保存的训练结果。")
        return {}

    if output_dir is None:
        output_dir = os.getcwd()

    os.makedirs(output_dir, exist_ok=True)

    raw_plot_file = os.path.join(
        output_dir,
        f"{plot_name_prefix}_raw_return.png"
    )

    mv_plot_file = os.path.join(
        output_dir,
        f"{plot_name_prefix}_moving_avg_return.png"
    )

    excel_path = (
        excel_file
        if os.path.isabs(excel_file)
        else os.path.join(output_dir, excel_file)
    )

    episodes_list = list(range(1, len(return_list) + 1))

    plt.figure(figsize=(8, 6))
    plt.plot(episodes_list, return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('PPO on Delta - Raw Return')
    plt.tight_layout()
    plt.savefig(raw_plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    if len(return_list) >= 9:
        mv_return = moving_average(return_list, 9)
    else:
        mv_return = np.array(return_list, dtype=float)

    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(mv_return) + 1), mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('PPO on Delta - Moving Average Return')
    plt.tight_layout()
    plt.savefig(mv_plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    print("原始回报图已保存为：", raw_plot_file)
    print("平滑回报图已保存为：", mv_plot_file)

    max_len = max(len(return_list), len(mv_return))
    raw_pad = list(return_list) + [None] * (max_len - len(return_list))
    mv_pad = list(mv_return) + [None] * (max_len - len(mv_return))

    data = {
        "episode": list(range(1, max_len + 1)),
        "moving_avg_return": mv_pad,
        "raw_return": raw_pad
    }

    df = pd.DataFrame(data)
    df.to_excel(excel_path, index=False)

    print("训练数据已保存为：", excel_path)

    return {
        "raw_plot_file": raw_plot_file,
        "moving_avg_plot_file": mv_plot_file,
        "excel_path": excel_path
    }


def compute_advantage(gamma, lmbda, td_delta, episode_ends):
    advantage = torch.zeros_like(td_delta)
    gae = 0.0

    for t in reversed(range(len(td_delta))):
        # episode_ends 用来防止 GAE 跨 episode 串起来
        mask = 1.0 - episode_ends[t]

        gae = td_delta[t] + gamma * lmbda * mask * gae
        advantage[t] = gae

    return advantage


def make_transition_dict():
    return {
        'states': [],
        'actions': [],
        'next_states': [],
        'rewards': [],

        # dones：只表示环境真实终止，比如成功或越界
        # timeout 不放进 dones
        'dones': [],

        # episode_ends：表示这一轮 episode 是否结束
        # env_done 和 timeout 都算 episode_end
        'episode_ends': [],

        'log_probs': []
    }


def orthogonal_init(layer, gain=math.sqrt(2), bias_const=0.0):
    """
    PPO 中常用的正交初始化。
    hidden层通常用 sqrt(2)，actor输出层用 0.01，critic输出层用 1.0。
    """
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, bias_const)
    return layer


# actor网络改成更稳定写法
class PolicyNet(nn.Module):
    """
    Dual-Branch Risk-Gated Fusion Actor

    设计目标：
        1. 将目标/机器人状态与障碍物风险状态分开编码；
        2. 使用风险门控增强高风险状态下的障碍物特征影响；
        3. 显式建模 goal_feat 与 obs_feat 的交互；
        4. 输出 26 个离散动作的 logits。

    状态约定：
        state[:6]  : 机器人/目标相关状态
        state[6:]  : 障碍物相关状态，共 9 维
    """

    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.base_dim = 6
        self.obs_dim = state_dim - self.base_dim

        if self.obs_dim <= 0:
            raise ValueError(
                f"Dual-Branch Actor 需要 state_dim > 6，当前 state_dim={state_dim}"
            )

        # =========================================================
        # 1. 目标/机器人分支
        #    输入：state[:6]
        #    作用：学习如何到达目标
        # =========================================================
        goal_hidden_dim = hidden_dim // 2

        self.goal_fc1 = nn.Linear(self.base_dim, goal_hidden_dim)
        self.goal_ln1 = nn.LayerNorm(goal_hidden_dim)

        self.goal_fc2 = nn.Linear(goal_hidden_dim, goal_hidden_dim)
        self.goal_ln2 = nn.LayerNorm(goal_hidden_dim)

        # =========================================================
        # 2. 障碍物/风险分支
        #    输入：state[6:]
        #    作用：学习障碍物相对位置、相对速度、clearance、TTC 等风险信息
        # =========================================================
        obs_hidden_dim = hidden_dim // 2

        self.obs_fc1 = nn.Linear(self.obs_dim, obs_hidden_dim)
        self.obs_ln1 = nn.LayerNorm(obs_hidden_dim)

        self.obs_fc2 = nn.Linear(obs_hidden_dim, obs_hidden_dim)
        self.obs_ln2 = nn.LayerNorm(obs_hidden_dim)

        # =========================================================
        # 3. 风险门控分支
        #    输出 risk_gate，范围 0~1
        #    risk_gate 越大，说明障碍物风险特征越应该影响动作选择
        # =========================================================
        self.risk_gate_fc1 = nn.Linear(obs_hidden_dim, hidden_dim // 4)
        self.risk_gate_ln1 = nn.LayerNorm(hidden_dim // 4)
        self.risk_gate_head = nn.Linear(hidden_dim // 4, 1)

        # =========================================================
        # 4. 目标-障碍物交互映射
        #    把 obs_feat 投影到 goal_feat 同维度，用于 element-wise interaction
        # =========================================================
        self.obs_to_goal = nn.Linear(obs_hidden_dim, goal_hidden_dim)

        # =========================================================
        # 5. 融合动作头
        #
        # fusion = [
        #     goal_feat,
        #     obs_feat,
        #     risk_gate * obs_feat,
        #     goal_feat * projected_obs_feat
        # ]
        # =========================================================
        fusion_dim = (
            goal_hidden_dim +
            obs_hidden_dim +
            obs_hidden_dim +
            goal_hidden_dim
        )

        self.fusion_fc1 = nn.Linear(fusion_dim, hidden_dim)
        self.fusion_ln1 = nn.LayerNorm(hidden_dim)

        self.fusion_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fusion_ln2 = nn.LayerNorm(hidden_dim // 2)

        self.action_head = nn.Linear(hidden_dim // 2, action_dim)

        # =========================================================
        # 6. 初始化
        # =========================================================
        orthogonal_init(self.goal_fc1, gain=math.sqrt(2))
        orthogonal_init(self.goal_fc2, gain=math.sqrt(2))

        orthogonal_init(self.obs_fc1, gain=math.sqrt(2))
        orthogonal_init(self.obs_fc2, gain=math.sqrt(2))

        orthogonal_init(self.risk_gate_fc1, gain=math.sqrt(2))

        # gate 初始略偏低，避免一开始过度依赖障碍物分支
        # sigmoid(-1.0) ≈ 0.269
        orthogonal_init(self.risk_gate_head, gain=0.01, bias_const=-1.0)

        orthogonal_init(self.obs_to_goal, gain=math.sqrt(2))

        orthogonal_init(self.fusion_fc1, gain=math.sqrt(2))
        orthogonal_init(self.fusion_fc2, gain=math.sqrt(2))

        # PPO actor 输出层小初始化，避免初始动作分布过早塌缩
        orthogonal_init(self.action_head, gain=0.01)

    def forward(self, x):
        # x shape: [batch, state_dim]

        # =========================================================
        # 1. 拆分状态
        # =========================================================
        goal_state = x[:, :self.base_dim]
        obs_state = x[:, self.base_dim:]

        # =========================================================
        # 2. 目标/机器人特征
        # =========================================================
        goal_feat = torch.tanh(self.goal_ln1(self.goal_fc1(goal_state)))
        goal_feat = torch.tanh(self.goal_ln2(self.goal_fc2(goal_feat)))

        # =========================================================
        # 3. 障碍物/风险特征
        # =========================================================
        obs_feat = torch.tanh(self.obs_ln1(self.obs_fc1(obs_state)))
        obs_feat = torch.tanh(self.obs_ln2(self.obs_fc2(obs_feat)))

        # =========================================================
        # 4. 风险门控
        # =========================================================
        gate_feat = torch.tanh(self.risk_gate_ln1(self.risk_gate_fc1(obs_feat)))
        risk_gate = torch.sigmoid(self.risk_gate_head(gate_feat))
        # risk_gate shape: [batch, 1]

        # =========================================================
        # 5. 目标-障碍物交互项
        # =========================================================
        obs_projected = torch.tanh(self.obs_to_goal(obs_feat))
        interaction_feat = goal_feat * obs_projected

        # =========================================================
        # 6. 门控障碍物特征
        # =========================================================
        gated_obs_feat = risk_gate * obs_feat

        # =========================================================
        # 7. 融合
        # =========================================================
        fusion_feat = torch.cat(
            [
                goal_feat,
                obs_feat,
                gated_obs_feat,
                interaction_feat
            ],
            dim=-1
        )

        fusion_feat = torch.tanh(self.fusion_ln1(self.fusion_fc1(fusion_feat)))
        fusion_feat = torch.tanh(self.fusion_ln2(self.fusion_fc2(fusion_feat)))

        logits = self.action_head(fusion_feat)

        # 防止 logits 过大导致动作分布直接塌缩
        logits = torch.clamp(logits, -10, 10)

        return logits


class ValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()

        # 第一层 critic 特征提取
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        # 第二层 critic 特征提取
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        # value 输出层：输出一个标量 V(s)
        self.value_head = nn.Linear(hidden_dim, 1)

        # ===== PPO 常用稳定初始化 =====
        orthogonal_init(self.fc1, gain=math.sqrt(2))
        orthogonal_init(self.fc2, gain=math.sqrt(2))

        # critic 输出层不要用 0.01，要允许 value 有正常尺度
        orthogonal_init(self.value_head, gain=1.0)

    def forward(self, x):
        x = torch.tanh(self.ln1(self.fc1(x)))
        x = torch.tanh(self.ln2(self.fc2(x)))
        value = self.value_head(x)
        return value


class PPO:
    def __init__(
            self,
            state_dim,
            hidden_dim,
            action_dim,
            actor_lr,
            critic_lr,
            lmbda,
            epochs,
            eps,
            gamma,
            device,
            entropy_coef,

            # ===== 自适应 entropy_coef =====
            adaptive_entropy=True,
            entropy_coef_min=1e-4,
            entropy_coef_max=0.02,
            target_entropy_ratio=0.40,
            entropy_adapt_lr=0.02
    ):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs
        self.eps = eps
        self.device = device
        self.entropy_coef = entropy_coef
        # ===== 自适应 entropy_coef 相关参数 =====
        self.adaptive_entropy = adaptive_entropy
        self.entropy_coef_min = entropy_coef_min
        self.entropy_coef_max = entropy_coef_max
        self.target_entropy_ratio = target_entropy_ratio
        self.entropy_adapt_lr = entropy_adapt_lr

        # 离散动作空间最大熵：log(action_dim)
        self.max_entropy = math.log(action_dim)

        # 目标熵
        self.target_entropy = self.target_entropy_ratio * self.max_entropy

    def take_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        logits = self.actor(state)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def predict_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        logits = self.actor(state)
        action = torch.argmax(logits, dim=1)
        return action.item()

    def update_entropy_coef(self, current_entropy):
        """
        根据当前策略熵自动调节 entropy_coef。

        如果 current_entropy > target_entropy：
            当前策略太随机，降低 entropy_coef。

        如果 current_entropy < target_entropy：
            当前策略太确定，提高 entropy_coef。
        """
        if not self.adaptive_entropy:
            return

        entropy_error = (current_entropy - self.target_entropy) / max(self.max_entropy, 1e-8)

        # 熵太高：entropy_error > 0，entropy_coef 下降
        # 熵太低：entropy_error < 0，entropy_coef 上升
        new_entropy_coef = self.entropy_coef * math.exp(
            -self.entropy_adapt_lr * entropy_error
        )

        self.entropy_coef = float(np.clip(
            new_entropy_coef,
            self.entropy_coef_min,
            self.entropy_coef_max
        ))

    def update(self, transition_dict):
        states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions'], dtype=torch.long).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)
        episode_ends = torch.tensor(transition_dict['episode_ends'], dtype=torch.float).view(-1, 1).to(self.device)
        old_log_probs = torch.tensor(transition_dict['log_probs'], dtype=torch.float).view(-1, 1).to(self.device)

        with torch.no_grad():
            values = self.critic(states)
            next_values = self.critic(next_states)
            # dones：只处理真实终止，timeout 不切断价值估计
            td_target = rewards + self.gamma * next_values * (1 - dones)

            td_delta = td_target - values

            # episode_ends：处理 episode 边界，防止 GAE 跨 episode 串起来
            advantage = compute_advantage(self.gamma, self.lmbda, td_delta, episode_ends)
            returns = advantage + values
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        # 本轮 PPO 更新开始时的 entropy_coef
        # 在一个 update 内保持不变，update 结束后再调整，用于下一轮 rollout/update
        entropy_coef_before = self.entropy_coef

        actor_loss_list = []
        critic_loss_list = []
        entropy_list = []
        approx_kl_list = []
        clip_fraction_list = []

        for _ in range(self.epochs):
            logits = self.actor(states)
            dist = Categorical(logits=logits)

            new_log_probs = dist.log_prob(actions.squeeze(-1)).view(-1, 1)
            entropy = dist.entropy().mean()

            # log_ratio = log pi_new(a|s) - log pi_old(a|s)
            log_ratio = new_log_probs - old_log_probs
            ratio = torch.exp(log_ratio)

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(self.critic(states), returns)

            # 注意：这里用 entropy_coef_before，保证一个 update 内系数固定
            loss = actor_loss + 0.5 * critic_loss - entropy_coef_before * entropy

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)

            self.actor_optimizer.step()
            self.critic_optimizer.step()

            # ===== PPO诊断指标 =====
            with torch.no_grad():
                # 常用近似 KL：
                # KL(old || new) ≈ E[(ratio - 1) - log_ratio]
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

                # 有多少样本触发了 PPO clip
                clip_fraction = ((ratio - 1.0).abs() > self.eps).float().mean()

            actor_loss_list.append(actor_loss.item())
            critic_loss_list.append(critic_loss.item())
            entropy_list.append(entropy.item())
            approx_kl_list.append(approx_kl.item())
            clip_fraction_list.append(clip_fraction.item())

        mean_actor_loss = float(np.mean(actor_loss_list))
        mean_critic_loss = float(np.mean(critic_loss_list))
        mean_entropy = float(np.mean(entropy_list))
        mean_approx_kl = float(np.mean(approx_kl_list))
        mean_clip_fraction = float(np.mean(clip_fraction_list))

        # ===== update结束后，根据本次平均entropy调节 entropy_coef =====
        self.update_entropy_coef(mean_entropy)

        return {
            "actor_loss": mean_actor_loss,
            "critic_loss": mean_critic_loss,
            "entropy": mean_entropy,
            "approx_kl": mean_approx_kl,
            "clip_fraction": mean_clip_fraction,

            # 调节前后的熵系数都记录下来
            "entropy_coef_before": entropy_coef_before,
            "entropy_coef": self.entropy_coef,

            "target_entropy": self.target_entropy
        }


# def test_ppo_with_15dim_state():
#     """
#     测试 PPO 是否能够正常接收 15 维动态障碍物状态。
#
#     当前测试：
#         不训练 PPO
#         不更新网络
#         不改变 reward
#         不改变 done
#         只测试 actor 前向传播、动作采样和 env.step()
#     """
#     print("===== PPO 15维状态输入测试 =====")
#
#     # 1. 创建环境
#     env = DeltaEnv(
#         up=90,
#         down=-10,
#         episode_max_steps=250,
#         use_state_norm=True,
#         reward_progress_coef=20.0,
#         reward_distance_coef=1.0,
#         reward_step_penalty=0.02,
#         reward_success=50.0,
#         reward_fail=30.0,
#         success_radius=5.0
#     )
#
#     # 2. 创建 PPO agent
#     # 注意：这里 state_dim 必须是 15
#     state_dim = 15
#     action_dim = 26
#     hidden_dim = 1024
#
#     device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
#
#     agent = PPO(
#         state_dim=state_dim,
#         hidden_dim=hidden_dim,
#         action_dim=action_dim,
#         actor_lr=1e-4,
#         critic_lr=5e-4,
#         lmbda=0.95,
#         epochs=3,
#         eps=0.2,
#         gamma=0.95,
#         device=device,
#         entropy_coef=0.01,
#
#         adaptive_entropy=True,
#         entropy_coef_min=1e-4,
#         entropy_coef_max=0.02,
#         target_entropy_ratio=0.40,
#         entropy_adapt_lr=0.02
#     )
#
#     # 3. reset 得到初始状态
#     state = env.reset()
#
#     print(f"reset 后 state_dim = {len(state)}")
#     print(f"state 前6维 base_state = {[round(v, 4) for v in state[:6]]}")
#     print(f"state 后9维 obstacle_state = {[round(v, 4) for v in state[6:]]}")
#
#     if len(state) != state_dim:
#         raise ValueError(
#             f"状态维度不匹配：env 返回 {len(state)} 维，但 PPO 期望 {state_dim} 维"
#         )
#
#     # 4. 连续测试若干步
#     for k in range(1, 11):
#         action, log_prob = agent.take_action(state)
#
#         next_state, reward, done, info = env.step(action)
#
#         print(
#             f"step={k:3d} | "
#             f"action={action:2d} | "
#             f"log_prob={log_prob:8.4f} | "
#             f"state_dim={len(state):2d} | "
#             f"next_state_dim={len(next_state):2d} | "
#             f"reward={reward:8.3f} | "
#             f"done={done} | "
#             f"clearance={info['obstacle_clearance']:8.3f} | "
#             f"danger={info['obstacle_in_danger_zone']}"
#         )
#
#         if len(next_state) != state_dim:
#             raise ValueError(
#                 f"next_state 维度不匹配：env 返回 {len(next_state)} 维，但 PPO 期望 {state_dim} 维"
#             )
#
#         state = next_state
#
#         if done:
#             print("测试中途 done=True，说明触发了成功或越界。")
#             break
#
#     print("PPO 15维状态输入测试通过。")
#
#
# test_obstacle_param_curriculum()
# raise SystemExit


# test_step_info_with_obstacle_risk()
# raise SystemExit
#
#
# test_obstacle_risk_boundary_cases()
# raise SystemExit
#
#
# test_env_obstacle_risk()
# raise SystemExit
#
#
# test_env_agent_obstacle_sync()
# raise SystemExit
#
# test_env_obstacle()
# raise SystemExit
#
# test_agent_start_position_with_obstacle()
# raise SystemExit
#
# test_dynamic_obstacle()
#
# test_ee_velocity_tracking()
# raise SystemExit
#
# test_obstacle_features()
# raise SystemExit
#
#
# test_state_with_obstacle_features()
# raise SystemExit
#
#
# test_ppo_with_15dim_state()
# raise SystemExit



start_time = time.time()

num_episodes = 2000
hidden_dim = 1024
gamma = 0.95
actor_lr = 1e-4
critic_lr = 5e-4
lmbda = 0.95
epochs = 3
eps = 0.2
up = 90
down = -10
episode_max_steps = 250

# =========================
# 实验版本控制：以后主要只改这里
# =========================
pretrained_exp_id = "26"   # 从哪一版加载，例如 "12"
current_exp_id = "27"      # 当前实验保存成哪一版，例如 "13"

# 是否加载上一版模型
load_pretrained = True

# 当前 ppo_main_13.py / ppo_main_14.py 所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# ppo_main_13 / ppo_main_14 和 ppo_main_12 是并列文件夹，所以先回到上一级 PPO 文件夹
project_dir = os.path.abspath(os.path.join(current_dir, ".."))

# 当前实验输出前缀：控制 config、图片、excel、success_record、episode_log、update_log、模型文件名
plot_name_prefix = str(current_exp_id)
excel_file = f"ppo_main_{current_exp_id}.xlsx"

# =========================
# 统一输出目录
# =========================
# 所有非模型文件：config、success_record、图片、episode_log、update_log、return excel
# 都统一保存到当前脚本所在文件夹，避免受 PyCharm / VSCode 工作目录影响。
output_dir = current_dir
os.makedirs(output_dir, exist_ok=True)


def out_path(filename):
    """
    将输出文件名统一转换为当前脚本目录下的绝对路径。
    这样无论从 PyCharm、VSCode、PowerShell 还是终端运行，
    文件都会保存到 ppo_main_xx 文件夹中。
    """
    return os.path.join(output_dir, filename)


# 统一定义所有非模型输出文件路径
config_file = f"{plot_name_prefix}_config.json"
config_path = out_path(config_file)

success_record_file = f"{plot_name_prefix}_success_record.json"
success_record_path = out_path(success_record_file)

episode_log_file = f"{plot_name_prefix}_episode_log.xlsx"
episode_log_path = out_path(episode_log_file)

update_log_file = f"{plot_name_prefix}_update_log.xlsx"
update_log_path = out_path(update_log_file)

excel_path = out_path(excel_file)

raw_return_plot_file = f"{plot_name_prefix}_raw_return.png"
raw_return_plot_path = out_path(raw_return_plot_file)

moving_avg_return_plot_file = f"{plot_name_prefix}_moving_avg_return.png"
moving_avg_return_plot_path = out_path(moving_avg_return_plot_file)

print("当前脚本目录 current_dir：", current_dir)
print("统一输出目录 output_dir：", output_dir)

# =========================
# 模型保存配置
# =========================
save_model = True

# 模型仍然保存到当前脚本文件夹下的 saved_models
# 这样后续 pretrained_exp_id 加载逻辑仍然保持：
# ../ppo_main_14/saved_models/14_checkpoint.pth
model_save_dir = os.path.join(current_dir, "saved_models")

state_dim = 15
action_dim = 26

# 初始熵系数
entropy_coef = 0.01

# ===== 自适应 entropy_coef 超参数 =====
adaptive_entropy = True

# entropy_coef 的上下界，防止它变得过大或过小
entropy_coef_min = 1e-4
entropy_coef_max = 0.02

# 目标熵比例：当前动作空间是26维，最大熵约为 log(26)=3.258
# 0.40 * log(26) ≈ 1.30，比较贴近8号后期稳定策略的熵范围
target_entropy_ratio = 0.40

# 自适应调节速度，先用小一点，避免震荡
entropy_adapt_lr = 0.02


rollout_steps = 2048        # 特定步数再更新
use_state_norm = True         # 是否使用状态归一化
# reward_progress_coef = 20.0  # 距离进展奖励系数
# reward_distance_coef = 1.0  # 当前距离惩罚系数
# reward_step_penalty = 0.02  # 每走一步的惩罚
# reward_success = 50.0  # 到达目标奖励
# reward_fail = 30.0  # 越界/失败惩罚
# success_radius = 5.0  # 成功距离阈值

# =========================
# 奖励函数超参数
# =========================
reward_config = {
    "reward_progress_coef": 20.0,
    "reward_distance_coef": 1.0,
    "reward_step_penalty": 0.02,
    "reward_success": 50.0,
    "reward_fail": 30.0,
    "success_radius": 5.0
}


# =========================
# 随机目标点超参数
# =========================
target_config = {
    "randomize_target": True,
    "target_base_pos": [49.37, -81.39, -345.0],

    # 当前阶段：x/y 大范围随机，z 固定
    "target_x_range": [-100.0, 100.0],
    "target_y_range": [-100.0, 100.0],
    "target_z_fixed": -345.0,

    # 当前阶段不保留原目标点，全部随机
    "target_keep_default_prob": 0.0
}


# =========================
# 动态障碍物超参数
# =========================
obstacle_config = {
    "use_dynamic_obstacle": True,
    "keep_obstacle_state_dim": True,
    "mask_obstacle_features": False,

    "obstacle_base_pos": [25.0, -60.0, -335.0],
    "obstacle_amp": [0.0, 35.0, 0.0],
    "obstacle_period": 80,
    "obstacle_radius": 8.0,
    "obstacle_phase": 0.0,
    "obstacle_dt": 1.0,
    "obstacle_mode": "sin",

    "ee_radius": 5.0,
    "safety_margin": 3.0,

    "obstacle_pos_scale": 100.0,
    "obstacle_vel_scale": 10.0,
    "ttc_max": 50.0,

    # ===== collision：ppo_main_22 小幅增强 =====
    "obstacle_collision_done": True,
    "reward_obstacle_collision": 60.0,

    # ===== near-clearance / TTC 连续安全惩罚：ppo_main_22 小幅增强 =====
    "use_obstacle_near_penalty": True,
    "obstacle_near_clearance": 18.0,
    "obstacle_near_penalty_coef": 1.2,

    "use_ttc_penalty": True,
    "ttc_threshold": 12.0,
    "ttc_penalty_coef": 0.8,

    "obstacle_joint_penalty_coef": 0.8,
    "reward_obstacle_safety_penalty_max": 3.0,

    # ===== ppo_main_22：风险门控势场塑形奖励 =====
    "use_risk_guidance_reward": True,

    "risk_guidance_clearance": 40.0,
    "risk_guidance_ttc": 18.0,
    "risk_guidance_ee_vel_scale": 10.0,

    "reward_obstacle_approach_coef": 1.2,
    "reward_obstacle_escape_coef": 0.15,
    "reward_clearance_recovery_coef": 2.5,
    "reward_risk_progress_relax_coef": 0.7,

    "reward_obstacle_guidance_clip_neg": 2.5,
    "reward_obstacle_guidance_clip_pos": 0.8,

    "randomize_obstacle_phase": True,
    "obstacle_phase_mode": "mixture",
    "fixed_phase": 0.0,
    "fixed_phase_prob": 0.2,
    "hard_phase_prob": 0.3,
    "hard_phase_std": 0.25,

    "randomize_obstacle_params": True,
    "obstacle_param_curriculum_mode": "three_level",

    "obstacle_param_curriculum_config": {
        "easy_prob": 0.15,
        "medium_prob": 0.40,
        "hard_prob": 0.45,

        "easy": {
            "base_pos": [25.0, -60.0, -335.0],
            "amp": [0.0, 35.0, 0.0],
            "period": 80.0,
            "workspace_bounds": {
                "x": [-180.0, 180.0],
                "y": [-180.0, 180.0],
                "z": [-345.0, -271.0]
            },
            "boundary_margin": 2.0
        },

        "medium": {
            "alpha_range": [0.40, 0.78],
            "offset_x_range": [-8.0, 8.0],
            "offset_y_range": [-10.0, 10.0],
            "offset_z_range": [-5.0, 5.0],

            "amp_x_range": [0.0, 4.0],
            "amp_y_range": [28.0, 42.0],
            "amp_z_range": [4.0, 8.0],

            "period_range": [55.0, 85.0],

            "workspace_bounds": {
                "x": [-180.0, 180.0],
                "y": [-180.0, 180.0],
                "z": [-345.0, -271.0]
            },
            "boundary_margin": 2.0
        },

        "hard": {
            "alpha_range": [0.30, 0.82],
            "offset_x_range": [-5.0, 5.0],
            "offset_y_range": [-7.0, 7.0],
            "offset_z_range": [-5.0, 5.0],

            "amp_x_range": [0.0, 6.0],
            "amp_y_range": [35.0, 52.0],
            "amp_z_range": [6.0, 12.0],

            "period_range": [45.0, 75.0],

            "workspace_bounds": {
                "x": [-180.0, 180.0],
                "y": [-180.0, 180.0],
                "z": [-345.0, -271.0]
            },
            "boundary_margin": 2.0
        }
    }
}


def make_debug_env():
    """
    创建测试用 DeltaEnv。

    这样测试函数不直接依赖全局变量的读取顺序，
    只要 make_debug_env 在 reward_config 和 obstacle_config 定义之后调用即可。
    """
    return DeltaEnv(
        up=up,
        down=down,
        episode_max_steps=episode_max_steps,
        use_state_norm=use_state_norm,
        **reward_config,
        **target_config,
        **obstacle_config
    )


# =========================
# 调试开关：只测试动态障碍物，不进入正式训练
# =========================
# run_obstacle_debug_tests = True
#
# if run_obstacle_debug_tests:
#     test_obstacle_velocity_scale(
#         env_factory=make_debug_env,
#         num_tests=200
#     )
#
#     test_obstacle_workspace_safety(
#         env_factory=make_debug_env,
#         num_tests=500
#     )
#
#     raise SystemExit
#
#
# test_random_target_dynamic_obstacle_state()
# raise SystemExit


# =========================
# 预训练模型加载配置
# =========================
pretrained_source = None
pretrained_checkpoint_name = None
pretrained_checkpoint_path = None
pretrained_checkpoint_relpath = None
pretrained_checkpoint_exists = False

if load_pretrained:
    pretrained_source = f"ppo_main_{pretrained_exp_id}"
    pretrained_checkpoint_name = f"{pretrained_exp_id}_checkpoint.pth"

    pretrained_checkpoint_path = os.path.join(
        project_dir,
        pretrained_source,
        "saved_models",
        pretrained_checkpoint_name
    )

    # 保存到 config 里时，同时记录相对路径，方便换电脑后理解实验来源
    pretrained_checkpoint_relpath = os.path.relpath(
        pretrained_checkpoint_path,
        current_dir
    )

    pretrained_checkpoint_exists = os.path.isfile(pretrained_checkpoint_path)

    if not pretrained_checkpoint_exists:
        raise FileNotFoundError(
            f"设置了 load_pretrained=True，但没有找到预训练 checkpoint：\n"
            f"{pretrained_checkpoint_path}\n"
            f"请检查 {pretrained_source}/saved_models/{pretrained_checkpoint_name} 是否存在。"
        )

# 当前阶段只加载网络参数，不加载优化器
# 原因：
#   phase curriculum 改变了训练分布；
#   继续使用旧 optimizer 动量可能不稳定；
#   因此更推荐加载 actor/critic，重置 optimizer。
pretrained_load_actor = True
pretrained_load_critic = True
pretrained_load_optimizer = True


# =========================
# 保存本次训练配置
# =========================
run_config = {
    "num_episodes": num_episodes,
    "hidden_dim": hidden_dim,
    "gamma": gamma,
    "actor_lr": actor_lr,
    "critic_lr": critic_lr,
    "lmbda": lmbda,
    "epochs": epochs,
    "eps": eps,
    "up": up,
    "down": down,
    "episode_max_steps": episode_max_steps,
    "rollout_steps": rollout_steps,
    "entropy_coef": entropy_coef,
    "state_dim": state_dim,
    "action_dim": action_dim,

    "entropy_config": {
        "adaptive_entropy": adaptive_entropy,
        "entropy_coef_init": entropy_coef,
        "entropy_coef_min": entropy_coef_min,
        "entropy_coef_max": entropy_coef_max,
        "target_entropy_ratio": target_entropy_ratio,
        "target_entropy": target_entropy_ratio * math.log(action_dim),
        "entropy_adapt_lr": entropy_adapt_lr
    },

    "plot_name_prefix": plot_name_prefix,
    "excel_file": excel_file,
    "save_model": save_model,

    # ===== 统一输出路径记录 =====
    "output_dir": output_dir,
    "config_path": config_path,
    "success_record_path": success_record_path,
    "episode_log_path": episode_log_path,
    "update_log_path": update_log_path,
    "excel_path": excel_path,
    "raw_return_plot_path": raw_return_plot_path,
    "moving_avg_return_plot_path": moving_avg_return_plot_path,

    "model_save_dir": model_save_dir,

    "experiment_config": {
        "pretrained_exp_id": pretrained_exp_id,
        "current_exp_id": current_exp_id,
        "plot_name_prefix": plot_name_prefix,
        "excel_file": excel_file,
        "output_dir": output_dir
    },

    "pretrained_config": {
        "load_pretrained": load_pretrained,
        "pretrained_exp_id": pretrained_exp_id,
        "pretrained_source": pretrained_source,
        "pretrained_checkpoint_name": pretrained_checkpoint_name,
        "pretrained_checkpoint_path": pretrained_checkpoint_path,
        "pretrained_checkpoint_relpath": pretrained_checkpoint_relpath,
        "pretrained_load_actor": pretrained_load_actor,
        "pretrained_load_critic": pretrained_load_critic,
        "pretrained_load_optimizer": pretrained_load_optimizer,
        "pretrained_checkpoint_exists": pretrained_checkpoint_exists,
        "pretrained_note": (
    f"ppo_main_{current_exp_id} fine-tunes from ppo_main_{pretrained_exp_id} actor only; critic and optimizer are reset."
    if load_pretrained
    else f"ppo_main_{current_exp_id} trains from scratch."
)
    },

    "use_state_norm": use_state_norm,
    "state_norm_type": "angle_center_scale + target_relative_position_by_initial_distance",

    "network_config": {
        "actor_type": "dual_branch_risk_gated_fusion_actor",
        "actor_goal_branch": True,
        "actor_obstacle_branch": True,
        "actor_risk_gate": True,
        "actor_goal_obstacle_interaction": True,
        "actor_fusion_type": "concat_goal_obs_gatedobs_interaction",
        "actor_output_gain": 0.01,

        "critic_type": "2_hidden_layer_layernorm_tanh",
        "critic_use_layernorm": True,
        "critic_output_gain": 1.0
    },


    "reward_config": reward_config,
    "target_config": target_config,
    "obstacle_config": obstacle_config
}

with open(config_path, "w", encoding="utf-8") as f:
    json.dump(run_config, f, ensure_ascii=False, indent=4)

print("本次训练配置已保存为：", config_path)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env = DeltaEnv(
    up=up,
    down=down,
    episode_max_steps=episode_max_steps,
    use_state_norm=use_state_norm,
    **reward_config,
    **target_config,
    **obstacle_config
)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)


agent = PPO(
    state_dim=state_dim,
    hidden_dim=hidden_dim,
    action_dim=action_dim,
    actor_lr=actor_lr,
    critic_lr=critic_lr,
    lmbda=lmbda,
    epochs=epochs,
    eps=eps,
    gamma=gamma,
    device=device,
    entropy_coef=entropy_coef,

    adaptive_entropy=adaptive_entropy,
    entropy_coef_min=entropy_coef_min,
    entropy_coef_max=entropy_coef_max,
    target_entropy_ratio=target_entropy_ratio,
    entropy_adapt_lr=entropy_adapt_lr
)

# =========================
# 加载预训练模型
# =========================
if load_pretrained:
    checkpoint = torch.load(
        pretrained_checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if pretrained_load_actor:
        agent.actor.load_state_dict(checkpoint["actor_state_dict"])

    if pretrained_load_critic:
        agent.critic.load_state_dict(checkpoint["critic_state_dict"])

    if pretrained_load_optimizer:
        agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        agent.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

    print("已加载预训练模型：", pretrained_checkpoint_path)
    print("预训练来源：", pretrained_source)
    print("加载 actor：", pretrained_load_actor)
    print("加载 critic：", pretrained_load_critic)
    print("加载 optimizer：", pretrained_load_optimizer)

    if not pretrained_load_optimizer:
        print("注意：本阶段没有加载 optimizer，使用新的优化器继续训练。")

return_list = []
action_list = []
rollout_dict = make_transition_dict()
rollout_episode_count = 0
rollout_step_count = 0
update_count = 0

# ===== 最高 return 动作序列记录：全局 + 后期 =====
best_return_actions_all = []          # 全部 episode 中 return 最高的动作序列
best_return_all = None                # 全部 episode 中最高 return
best_return_episode_all = None        # 全部 episode 中最高 return 所在 episode
best_return_steps_all = None          # 全部 episode 中最高 return 的步数
best_return_terminal_reason_all = None

best_return_actions_late = []         # 后期 episode 中 return 最高的动作序列
best_return_late = None               # 后期 episode 中最高 return
best_return_episode_late = None       # 后期最高 return 所在 episode
best_return_steps_late = None         # 后期最高 return 的步数
best_return_terminal_reason_late = None

# 后期窗口：默认从训练总轮数的 75% 之后开始记录
late_start_episode = int(num_episodes * 0.75) + 1

update_log_list = []    # 后面每次 PPO 更新后，把这一轮 update 的诊断指标追加进去


def perform_ppo_update(
        agent,
        rollout_dict,
        rollout_episode_count,
        rollout_step_count,
        update_count,
        update_log_list,
        return_list,
        update_reason="regular"
):
    """
    执行一次 PPO 更新，并统一完成：
        1. agent.update(...)
        2. update_count += 1
        3. 打印 PPO 诊断指标
        4. 写入 update_log_list
        5. 清空 rollout_dict 和计数器

    参数说明：
        update_reason:
            "regular"：正常达到 rollout_steps 后更新
            "final_clean"：训练自然结束前补充更新
            "final_interrupted"：手动中断训练前补充更新
    """

    num_rollout_samples = len(rollout_dict["states"])

    # PPO 的 advantage 标准化至少需要 2 个样本。
    # 如果只有 0 或 1 步，强行 update 意义不大，还可能导致 std 不稳定。
    if num_rollout_samples < 2:
        print(
            f"\n剩余 rollout 样本数={num_rollout_samples}，不足 2 步，跳过补充 PPO 更新。"
        )
        return rollout_dict, rollout_episode_count, rollout_step_count, update_count

    update_info = agent.update(rollout_dict)
    update_count += 1

    if update_reason == "regular":
        update_title = "PPO更新一次"
    elif update_reason == "final_clean":
        update_title = "训练结束前补充 PPO 更新一次"
    elif update_reason == "final_interrupted":
        update_title = "手动终止前补充 PPO 更新一次"
    else:
        update_title = f"PPO更新一次[{update_reason}]"

    print(
        f"\n{update_title}："
        f"update={update_count}, "
        f"rollout_episodes={rollout_episode_count}, "
        f"total_episodes={len(return_list)}, "
        f"rollout_steps={rollout_step_count}, "

        f"entropy={update_info['entropy']:.3f}, "
        f"target_entropy={update_info['target_entropy']:.3f}, "
        f"entropy_coef={update_info['entropy_coef']:.6f}, "

        f"approx_kl={update_info['approx_kl']:.5f}, "
        f"clip_fraction={update_info['clip_fraction']:.3f}, "

        f"actor_loss={update_info['actor_loss']:.3f}, "
        f"critic_loss={update_info['critic_loss']:.3f}"
    )

    update_log_list.append({
        "update": update_count,
        "update_reason": update_reason,
        "total_episodes": len(return_list),
        "rollout_episodes": rollout_episode_count,
        "rollout_steps": rollout_step_count,
        "rollout_samples": num_rollout_samples,

        "entropy": update_info["entropy"],
        "target_entropy": update_info["target_entropy"],
        "entropy_coef_before": update_info["entropy_coef_before"],
        "entropy_coef": update_info["entropy_coef"],

        "approx_kl": update_info["approx_kl"],
        "clip_fraction": update_info["clip_fraction"],
        "actor_loss": update_info["actor_loss"],
        "critic_loss": update_info["critic_loss"]
    })

    # 清空本次 rollout 数据，准备下一批
    rollout_dict = make_transition_dict()
    rollout_episode_count = 0
    rollout_step_count = 0

    return rollout_dict, rollout_episode_count, rollout_step_count, update_count


success_list = []              # 每轮是否成功，成功为1，失败为0
final_distance_list = []       # 每轮结束时距离目标多远
success_episode_list = []      # 成功发生在哪些episode
success_action_list = []       # 每次成功对应的动作序列

# ===== 动态障碍物风险日志 =====
min_obstacle_clearance_list = []       # 每个 episode 中最小 clearance
min_obstacle_center_dist_list = []     # 每个 episode 中末端到障碍物中心的最近距离
danger_count_list = []                 # 每个 episode 中进入危险区的步数
danger_list = []                       # 每个 episode 是否进入过危险区，进入为1，否则0
final_obstacle_clearance_list = []     # 每个 episode 最后一步的 clearance

collision_count_list = []              # 每个 episode 中碰撞次数；v1中通常是0或1
collision_list = []                    # 每个 episode 是否发生过碰撞
safe_success_list = []                 # 每个 episode 是否安全成功
terminal_reason_list = []              # 每个 episode 的终止原因
target_x_list = []
target_y_list = []
target_z_list = []
target_offset_xy_from_default_list = []

near_penalty_count_list = []            # 每个 episode 中 near penalty 触发步数
ttc_penalty_count_list = []             # 每个 episode 中 TTC penalty 触发步数
near_penalty_sum_list = []              # 每个 episode 的 near penalty 累计值
ttc_penalty_sum_list = []               # 每个 episode 的 TTC penalty 累计值
safety_penalty_sum_list = []            # 每个 episode 的 near + TTC 累计值
min_obstacle_ttc_list = []              # 每个 episode 中最小 TTC
max_obstacle_closing_speed_list = []    # 每个 episode 中最大 closing speed

# ===== ppo_main_22：risk guidance episode 级日志 =====
risk_guidance_reward_sum_list = []
risk_guidance_raw_sum_list = []

risk_progress_relax_sum_list = []
clearance_recovery_sum_list = []
obstacle_approach_sum_list = []
obstacle_escape_sum_list = []

max_risk_guidance_gate_list = []
mean_risk_guidance_gate_list = []

risk_guidance_active_count_list = []
risk_guidance_active_ratio_list = []

# risk_guidance_reward_sum:
#     每个 episode 中最终加入 reward 的 guidance 总和。
#
# risk_guidance_raw_sum:
#     裁剪前 guidance 原始值总和。
#
# risk_progress_relax_sum:
#     高风险时削弱 progress reward 的累计量，通常应为负。
#
# clearance_recovery_sum:
#     clearance 恢复奖励累计量。
#     如果它长期为正，说明智能体确实在学会恢复安全距离。
#
# obstacle_approach_sum:
#     朝障碍物运动惩罚累计量，通常为负。
#
# obstacle_escape_sum:
#     远离障碍物小奖励累计量，通常为正但不应太大。
#
# max_risk_guidance_gate:
#     每个 episode 中最大风险门控强度。
#
# mean_risk_guidance_gate:
#     每个 episode 中平均风险门控强度。
#
# risk_guidance_active_count:
#     每个 episode 中 risk guidance 激活了多少步。
#
# risk_guidance_active_ratio:
#     risk guidance 激活步数 / episode 总步数。

# ===== 每个 episode 实际采样到的动态障碍物相位 =====
obstacle_phase_list = []

# ===== ppo_main_14：每个 episode 实际采样到的动态障碍物参数 =====
obstacle_curriculum_level_list = []

obstacle_base_x_list = []
obstacle_base_y_list = []
obstacle_base_z_list = []

obstacle_amp_x_list = []
obstacle_amp_y_list = []
obstacle_amp_z_list = []

obstacle_period_list = []
obstacle_radius_list = []

best_success_actions = []
best_success_steps = None
best_success_return = None
first_success_episode = None

training_finished_cleanly = False
training_interrupted = False


try:
    # =========================
    # 更稳健的训练分段逻辑
    # 支持 num_episodes 小于10，也支持不能被10整除
    # =========================
    num_iterations = 10
    episodes_per_iteration = max(1, math.ceil(num_episodes / num_iterations))

    global_episode_counter = 0

    for i in range(num_iterations):
        remaining_episodes = num_episodes - global_episode_counter

        if remaining_episodes <= 0:
            break

        current_iteration_episodes = min(
            episodes_per_iteration,
            remaining_episodes
        )

        with tqdm(
            total=current_iteration_episodes,
            desc='Iteration %d' % i
        ) as pbar:

            for i_episode in range(current_iteration_episodes):
                global_episode = global_episode_counter
                episode_number = global_episode + 1

                episode_steps = 0
                episode_return = 0
                action_list = []

                episode_success = False
                episode_final_distance = None
                episode_final_pos = None

                # ===== 当前 episode 的动态障碍物风险统计 =====
                episode_min_obstacle_clearance = None
                episode_min_obstacle_center_dist = None
                episode_danger_count = 0
                episode_danger = False
                episode_final_obstacle_clearance = None

                episode_collision_count = 0
                episode_collision = False
                episode_safe_success = False
                episode_terminal_reason = "not_terminal"

                episode_near_penalty_count = 0
                episode_ttc_penalty_count = 0
                episode_near_penalty_sum = 0.0
                episode_ttc_penalty_sum = 0.0
                episode_safety_penalty_sum = 0.0
                episode_min_obstacle_ttc = None
                episode_max_obstacle_closing_speed = None

                # ===== ppo_main_22：risk guidance episode 级统计 =====
                episode_risk_guidance_reward_sum = 0.0
                episode_risk_guidance_raw_sum = 0.0

                episode_risk_progress_relax_sum = 0.0
                episode_clearance_recovery_sum = 0.0
                episode_obstacle_approach_sum = 0.0
                episode_obstacle_escape_sum = 0.0

                episode_max_risk_guidance_gate = 0.0
                episode_risk_guidance_gate_sum = 0.0
                episode_risk_guidance_gate_count = 0

                episode_risk_guidance_active_count = 0

                # 当前 episode 实际使用的障碍物相位
                episode_obstacle_phase = None

                # ppo_main_14：当前 episode 实际使用的障碍物参数
                episode_obstacle_curriculum_level = None

                episode_obstacle_base_x = None
                episode_obstacle_base_y = None
                episode_obstacle_base_z = None

                episode_obstacle_amp_x = None
                episode_obstacle_amp_y = None
                episode_obstacle_amp_z = None

                episode_obstacle_period = None
                episode_obstacle_radius = None

                state = env.reset()

                # env.reset() 后，本 episode 的障碍物参数已经采样完成
                episode_obstacle_phase = env.current_obstacle_phase
                episode_obstacle_curriculum_level = env.current_obstacle_curriculum_level

                if env.current_obstacle_base_pos is not None:
                    episode_obstacle_base_x = float(env.current_obstacle_base_pos[0])
                    episode_obstacle_base_y = float(env.current_obstacle_base_pos[1])
                    episode_obstacle_base_z = float(env.current_obstacle_base_pos[2])

                if env.current_obstacle_amp is not None:
                    episode_obstacle_amp_x = float(env.current_obstacle_amp[0])
                    episode_obstacle_amp_y = float(env.current_obstacle_amp[1])
                    episode_obstacle_amp_z = float(env.current_obstacle_amp[2])

                episode_obstacle_period = env.current_obstacle_period
                episode_obstacle_radius = env.current_obstacle_radius

                done = False

                while not done:
                    episode_steps += 1

                    action, log_prob = agent.take_action(state)
                    next_state, reward, env_done, info = env.step(action)

                    if "obstacle_phase" in info:
                        episode_obstacle_phase = info["obstacle_phase"]

                    # 训练期截断：不是环境真正成功/失败，只是防止随机策略走太久
                    # env_done：环境真的终止，比如成功或越界
                    # timeout：只是步数到了，被训练循环截断
                    # done：最终是否结束本轮
                    timeout = episode_steps >= episode_max_steps
                    done = env_done or timeout

                    # 训练用的真实终止标志：
                    # 只有成功或越界这种 env_done 才是真正 terminal
                    done_for_train = env_done

                    # episode 边界：
                    # env_done 或 timeout 都会结束当前 episode
                    episode_end = done

                    if info.get("safe_success", False):
                        episode_success = True
                        episode_safe_success = True

                    if info.get("obstacle_collision", False):
                        episode_collision = True
                        episode_collision_count += 1

                    if done:
                        if env_done:
                            episode_terminal_reason = info.get("terminal_reason", "env_done")
                        elif timeout:
                            episode_terminal_reason = "timeout"

                    if info["success"]:
                        episode_success = True

                    episode_final_distance = info["distance"]
                    episode_final_pos = (info["x"], info["y"], info["z"])

                    # ===== 更新当前 episode 的动态障碍物风险统计 =====
                    obstacle_clearance = info.get("obstacle_clearance", None)
                    obstacle_center_dist = info.get("obstacle_center_dist", None)
                    obstacle_in_danger_zone = info.get("obstacle_in_danger_zone", False)

                    reward_obstacle_near = float(info.get("reward_obstacle_near", 0.0))
                    reward_ttc = float(info.get("reward_ttc", 0.0))
                    reward_obstacle_safety_penalty = float(info.get("reward_obstacle_safety_penalty", 0.0))

                    if info.get("obstacle_near_penalty_active", False):
                        episode_near_penalty_count += 1
                    if info.get("obstacle_ttc_penalty_active", False):
                        episode_ttc_penalty_count += 1

                    episode_near_penalty_sum += reward_obstacle_near
                    episode_ttc_penalty_sum += reward_ttc
                    episode_safety_penalty_sum += reward_obstacle_safety_penalty

                    # ===== ppo_main_22：累计 risk guidance reward =====
                    reward_obstacle_guidance = float(
                        info.get("reward_obstacle_guidance", 0.0)
                    )

                    reward_obstacle_guidance_raw = float(
                        info.get("reward_obstacle_guidance_raw", 0.0)
                    )

                    reward_risk_progress_relax = float(
                        info.get("reward_risk_progress_relax", 0.0)
                    )

                    reward_clearance_recovery = float(
                        info.get("reward_clearance_recovery", 0.0)
                    )

                    reward_obstacle_approach = float(
                        info.get("reward_obstacle_approach", 0.0)
                    )

                    reward_obstacle_escape = float(
                        info.get("reward_obstacle_escape", 0.0)
                    )

                    risk_guidance_gate = float(
                        info.get("risk_guidance_gate", 0.0)
                    )

                    episode_risk_guidance_reward_sum += reward_obstacle_guidance
                    episode_risk_guidance_raw_sum += reward_obstacle_guidance_raw

                    episode_risk_progress_relax_sum += reward_risk_progress_relax
                    episode_clearance_recovery_sum += reward_clearance_recovery
                    episode_obstacle_approach_sum += reward_obstacle_approach
                    episode_obstacle_escape_sum += reward_obstacle_escape

                    episode_max_risk_guidance_gate = max(
                        episode_max_risk_guidance_gate,
                        risk_guidance_gate
                    )

                    episode_risk_guidance_gate_sum += risk_guidance_gate
                    episode_risk_guidance_gate_count += 1

                    if info.get("risk_guidance_active", False):
                        episode_risk_guidance_active_count += 1

                    obstacle_ttc = info.get("obstacle_ttc", None)
                    if obstacle_ttc is not None:
                        if episode_min_obstacle_ttc is None:
                            episode_min_obstacle_ttc = obstacle_ttc
                        else:
                            episode_min_obstacle_ttc = min(episode_min_obstacle_ttc, obstacle_ttc)

                    obstacle_closing_speed = info.get("obstacle_closing_speed", None)
                    if obstacle_closing_speed is not None:
                        if episode_max_obstacle_closing_speed is None:
                            episode_max_obstacle_closing_speed = obstacle_closing_speed
                        else:
                            episode_max_obstacle_closing_speed = max(
                                episode_max_obstacle_closing_speed,
                                obstacle_closing_speed
                            )

                    if obstacle_clearance is not None:
                        episode_final_obstacle_clearance = obstacle_clearance

                        if episode_min_obstacle_clearance is None:
                            episode_min_obstacle_clearance = obstacle_clearance
                        else:
                            episode_min_obstacle_clearance = min(
                                episode_min_obstacle_clearance,
                                obstacle_clearance
                            )

                    if obstacle_center_dist is not None:
                        if episode_min_obstacle_center_dist is None:
                            episode_min_obstacle_center_dist = obstacle_center_dist
                        else:
                            episode_min_obstacle_center_dist = min(
                                episode_min_obstacle_center_dist,
                                obstacle_center_dist
                            )

                    if obstacle_in_danger_zone:
                        episode_danger = True
                        episode_danger_count += 1

                    rollout_dict['states'].append(state)
                    rollout_dict['actions'].append(action)
                    rollout_dict['next_states'].append(next_state)
                    rollout_dict['rewards'].append(reward)

                    # 注意：这里不要再存 done
                    # dones 只表示环境真实终止，不包括 timeout
                    rollout_dict['dones'].append(done_for_train)

                    # episode_ends 表示这一轮是否结束，包括 timeout
                    rollout_dict['episode_ends'].append(episode_end)

                    rollout_dict['log_probs'].append(log_prob)

                    state = next_state
                    action_list.append(action)
                    episode_return += reward
                    rollout_step_count += 1

                # # 收集特定数量episode再更新
                return_list.append(episode_return)

                # =========================
                # 记录全局最高 return 的动作序列
                # =========================

                if best_return_all is None or episode_return > best_return_all:
                    best_return_all = episode_return
                    best_return_actions_all = action_list.copy()
                    best_return_episode_all = episode_number
                    best_return_steps_all = episode_steps
                    best_return_terminal_reason_all = episode_terminal_reason

                # =========================
                # 每个 episode 结束后更新成功记录
                # =========================
                success_value = 1 if episode_success else 0
                success_list.append(success_value)
                final_distance_list.append(episode_final_distance)

                danger_value = 1 if episode_danger else 0

                min_obstacle_clearance_list.append(episode_min_obstacle_clearance)
                min_obstacle_center_dist_list.append(episode_min_obstacle_center_dist)
                danger_count_list.append(episode_danger_count)
                danger_list.append(danger_value)
                final_obstacle_clearance_list.append(episode_final_obstacle_clearance)

                collision_value = 1 if episode_collision else 0
                safe_success_value = 1 if episode_safe_success else 0

                collision_count_list.append(episode_collision_count)
                collision_list.append(collision_value)
                safe_success_list.append(safe_success_value)
                terminal_reason_list.append(episode_terminal_reason)

                target_x_list.append(info.get("target_x", None))
                target_y_list.append(info.get("target_y", None))
                target_z_list.append(info.get("target_z", None))
                target_offset_xy_from_default_list.append(
                    info.get("target_offset_xy_from_default", None)
                )

                near_penalty_count_list.append(episode_near_penalty_count)
                ttc_penalty_count_list.append(episode_ttc_penalty_count)
                near_penalty_sum_list.append(float(episode_near_penalty_sum))
                ttc_penalty_sum_list.append(float(episode_ttc_penalty_sum))
                safety_penalty_sum_list.append(float(episode_safety_penalty_sum))
                min_obstacle_ttc_list.append(episode_min_obstacle_ttc)
                max_obstacle_closing_speed_list.append(episode_max_obstacle_closing_speed)

                # ===== ppo_main_22：risk guidance episode 级日志 append =====
                risk_guidance_reward_sum_list.append(
                    float(episode_risk_guidance_reward_sum)
                )

                risk_guidance_raw_sum_list.append(
                    float(episode_risk_guidance_raw_sum)
                )

                risk_progress_relax_sum_list.append(
                    float(episode_risk_progress_relax_sum)
                )

                clearance_recovery_sum_list.append(
                    float(episode_clearance_recovery_sum)
                )

                obstacle_approach_sum_list.append(
                    float(episode_obstacle_approach_sum)
                )

                obstacle_escape_sum_list.append(
                    float(episode_obstacle_escape_sum)
                )

                max_risk_guidance_gate_list.append(
                    float(episode_max_risk_guidance_gate)
                )

                if episode_risk_guidance_gate_count > 0:
                    episode_mean_risk_guidance_gate = (
                            episode_risk_guidance_gate_sum /
                            episode_risk_guidance_gate_count
                    )
                else:
                    episode_mean_risk_guidance_gate = 0.0

                mean_risk_guidance_gate_list.append(
                    float(episode_mean_risk_guidance_gate)
                )

                risk_guidance_active_count_list.append(
                    int(episode_risk_guidance_active_count)
                )

                risk_guidance_active_ratio_list.append(
                    float(
                        episode_risk_guidance_active_count /
                        max(episode_steps, 1)
                    )
                )

                # 记录本 episode 的障碍物初始相位
                obstacle_phase_list.append(episode_obstacle_phase)

                # ppo_main_14：记录本 episode 的障碍物参数
                obstacle_curriculum_level_list.append(episode_obstacle_curriculum_level)

                obstacle_base_x_list.append(episode_obstacle_base_x)
                obstacle_base_y_list.append(episode_obstacle_base_y)
                obstacle_base_z_list.append(episode_obstacle_base_z)

                obstacle_amp_x_list.append(episode_obstacle_amp_x)
                obstacle_amp_y_list.append(episode_obstacle_amp_y)
                obstacle_amp_z_list.append(episode_obstacle_amp_z)

                obstacle_period_list.append(episode_obstacle_period)
                obstacle_radius_list.append(episode_obstacle_radius)

                if episode_success:
                    success_episode_list.append(episode_number)
                    success_action_list.append(action_list.copy())

                    if first_success_episode is None:
                        first_success_episode = episode_number

                    if best_success_steps is None or episode_steps < best_success_steps:
                        best_success_steps = episode_steps
                        best_success_actions = action_list.copy()
                        best_success_return = episode_return
                #
                rollout_episode_count += 1
                # rollout_step_count += episode_steps

                # if rollout_episode_count >= rollout_episodes:
                #     # 每更新一次打印出内容
                #     update_info = agent.update(rollout_dict)
                if rollout_step_count >= rollout_steps:
                    rollout_dict, rollout_episode_count, rollout_step_count, update_count = perform_ppo_update(
                        agent=agent,
                        rollout_dict=rollout_dict,
                        rollout_episode_count=rollout_episode_count,
                        rollout_step_count=rollout_step_count,
                        update_count=update_count,
                        update_log_list=update_log_list,
                        return_list=return_list,
                        update_reason="regular"
                    )


                # =========================
                # 记录后期最高 return 的动作序列
                # 后期定义：episode_number >= late_start_episode
                # =========================
                if episode_number >= late_start_episode:
                    if best_return_late is None or episode_return > best_return_late:
                        best_return_late = episode_return
                        best_return_actions_late = action_list.copy()
                        best_return_episode_late = episode_number
                        best_return_steps_late = episode_steps
                        best_return_terminal_reason_late = episode_terminal_reason


                # if (i_episode + 1) % 10 == 0:
                recent_success_rate = np.mean(success_list[-10:]) if len(success_list) >= 1 else 0.0
                recent_safe_success_rate = np.mean(safe_success_list[-10:]) if len(safe_success_list) >= 1 else 0.0
                recent_collision_rate = np.mean(collision_list[-10:]) if len(collision_list) >= 1 else 0.0
                recent_danger_rate = np.mean(danger_list[-10:]) if len(danger_list) >= 1 else 0.0

                recent_clearance_values = [
                    v for v in min_obstacle_clearance_list[-10:]
                    if v is not None
                ]

                recent_min_clearance = (
                    float(np.mean(recent_clearance_values))
                    if len(recent_clearance_values) > 0
                    else float("nan")
                )

                # 最近 10 个 episode 的平均安全惩罚
                recent_safety_penalty = (
                    float(np.mean(safety_penalty_sum_list[-10:]))
                    if len(safety_penalty_sum_list) > 0
                    else 0.0
                )

                pbar.set_postfix({
                    'episode': '%d' % episode_number,
                    'return': '%.3f' % np.mean(return_list[-10:]),
                    'safe_success_10': '%.2f' % recent_safe_success_rate,
                    'collision_10': '%.2f' % recent_collision_rate,
                    'danger_rate_10': '%.2f' % recent_danger_rate,
                    'avg_min_clear_10': '%.2f' % recent_min_clearance,
                    'safety_pen_10': '%.2f' % recent_safety_penalty,
                    'obs_level': episode_obstacle_curriculum_level,
                    'terminal': episode_terminal_reason,
                    'ep_steps': episode_steps
                })
                pbar.update(1)
                global_episode_counter += 1

        # 没凑够rollout_episode数据更新一次避免浪费
        # if len(rollout_dict['states']) > 0:
        #     agent.update(rollout_dict)
        #     print(
        #         f"\n训练结束前补充更新一次："
        #         f"rollout_episodes={rollout_episode_count}, "
        #         f"rollout_steps={rollout_step_count}"
        #     )

    # 能走到这里，说明训练自然完成，没有 Ctrl+C
    training_finished_cleanly = True

except KeyboardInterrupt:
    training_interrupted = True
    print("\n检测到你主动终止训练，正在保存当前 PPO 结果...")

finally:
    # =========================
    # 训练结束/手动终止前，补充更新剩余 rollout
    # =========================
    if training_finished_cleanly or training_interrupted:
        if len(rollout_dict["states"]) > 0:
            final_update_reason = (
                "final_clean"
                if training_finished_cleanly
                else "final_interrupted"
            )

            try:
                rollout_dict, rollout_episode_count, rollout_step_count, update_count = perform_ppo_update(
                    agent=agent,
                    rollout_dict=rollout_dict,
                    rollout_episode_count=rollout_episode_count,
                    rollout_step_count=rollout_step_count,
                    update_count=update_count,
                    update_log_list=update_log_list,
                    return_list=return_list,
                    update_reason=final_update_reason
                )
            except Exception as e:
                print("\n补充 PPO 更新时出现异常，为避免丢失训练记录，将继续保存已有结果。")
                print("补充更新异常信息：", repr(e))
        else:
            print("\n训练结束时没有剩余 rollout 数据，不需要补充 PPO 更新。")
    else:
        print("\n训练不是自然结束或手动终止，跳过补充 PPO 更新，优先保留报错现场。")

    print("奖励列表：", return_list)
    total_success = sum(success_list)
    success_rate = total_success / len(success_list) if len(success_list) > 0 else 0.0

    print("全局最高return所在episode：", best_return_episode_all)
    print("全局最高return：", best_return_all)
    print("全局最高return步数：", best_return_steps_all)
    print("全局最高return终止原因：", best_return_terminal_reason_all)
    print("全局最高return动作序列：", best_return_actions_all)

    print("后期最高return所在episode：", best_return_episode_late)
    print("后期最高return：", best_return_late)
    print("后期最高return步数：", best_return_steps_late)
    print("后期最高return终止原因：", best_return_terminal_reason_late)
    print("后期最高return动作序列：", best_return_actions_late)

    print("成功次数：", total_success)
    print("成功率：", success_rate)
    print("第一次成功episode：", first_success_episode)
    print("最短成功步数：", best_success_steps)
    print("最短成功动作序列：", best_success_actions)
    print("最短成功轨迹奖励：", best_success_return)

    total_danger_episodes = int(sum(danger_list)) if len(danger_list) > 0 else 0
    danger_rate = (
        total_danger_episodes / len(danger_list)
        if len(danger_list) > 0
        else 0.0
    )

    valid_min_clearance_values = [
        v for v in min_obstacle_clearance_list
        if v is not None
    ]

    overall_min_obstacle_clearance = (
        float(np.min(valid_min_clearance_values))
        if len(valid_min_clearance_values) > 0
        else None
    )

    total_collision_episodes = int(sum(collision_list)) if len(collision_list) > 0 else 0
    collision_rate = (
        total_collision_episodes / len(collision_list)
        if len(collision_list) > 0
        else 0.0
    )

    total_safe_success = int(sum(safe_success_list)) if len(safe_success_list) > 0 else 0
    safe_success_rate = (
        total_safe_success / len(safe_success_list)
        if len(safe_success_list) > 0
        else 0.0
    )

    print("安全成功次数：", total_safe_success)
    print("安全成功率：", safe_success_rate)
    print("碰撞episode数：", total_collision_episodes)
    print("碰撞率：", collision_rate)

    # =========================
    # 保存当前模型参数
    # 注意：这里位于 final PPO update 之后，因此保存的是最终模型
    # =========================
    actor_model_path = None
    critic_model_path = None
    checkpoint_path = None

    if save_model and len(return_list) > 0:
        os.makedirs(model_save_dir, exist_ok=True)

        actor_model_path = os.path.join(
            model_save_dir,
            f"{plot_name_prefix}_actor.pth"
        )

        critic_model_path = os.path.join(
            model_save_dir,
            f"{plot_name_prefix}_critic.pth"
        )

        checkpoint_path = os.path.join(
            model_save_dir,
            f"{plot_name_prefix}_checkpoint.pth"
        )

        # 1. 单独保存 actor：evaluation 主要用这个
        torch.save(agent.actor.state_dict(), actor_model_path)

        # 2. 单独保存 critic：后续继续训练、分析 value 时会用到
        torch.save(agent.critic.state_dict(), critic_model_path)

        # 3. 保存完整 checkpoint：后续如果想继续训练，更推荐用这个
        torch.save({
            "actor_state_dict": agent.actor.state_dict(),
            "critic_state_dict": agent.critic.state_dict(),
            "actor_optimizer_state_dict": agent.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": agent.critic_optimizer.state_dict(),

            "run_config": run_config,
            "update_count": update_count,
            "total_episodes": len(return_list),

            "return_list": return_list,
            "success_list": success_list,
            "safe_success_list": safe_success_list,
            "collision_list": collision_list,
            "danger_list": danger_list,

            "obstacle_curriculum_level_list": obstacle_curriculum_level_list,
            "obstacle_phase_list": obstacle_phase_list,
            "obstacle_base_x_list": obstacle_base_x_list,
            "obstacle_base_y_list": obstacle_base_y_list,
            "obstacle_base_z_list": obstacle_base_z_list,
            "obstacle_amp_y_list": obstacle_amp_y_list,
            "obstacle_period_list": obstacle_period_list
        }, checkpoint_path)

        print("Actor模型已保存为：", actor_model_path)
        print("Critic模型已保存为：", critic_model_path)
        print("完整checkpoint已保存为：", checkpoint_path)

    success_record = {
        "experiment_config": {
            "pretrained_exp_id": pretrained_exp_id,
            "current_exp_id": current_exp_id,
            "plot_name_prefix": plot_name_prefix,
            "excel_file": excel_file,
            "output_dir": output_dir,
            "config_path": config_path,
            "success_record_path": success_record_path,
            "episode_log_path": episode_log_path,
            "update_log_path": update_log_path,
            "excel_path": excel_path
        },

        "total_episodes": len(return_list),
        "total_success": int(sum(success_list)),
        "success_rate": float(sum(success_list) / len(success_list)) if len(success_list) > 0 else 0.0,
        "first_success_episode": first_success_episode,
        "success_episode_list": success_episode_list,
        "best_success_steps": best_success_steps,
        "best_success_return": best_success_return,
        "best_success_actions": best_success_actions,

        # ===== 动态障碍物风险统计 =====
        "total_danger_episodes": total_danger_episodes,
        "danger_rate": float(danger_rate),
        "overall_min_obstacle_clearance": overall_min_obstacle_clearance,

        "total_safe_success": total_safe_success,
        "safe_success_rate": float(safe_success_rate),
        "total_collision_episodes": total_collision_episodes,
        "collision_rate": float(collision_rate),
        "collision_count_total": int(sum(collision_count_list)) if len(collision_count_list) > 0 else 0,

        # ===== near-clearance / TTC penalty 统计 =====
        "near_penalty_count_total": int(sum(near_penalty_count_list)) if len(near_penalty_count_list) > 0 else 0,
        "ttc_penalty_count_total": int(sum(ttc_penalty_count_list)) if len(ttc_penalty_count_list) > 0 else 0,
        "near_penalty_sum_total": float(sum(near_penalty_sum_list)) if len(near_penalty_sum_list) > 0 else 0.0,
        "ttc_penalty_sum_total": float(sum(ttc_penalty_sum_list)) if len(ttc_penalty_sum_list) > 0 else 0.0,
        "safety_penalty_sum_total": float(sum(safety_penalty_sum_list)) if len(safety_penalty_sum_list) > 0 else 0.0,

        # ===== ppo_main_22：risk guidance reward 统计 =====
        "risk_guidance_reward_sum_total": (
            float(sum(risk_guidance_reward_sum_list))
            if len(risk_guidance_reward_sum_list) > 0 else 0.0
        ),

        "risk_guidance_raw_sum_total": (
            float(sum(risk_guidance_raw_sum_list))
            if len(risk_guidance_raw_sum_list) > 0 else 0.0
        ),

        "risk_progress_relax_sum_total": (
            float(sum(risk_progress_relax_sum_list))
            if len(risk_progress_relax_sum_list) > 0 else 0.0
        ),

        "clearance_recovery_sum_total": (
            float(sum(clearance_recovery_sum_list))
            if len(clearance_recovery_sum_list) > 0 else 0.0
        ),

        "obstacle_approach_sum_total": (
            float(sum(obstacle_approach_sum_list))
            if len(obstacle_approach_sum_list) > 0 else 0.0
        ),

        "obstacle_escape_sum_total": (
            float(sum(obstacle_escape_sum_list))
            if len(obstacle_escape_sum_list) > 0 else 0.0
        ),

        "risk_guidance_active_count_total": (
            int(sum(risk_guidance_active_count_list))
            if len(risk_guidance_active_count_list) > 0 else 0
        ),

        "risk_guidance_active_ratio_mean": (
            float(np.mean(risk_guidance_active_ratio_list))
            if len(risk_guidance_active_ratio_list) > 0 else 0.0
        ),

        "max_risk_guidance_gate_overall": (
            float(np.max(max_risk_guidance_gate_list))
            if len(max_risk_guidance_gate_list) > 0 else 0.0
        ),

        "mean_risk_guidance_gate_over_episodes": (
            float(np.mean(mean_risk_guidance_gate_list))
            if len(mean_risk_guidance_gate_list) > 0 else 0.0
        ),

        # ===== 最高 return 记录 =====
        "best_return_episode_all": best_return_episode_all,
        "best_return_all": best_return_all,
        "best_return_steps_all": best_return_steps_all,
        "best_return_terminal_reason_all": best_return_terminal_reason_all,
        "best_return_actions_all": best_return_actions_all,

        "best_return_episode_late": best_return_episode_late,
        "best_return_late": best_return_late,
        "best_return_steps_late": best_return_steps_late,
        "best_return_terminal_reason_late": best_return_terminal_reason_late,
        "best_return_actions_late": best_return_actions_late,

        # ===== PPO更新统计 =====
        "total_updates": update_count,
        "last_update_reason": (
            update_log_list[-1]["update_reason"]
            if len(update_log_list) > 0
            else None
        ),
        "last_update_total_episodes": (
            update_log_list[-1]["total_episodes"]
            if len(update_log_list) > 0
            else None
        ),
        "last_update_rollout_steps": (
            update_log_list[-1]["rollout_steps"]
            if len(update_log_list) > 0
            else None
        ),

        # ===== 模型保存路径 =====
        "actor_model_path": actor_model_path,
        "critic_model_path": critic_model_path,
        "checkpoint_path": checkpoint_path,

        # ===== 预训练加载信息 =====
        "pretrained_config": {
            "load_pretrained": load_pretrained,
            "pretrained_exp_id": pretrained_exp_id,
            "pretrained_source": pretrained_source,
            "pretrained_checkpoint_name": pretrained_checkpoint_name,
            "pretrained_checkpoint_path": pretrained_checkpoint_path,
            "pretrained_checkpoint_relpath": pretrained_checkpoint_relpath,
            "pretrained_load_actor": pretrained_load_actor,
            "pretrained_load_critic": pretrained_load_critic,
            "pretrained_load_optimizer": pretrained_load_optimizer,
            "pretrained_checkpoint_exists": pretrained_checkpoint_exists
        }
    }

    with open(success_record_path, "w", encoding="utf-8") as f:
        json.dump(success_record, f, ensure_ascii=False, indent=4)

    print("成功记录已保存为：", success_record_path)

    end_time = time.time()
    execution_time = end_time - start_time
    print("代码执行时间：", execution_time, "秒")
    print("当前已完成 episode 数：", len(return_list))

    training_result_paths = save_training_results(
        return_list=return_list,
        plot_name_prefix=plot_name_prefix,
        excel_file=excel_file,
        output_dir=output_dir
    )

    episode_log_df = pd.DataFrame({
        "episode": list(range(1, len(return_list) + 1)),
        "return": return_list,
        "success": success_list,
        "final_distance": final_distance_list,

        # ===== 随机目标点日志 =====
        "target_x": target_x_list,
        "target_y": target_y_list,
        "target_z": target_z_list,
        "target_offset_xy_from_default": target_offset_xy_from_default_list,

        # ===== 动态障碍物参数日志 =====
        "obstacle_curriculum_level": obstacle_curriculum_level_list,
        "obstacle_phase": obstacle_phase_list,

        "obstacle_base_x": obstacle_base_x_list,
        "obstacle_base_y": obstacle_base_y_list,
        "obstacle_base_z": obstacle_base_z_list,

        "obstacle_amp_x": obstacle_amp_x_list,
        "obstacle_amp_y": obstacle_amp_y_list,
        "obstacle_amp_z": obstacle_amp_z_list,

        "obstacle_period": obstacle_period_list,
        "obstacle_radius": obstacle_radius_list,

        # ===== near-clearance / TTC penalty 日志 =====
        "near_penalty_count": near_penalty_count_list,
        "ttc_penalty_count": ttc_penalty_count_list,
        "near_penalty_sum": near_penalty_sum_list,
        "ttc_penalty_sum": ttc_penalty_sum_list,
        "safety_penalty_sum": safety_penalty_sum_list,
        "min_obstacle_ttc": min_obstacle_ttc_list,
        "max_obstacle_closing_speed": max_obstacle_closing_speed_list,

        # ===== ppo_main_22：risk guidance reward 日志 =====
        "risk_guidance_reward_sum": risk_guidance_reward_sum_list,
        "risk_guidance_raw_sum": risk_guidance_raw_sum_list,

        "risk_progress_relax_sum": risk_progress_relax_sum_list,
        "clearance_recovery_sum": clearance_recovery_sum_list,
        "obstacle_approach_sum": obstacle_approach_sum_list,
        "obstacle_escape_sum": obstacle_escape_sum_list,

        "max_risk_guidance_gate": max_risk_guidance_gate_list,
        "mean_risk_guidance_gate": mean_risk_guidance_gate_list,

        "risk_guidance_active_count": risk_guidance_active_count_list,
        "risk_guidance_active_ratio": risk_guidance_active_ratio_list,

        # ===== 动态障碍物风险日志 =====
        "min_obstacle_clearance": min_obstacle_clearance_list,
        "min_obstacle_center_dist": min_obstacle_center_dist_list,
        "danger_count": danger_count_list,
        "danger": danger_list,
        "final_obstacle_clearance": final_obstacle_clearance_list,

        "collision_count": collision_count_list,
        "collision": collision_list,
        "safe_success": safe_success_list,
        "terminal_reason": terminal_reason_list
    })

    episode_log_df.to_excel(episode_log_path, index=False)
    print("每轮训练记录已保存为：", episode_log_path)

    # =========================
    # 保存每次 PPO 更新的诊断日志
    # =========================
    if len(update_log_list) > 0:
        pd.DataFrame(update_log_list).to_excel(update_log_path, index=False)
        print("PPO更新日志已保存为：", update_log_path)


