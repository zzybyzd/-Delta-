# HRL-8（PT-HRL v2，M1+M2）
#   在 HRL-7 基础上加入已核查的 PT-HRL v2 预测器、五选项、规则老师、
#   51 维高层观测、动作屏蔽和 HRLRunnerV2。旧版 HRLRunner 保留兼容。

# HRL-7（让高层真正起作用）
#   依据：test1 中“只用低层、一律直达”与完整分层模型成功率完全相同（0.990 vs 0.990），
#         剩下的失败几乎都是 guard 场景里末端在终点附近来回试探、被扫过的障碍物撞上，高层从未出手；
#         第 5 次训练的高层熵系数在前 70 次更新里从 0.01 掉到 0.0004（熵系数“先掉光”），熵塌到 0.1
#   1. 冻结低层：低层直接用 5_hrl_best.pth 的低层（SETTINGS['low_from_hrl_exp_id'] 可以填文件名），
#      TRAIN_CONFIG['train_low'] = False，只训练高层，消除两层同时变化带来的不稳定
#   2. 高层熵：熵系数下限提到 0.01（不再先掉光）、上限 0.1、调节速度 1.0；
#      目标熵从 0.5×ln10 线性降到 0.2×ln10（前期多探索、后期收敛）；
#      高层学习率 1e-4 → 3e-4、每次更新 4 → 8 轮（第 5 次训练每次更新 KL 只有约 1e-4，几乎不动）
#   3. 障碍物：新增 guard_hold（障碍物在终点上方慢速来回、长时间压住终点，
#      需要先退开等待或从侧面切入；用脚本策略验算过可解）；
#      训练时 guard 和 guard_hold 共占 55%（TRAIN_CONFIG['train_level_probs']），
#      obstacle_config 里的标准 5 级混合不变，测试结果可以和 test1 直接比较
#   4. 实验编号 6
#   5. 测试模式加了预设（TEST_SETTINGS['preset']）：before_train（训练前看冻结低层在 guard/guard_hold 的成功率）、
#      after_train_standard（训练后，标准混合，场景与 test1 相同）、after_train_guard_hold（训练后，只测 guard_hold）
#
# HRL-6（测试模式）
#   1. 新增 RUN_TEST 和 TEST_SETTINGS：加载训练好的模型，在仿真器里只跑、不训练、不改动模型
#   2. 可同时测多个模型（分层 / 只用低层 / 扁平），所有模型面对完全相同的场景（第 i 轮种子 seed + i），
#      输出成功率及 95% 区间、各障碍物级别表现、与第一个模型的逐轮对比（McNemar 检验）、失败轮次轨迹图
#   3. replay_episodes 可单独重放某几轮；level_probs 可只测某种障碍物
#   4. 训练流程不变；HRLRunner.run_episode 增加 record 参数（默认 False）用于记录轨迹
#
# HRL-5（沿用之前训练好的低层）
#   1. 新增 SETTINGS['low_from_hrl_exp_id']，默认 "4"：低层的 actor、critic、优化器直接从
#      saved_models/4_hrl_checkpoint.pth 读取（HRL-1 四个阶段训练出的低层），高层从零开始
#   2. 子目标到达奖励自动沿用该模型训练时的设置（4 号为 10），低层任务定义不变，critic 不用预热
#   3. 设为 None 时回到 HRL-4：低层从扁平模型开始，到达奖励 50，critic 也沿用扁平模型
#
# HRL-4（沿用扁平 critic）
#   1. 低层 critic 也从扁平模型加载（TRAIN_CONFIG['low_critic_from_flat'] = True），不再新建、不再预热
#   2. 子目标到达奖励 10 → 50，与环境安全成功奖励相同：选项 0 时低层奖励与原环境奖励逐步相同，
#      扁平 critic 正是选项 0 的价值函数；低层“到达 vs 碰撞”的权衡也与扁平策略训练时一致
#
# HRL-3（一次跑完）
#   1. 取消 stage0~3：低层从扁平模型热启动、高层从零开始，两层从头到尾一起训练（TRAIN_CONFIG）
#      低层 actor 学习率 5e-5；K 在 [6, 14] 内随机（HRL-3 时低层前 5 次更新只训新建的 critic，HRL-4 已改为沿用扁平 critic）
#   2. 依据：HRL-1 的 stage1 只把子目标到达率从约 0.30 提到 0.36，stage3 几乎没有变化，
#      扁平策略本身就能追子目标，分阶段带来的收益很小
#   3. 每 500 轮用固定种子评估 200 轮，保存评估成绩最好（持平时取较新）的模型
#   4. 可选续训：SETTINGS['resume_exp_id'] 填之前的编号，接着训练两层
#   使用方法：只需改 SETTINGS['current_exp_id']（每次新训练换一个编号），然后运行
#
# HRL-2（在 HRL-1 基础上提升障碍物难度）
#   1. 障碍物课程改为 5 级（multi_level）：easy 10% / medium 15% / hard 25% 参数不变，
#      新增 cross 25%（快速横穿路径）和 guard 25%（终点封堵）
#   2. 环境补丁：路径走廊采样支持 motion_dir（axis / perpendicular / random_h）；
#      新增 _sample_multi_level_obstacle_params。旧的 three_level 配置仍可使用
#   3. HRL_CONFIG['step_displacement'] 填入 stage0 实测值 3.453；stage0 改为 500 轮（新任务的扁平基准）
#   4. 高层熵：target_entropy_ratio 0.5 → 0.3，entropy_adapt_lr 0.02 → 0.1
#   5. 实验编号从 5 开始，旧任务的 1~4 号结果保留不动
#
# HRL-1 分层强化学习版本（基于 ppo_main_27 改写）
#   设计依据：《Delta 机器人动态避障：分层强化学习（HRL）设计方案》
#   1. 高层 PPO：16 维观测（state 前 6 维 + 时间比例 + 障碍物 9 维），10 个子目标选项
#        0 = 直达终点；1~8 = 目标对齐坐标系下 8 个方向绕行；9 = 退避
#      子目标约束：K 步邻接距离（HRAC）、工作空间裁剪（z ∈ [-345, -271]）、推离障碍物当前位置
#      高层奖励 = 子目标执行期间原环境奖励的折扣和（SMDP，折扣 γ^k）
#   2. 低层 PPO：15 维观测，格式与扁平 PPO 完全相同，只把相对终点偏差换成相对子目标偏差
#      选项 0 时低层输入与扁平 PPO 逐元素相同，可直接加载 ppo_main_26/27 的 actor
#      低层奖励 = 同一套 progress/distance/step 公式（换成子目标）+ 原障碍物安全项 + 到达奖励
#   3. 子目标结束：到达 / 满 K 步 / 环境终止 / 250 步 timeout / 风险事件（上升沿触发）
#   4. 四阶段训练：stage0 等价性检验并实测 δ → stage1 低层子目标预训练
#                  → stage2 高层训练（低层冻结）→ stage3 联合微调
#   5. 对原代码的改动只有四处：
#      a. DeltaEnv.step() 的 info 增加 reward_success_term / reward_fail_term
#      b. 原 robot() 改名为 robot_udp()，由新的 robot() 在真实仿真与 mock 之间切换
#      c. PolicyNet 增加 base_dim 参数（默认 6，旧 checkpoint 可直接加载）
#      d. PPO 增加 base_dim、set_actor_trainable()，update() 支持逐样本折扣 discounts
#      （HRL-7 又给 PPO 加了 set_target_entropy_ratio() 和 clamp_entropy_coef()，update() 本身不变）
#   （HRL-1 当时的使用方法：分 stage0~3 手动运行，HRL-3 已取消）
#
#   以下为 ppo_main_27 的版本记录（保留）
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
import copy


# =====================================================================
# 第三部分：PT-HRL v2（M1）
# =====================================================================
"""
PT-HRL v2 参考实现（已核查）
================================

与《claude/PT-HRL分层方案设计.md》（v2）一一对应：
    第 3 节  解析运动预测器      -> ObstacleHistory, fit_harmonic, predict_obstacle
    第 4 节  选项定义（核心）    -> OptionEvaluator.evaluate, option_spec
    第 5.2 节 低层奖励           -> low_arrival_bonus, compute_low_reward_v2
    第 6.2 节 高层观测（51 维）  -> build_high_obs_v2
    第 6.3 节 高层奖励           -> high_step_reward
    第 7 节  规则老师            -> teacher_policy

用途：移植进 hrl_main.py 时，照抄这里的函数（名字、参数、返回值保持不变），
不要重新推导几何计算。这里的逻辑与 verify_scripts.zip 中核查用的代码等价，
用理想运动学 + 执行扰动核查过：guard 0.999、guard_hold 1.000。

只依赖 numpy，不依赖仿真器和 PyTorch。直接运行本文件会执行一组自检。

坐标、单位约定（与 hrl_main.py 相同）：
    所有位置都是 [x, y, z]，单位 mm。
    DeltaEnv 里 robot() 返回 (x, z, y)，但 info["x"], info["y"], info["z"] 已经是正确顺序。
    时间：在第 t 步决策时，hist 的最后一帧是障碍物在 step_count = t 时的位置；
          pred[h-1] 是 step_count = t + h 时的预测位置（h = 1..PRED_H）。
          env.step() 先把 step_count 加 1，再用新位置判断碰撞，所以“下一步”的碰撞对应 pred[0]。
"""

import math
import numpy as np


# =====================================================================
# 常量（方案第 10.2 节）
# =====================================================================
COLL = 16.0                       # 碰撞距离 = 末端半径 5 + 障碍物半径 8 + 安全余量 3

GO, HOLD, RETREAT, SIDE_L, SIDE_R = 0, 1, 2, 3, 4
N_OPTIONS_V2 = 5
OPTION_NAMES_V2 = ["go", "hold", "retreat", "side_left", "side_right"]

HIGH_BASE_DIM_V2 = 10             # 高层观测前 10 维进 PolicyNet 的目标分支
HIGH_OBS_DIM_V2 = 51
PRED_H = 100                      # 预测长度（步）
HIST_LEN = 30                     # 历史最多保留帧数
PRED_VALID_MIN = 8                # 历史 >= 8 帧才算预测有效

# 拟合出的 beta = 2cos(omega) 夹紧范围：覆盖周期 30~150 步（实际周期 36~110）
BETA_MIN = 2.0 * math.cos(2.0 * math.pi / 30.0)
BETA_MAX = 2.0 * math.cos(2.0 * math.pi / 150.0)


# =====================================================================
# 参数（方案第 4.1、4.4、6.3 节）
# =====================================================================
PTHRL_GEOM = {
    "V": 3.453,              # 规划用单步位移（实测 δ）
    "R_zone": 60.0,          # 决策区半径
    "d_side": 30.0,          # 待机点到目标的水平距离
    "d_retreat": 15.0,       # 后撤距离
    "R_reach": 145.0,        # 待机点 / 后撤点水平半径上限
    "r_edge": 3.5,           # 直达候选落点半径（中心 + 8 个方向）
    "m_go": 4.0,             # 直达路径余量
    "m_wait": 6.0,           # 停留点余量（含来回抖动）
    "W_wait": 24,            # 待机点安全检查时长（步）
    "hold_check_steps": 6,   # HOLD / 后撤点停留的检查时长（步）
    "success_radius": 5.0,   # 与环境 success_radius 一致
    "side_near": 6.0,        # 离待机点 <= 6 mm 视为“已经在待机点上”
    "z_min": -345.0,         # 指令点 z 下限（不从障碍物下方绕）
    "axis_pred_steps": 60,   # 估计运动方向时使用的预测步数
    "goal_prof_h": [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],   # 目标中心预测余量的时刻（12 个）
    "t_window_h0": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],  # 窗口时间检查的出发延迟
}

# 方案第 4.4 节：终止条件
#   max_steps：最长步数；after_reach：到达指令点（<= 5 mm）后再停多少步就结束（None 表示不按到达结束）
#   min_hold：风险上升沿至少执行多少步才中断；arrival_bonus：低层首次到达奖励（GO 用环境成功奖励，见 low_arrival_bonus）
OPTION_SPECS = {
    GO:      {"max_steps": 30, "after_reach": None, "min_hold": 3, "arrival_bonus": 0.0},
    HOLD:    {"max_steps": 4,  "after_reach": None, "min_hold": 2, "arrival_bonus": 0.0},
    RETREAT: {"max_steps": 8,  "after_reach": 2,    "min_hold": 3, "arrival_bonus": 5.0},
    SIDE_L:  {"max_steps": 25, "after_reach": 4,    "min_hold": 3, "arrival_bonus": 5.0},
    SIDE_R:  {"max_steps": 25, "after_reach": 4,    "min_hold": 3, "arrival_bonus": 5.0},
}

# 方案第 6.3 节：高层奖励
HIGH_REWARD_CFG = {
    "step_cost": 0.02,
    "success": 10.0,
    "collision": 10.0,
    "out_of_workspace": 10.0,
    "timeout": 10.0,
    "gamma_decision": 0.98,   # 写进高层缓冲区 discounts 字段（每条都是这个值）
}


def option_spec(option):
    """返回选项的终止规则（dict 的副本）"""
    return dict(OPTION_SPECS[int(option)])


# =====================================================================
# 第 3 节：障碍物历史与解析预测器
# =====================================================================
def obstacle_pos_from_info(info):
    """env.step() 返回的 info 中的精确障碍物位置（float32 精度，没有末端测量噪声）"""
    return np.array([info["obstacle_x"], info["obstacle_y"], info["obstacle_z"]], dtype=np.float64)


class ObstacleHistory:
    """
    保存最近 max_len 帧障碍物绝对位置（连续时刻，最后一帧是当前时刻）。
    用法：
        state = env.reset()
        hist.reset(env._get_obstacle_state()[0])         # 复位时的位置（step_count = 0）
        ...
        next_state, r, done, info = env.step(a)
        hist.push(obstacle_pos_from_info(info))          # 每次 env.step() 之后调用一次
    注意：不要用“末端位置 + state 里的相对位置”还原障碍物位置，会引入噪声（方案 1.2 节）。
    """

    def __init__(self, max_len=HIST_LEN):
        self.max_len = int(max_len)
        self._buf = []

    def reset(self, pos):
        self._buf = [np.asarray(pos, dtype=np.float64).reshape(3).copy()]

    def push(self, pos):
        self._buf.append(np.asarray(pos, dtype=np.float64).reshape(3).copy())
        if len(self._buf) > self.max_len:
            self._buf.pop(0)

    def array(self):
        """(N, 3)，N = 当前保存的帧数"""
        return np.array(self._buf, dtype=np.float64)

    @property
    def n(self):
        return len(self._buf)

    def last(self):
        return self._buf[-1].copy()


def fit_harmonic(hist):
    """
    正弦运动满足  X[k+1] + X[k-1] = beta * X[k] + K   （beta = 2cos(omega)，三个轴共用；K 为常向量）
    用最小二乘求 beta 和 K。
    返回 (beta, K, ok)；ok=False 表示无法拟合（帧数 < 4 或障碍物几乎不动）。
    """
    H = np.asarray(hist, dtype=np.float64)
    N = H.shape[0]
    if N < 4:
        return None, None, False
    span = float(np.max(np.linalg.norm(H - H[-1], axis=1)))
    if span < 0.5:
        return None, None, False

    rows = []
    rhs = []
    for k in range(1, N - 1):
        for a in range(3):
            r = [H[k, a], 0.0, 0.0, 0.0]
            r[1 + a] = 1.0
            rows.append(r)
            rhs.append(H[k + 1, a] + H[k - 1, a])
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)

    beta = float(np.clip(sol[0], BETA_MIN, BETA_MAX))
    # beta 夹紧后，K 按每个轴的方程残差平均重新求
    K = np.zeros(3)
    for a in range(3):
        K[a] = float(np.mean([H[k + 1, a] + H[k - 1, a] - beta * H[k, a] for k in range(1, N - 1)]))
    return beta, K, True


def predict_obstacle(hist, horizon=PRED_H):
    """
    返回 (horizon, 3)：第 i 行是 i+1 步之后的预测位置。
    无法拟合时：有两帧以上且在动 -> 按最后一步的速度匀速外推；否则保持不动。
    """
    H = np.asarray(hist, dtype=np.float64)
    out = np.zeros((int(horizon), 3))
    beta, K, ok = fit_harmonic(H)
    if not ok:
        if H.shape[0] >= 2 and float(np.linalg.norm(H[-1] - H[-2])) > 1e-9:
            v = H[-1] - H[-2]
            for i in range(int(horizon)):
                out[i] = H[-1] + v * (i + 1)
        else:
            out[:] = H[-1]
        return out
    prev = H[-2].copy()
    cur = H[-1].copy()
    for i in range(int(horizon)):
        nxt = beta * cur - prev + K
        out[i] = nxt
        prev, cur = cur, nxt
    return out


# =====================================================================
# 第 4 节：几何工具
# =====================================================================
def clearance(x, o):
    """安全余量 = 球心距离 - 16 mm；<= 0 即碰撞"""
    return float(np.linalg.norm(np.asarray(x, dtype=np.float64) - np.asarray(o, dtype=np.float64))) - COLL


def travel_points(p, c, n_steps, V):
    """从 p 沿直线以每步 V 走向 c，第 1..n_steps 步的位置（到达 c 后停在 c）"""
    p = np.asarray(p, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    d = c - p
    L = float(np.linalg.norm(d))
    out = []
    for h in range(1, int(n_steps) + 1):
        s = min(h * V, L)
        out.append(p + (d / L * s if L > 1e-9 else np.zeros(3)))
    return out


def steps_to(p, c, V):
    """直线走到 c 需要的步数（至少 1）"""
    return max(int(math.ceil(float(np.linalg.norm(np.asarray(c) - np.asarray(p))) / V)), 1)


def motion_axis(hist, pred):
    """
    障碍物水平运动方向（单位向量，统一符号使 a_x >= 0）。
    做法：把 历史 + 预测 的水平位置减去均值后做 SVD，取第一主方向。
    障碍物几乎不动（最大水平偏离 < 0.5 mm）时返回 None。
    """
    pts = np.vstack([np.asarray(hist, dtype=np.float64), np.asarray(pred, dtype=np.float64)])[:, :2]
    pts = pts - pts.mean(axis=0)
    if float(np.max(np.linalg.norm(pts, axis=1))) < 0.5:
        return None
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    a = vt[0].copy()
    if a[0] < 0:
        a = -a
    return a / np.linalg.norm(a)


def _clip_horizontal_radius(x, r_max):
    """把点的水平半径限制在 r_max 以内（z 不变）"""
    x = np.asarray(x, dtype=np.float64).copy()
    r = float(np.linalg.norm(x[:2]))
    if r > r_max:
        x[:2] *= r_max / r
    return x


def _go_candidates(g, r_edge):
    """直达的 9 个候选落点：中心 + 水平面 8 个方向、距中心 r_edge"""
    g = np.asarray(g, dtype=np.float64)
    cands = [g.copy()]
    for k in range(8):
        a = k * math.pi / 4.0
        cands.append(g + r_edge * np.array([math.cos(a), math.sin(a), 0.0]))
    return cands


def _go_score_for(p, g, e, pred, cfg):
    """
    从 p 直线走向候选落点 e，逐步计算余量；一旦进入成功球（距目标 <= 5 mm）就停止（这一步也要算）。
    返回 (最小余量, 进入成功球所用步数)。pred 的第 i 行对应第 i+1 步。
    """
    V = cfg["V"]
    T = min(steps_to(p, e, V), pred.shape[0])
    q = travel_points(p, e, T, V)
    cs = []
    n_used = T
    for i in range(T):
        cs.append(clearance(q[i], pred[i]))
        if float(np.linalg.norm(q[i] - g)) <= cfg["success_radius"]:
            n_used = i + 1
            break
    return min(cs), n_used


def _best_go(p, g, pred, cfg):
    """9 个候选落点中评分最高的：返回 (落点, 评分, 步数)"""
    best = (None, -1e9, 0)
    for e in _go_candidates(g, cfg["r_edge"]):
        s, n = _go_score_for(p, g, e, pred, cfg)
        if s > best[1]:
            best = (e, s, n)
    return best


# =====================================================================
# 第 4.3～4.6 节：选项评估（一次算完高层需要的全部量）
# =====================================================================
class OptionEvaluator:
    def __init__(self, cfg=None):
        self.cfg = dict(PTHRL_GEOM)
        if cfg:
            self.cfg.update(cfg)
        self.H = PRED_H

    def evaluate(self, p, g, hist):
        """
        p：末端位置 (3,)；g：目标 (3,)；hist：ObstacleHistory 或 (N, 3) 数组（最后一帧是当前时刻）
        返回 dict：
            points     (5, 3)  每个选项的指令点
            score      (5,)    每个选项的预测最小余量（mm）；不可达的侧面点为 -99
            steps      (5,)    到达指令点所需步数（GO 为进入成功球的步数，HOLD 为 0）
            mask       (5,)    bool，可用为 True
            goal_prof  (12,)   目标中心在 h = 4, 8, ..., 48 步的预测余量（mm）
            t_window   float   [0, 1]，原地等多久后直达可行（4.6 节）
            pred_valid int     0/1
            obs_pos    (3,)    当前障碍物位置
            pred       (PRED_H, 3) 预测（供调试、画图）
        """
        cfg = self.cfg
        V = cfg["V"]
        p = np.asarray(p, dtype=np.float64).reshape(3)
        g = np.asarray(g, dtype=np.float64).reshape(3)
        H_arr = hist.array() if isinstance(hist, ObstacleHistory) else np.asarray(hist, dtype=np.float64)
        H_arr = H_arr[-HIST_LEN:]
        o = H_arr[-1].copy()
        pred = predict_obstacle(H_arr, self.H)
        pred_valid = 1 if H_arr.shape[0] >= PRED_VALID_MIN else 0

        points = np.zeros((5, 3))
        score = np.zeros(5)
        steps = np.zeros(5)
        mask = np.ones(5, dtype=bool)

        # ---------- GO：成功球内最安全的落点 ----------
        e_best, s_go, n_go = _best_go(p, g, pred, cfg)
        points[GO] = e_best
        score[GO] = s_go
        steps[GO] = n_go

        # ---------- HOLD：原地 ----------
        points[HOLD] = p
        score[HOLD] = min(clearance(p, pred[i]) for i in range(cfg["hold_check_steps"]))
        steps[HOLD] = 0

        # ---------- RETREAT：沿“障碍物→末端”方向后撤 15 mm ----------
        r = p - o
        rn = float(np.linalg.norm(r))
        rp = p + (r / rn * cfg["d_retreat"] if rn > 1e-6 else np.zeros(3))
        rp[2] = max(rp[2], cfg["z_min"])
        rp = _clip_horizontal_radius(rp, cfg["R_reach"])
        points[RETREAT] = rp
        Tr = min(steps_to(p, rp, V), self.H - cfg["hold_check_steps"])
        qr = travel_points(p, rp, Tr, V)
        c_tr = min(clearance(qr[i], pred[i]) for i in range(Tr))
        c_rw = min(clearance(rp, pred[i]) for i in range(Tr, Tr + cfg["hold_check_steps"]))
        score[RETREAT] = min(c_tr, c_rw)
        steps[RETREAT] = Tr

        # ---------- SIDE_L / SIDE_R：目标两侧 30 mm，垂直于障碍物运动方向 ----------
        axis = motion_axis(H_arr, pred[:cfg["axis_pred_steps"]])
        if axis is None:
            u = (g - p)[:2]
            un = float(np.linalg.norm(u))
            axis = u / un if un > 1e-9 else np.array([1.0, 0.0])
        nvec = np.array([-axis[1], axis[0], 0.0])
        points[SIDE_L] = g + cfg["d_side"] * nvec
        points[SIDE_R] = g - cfg["d_side"] * nvec
        points[SIDE_L][2] = cfg["z_min"]
        points[SIDE_R][2] = cfg["z_min"]
        W = int(cfg["W_wait"])
        for k in (SIDE_L, SIDE_R):
            s = points[k]
            Ts = min(steps_to(p, s, V), self.H - W)
            steps[k] = Ts
            if float(np.linalg.norm(s[:2])) > cfg["R_reach"]:
                mask[k] = False
                score[k] = -99.0
                continue
            qs = travel_points(p, s, Ts, V)
            c_travel = min(clearance(qs[i], pred[i]) for i in range(Ts))
            c_wait = min(clearance(s, pred[i]) for i in range(Ts, min(Ts + W, self.H)))
            score[k] = min(c_travel, c_wait - (cfg["m_wait"] - cfg["m_go"]))
            if c_travel <= cfg["m_go"] or c_wait <= cfg["m_wait"]:
                mask[k] = False

        # ---------- 目标中心的预测余量（12 个时刻）----------
        goal_prof = np.array([clearance(g, pred[h - 1]) for h in cfg["goal_prof_h"]])

        # ---------- 窗口时间：原地等 h0 步再出发，直达是否可行 ----------
        t_window = 1.0
        h0_max = float(cfg["t_window_h0"][-1])
        for h0 in cfg["t_window_h0"]:
            if h0 == 0:
                ok = s_go > cfg["m_go"]
            else:
                _, s_shift, _ = _best_go(p, g, pred[h0:], cfg)
                ok = s_shift > cfg["m_go"]
            if ok:
                t_window = h0 / h0_max
                break

        return {
            "points": points,
            "score": score,
            "steps": steps,
            "mask": mask,
            "goal_prof": goal_prof,
            "t_window": float(t_window),
            "pred_valid": int(pred_valid),
            "obs_pos": o,
            "pred": pred,
        }


# =====================================================================
# 第 7 节：规则老师
# =====================================================================
def teacher_policy(ev, p, cfg=None):
    """
    ev：OptionEvaluator.evaluate 的返回值；p：末端位置。返回选项编号 0~4。
    """
    c = dict(PTHRL_GEOM)
    if cfg:
        c.update(cfg)
    score = ev["score"]
    mask = ev["mask"]
    p = np.asarray(p, dtype=np.float64)

    if ev["pred_valid"] == 0:
        return HOLD if score[HOLD] > c["m_wait"] else RETREAT

    if score[GO] > c["m_go"]:
        return GO
    sides = [k for k in (SIDE_L, SIDE_R) if mask[k]]
    if sides:
        best = max(sides, key=lambda k: score[k])
        if float(np.linalg.norm(p - ev["points"][best])) <= c["side_near"]:
            return HOLD
        return best
    if score[HOLD] > c["m_wait"]:
        return HOLD
    return RETREAT


# =====================================================================
# 第 6.2 节：高层观测（51 维）
# =====================================================================
def build_high_obs_v2(state, p, g, steps, t_zone, prev_option, ev, max_steps=250):
    """
    state：环境返回的 15 维 state（用到 state[6:15]）
    p、g：末端、目标 (3,)；steps：本回合已用步数；t_zone：介入后已用步数
    prev_option：上一个选项（刚介入时传 GO）；ev：OptionEvaluator.evaluate 的返回值
    返回 list，长度 51。前 10 维进 PolicyNet 目标分支（base_dim = 10）。
    """
    s = [float(v) for v in state]
    if len(s) != 15:
        raise ValueError(f"build_high_obs_v2 需要 15 维 state，当前为 {len(s)} 维")
    p = np.asarray(p, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)

    onehot = [0.0] * N_OPTIONS_V2
    onehot[int(prev_option)] = 1.0

    base = (
        [float(v) for v in (p - g) / 50.0] +                  # 0~2
        [float(steps) / float(max_steps)] +                    # 3
        [min(float(t_zone) / 100.0, 1.0)] +                    # 4
        onehot                                                 # 5~9
    )

    score = np.where(ev["mask"], ev["score"], -20.0)           # 被屏蔽的选项 -> 归一化后为 -1
    obs = (
        s[6:15] +                                                               # 10~18
        [float(v) for v in (ev["obs_pos"] - g) / 50.0] +                        # 19~21
        [float(v) for v in np.clip(ev["goal_prof"] / 20.0, -1.0, 3.0)] +        # 22~33
        [float(v) for v in np.clip(score / 20.0, -1.0, 3.0)] +                  # 34~38
        [float(v) for v in np.clip(ev["steps"] / 30.0, 0.0, 2.0)] +             # 39~43
        [1.0 if m else 0.0 for m in ev["mask"]] +                               # 44~48
        [float(ev["t_window"])] +                                               # 49
        [float(ev["pred_valid"])]                                               # 50
    )
    out = base + obs
    if len(out) != HIGH_OBS_DIM_V2:
        raise RuntimeError(f"高层观测长度应为 {HIGH_OBS_DIM_V2}，实际 {len(out)}")
    return out


def blank_forecast_features(obs):
    """消融 C2：把高层观测中所有预测量（第 22~43、49 维）置 0；屏蔽另行只保留可达性条件"""
    o = list(obs)
    for i in list(range(22, 44)) + [49]:
        o[i] = 0.0
    return o


# =====================================================================
# 第 6.3 节：高层奖励
# =====================================================================
def high_step_reward(info, timeout, cfg=None):
    """
    介入后每个低层步调用一次。info 为 env.step() 返回的 info；timeout：本步是否到了 250 步上限。
    返回本步的高层奖励。选项的高层奖励 = 选项期间各步之和（选项内部不折扣）。
    """
    c = dict(HIGH_REWARD_CFG)
    if cfg:
        c.update(cfg)
    r = -c["step_cost"]
    if info.get("safe_success", False):
        r += c["success"]
    elif info.get("obstacle_collision", False):
        r -= c["collision"]
    elif info.get("out_of_workspace", False):
        r -= c["out_of_workspace"]
    elif timeout:
        r -= c["timeout"]
    return float(r)


# =====================================================================
# 第 5.2 节：低层奖励
# =====================================================================
def low_arrival_bonus(option, first_arrival, info):
    """
    本步应给低层的到达奖励：
        GO：环境安全成功那一步给环境的成功奖励（info["reward_success_term"]，即 +50）
        RETREAT / SIDE：本选项内第一次距指令点 <= 5 mm 时 +5（first_arrival 由调用方维护）
        HOLD：0
    """
    option = int(option)
    if option == GO:
        return float(info.get("reward_success_term", 0.0))
    if option in (RETREAT, SIDE_L, SIDE_R) and first_arrival:
        return float(OPTION_SPECS[option]["arrival_bonus"])
    return 0.0


def compute_low_reward_v2(info, d_prev, d_now, de0, bonus, cfg):
    """
    与 hrl_main.py 的 compute_low_reward 相同，只是把 reached（到达就加 cfg["reach_bonus"]）
    换成调用方给出的本步到达奖励 bonus（0 / 5 / 50，见 low_arrival_bonus）。
    cfg 用 hrl_main.py 的 make_low_reward_cfg(env, hrl_cfg) 生成（reach_bonus 字段不再使用）。
    """
    D = max(float(de0), 1e-6)

    r_progress = cfg["progress_coef"] * (float(d_prev) - float(d_now)) / D
    r_distance = -cfg["distance_coef"] * float(d_now) / D
    r_step = -cfg["step_penalty"]

    r_collision = float(info.get("reward_obstacle_collision", 0.0))
    r_safety = float(info.get("reward_obstacle_safety_penalty", 0.0))

    if info.get("risk_guidance_active", False):
        gate = float(info.get("risk_guidance_gate", 0.0))
        r_relax = -cfg["relax_coef"] * gate * r_progress if r_progress > 0.0 else 0.0
        guidance_raw = (
            float(info.get("reward_obstacle_approach", 0.0)) +
            float(info.get("reward_obstacle_escape", 0.0)) +
            float(info.get("reward_clearance_recovery", 0.0)) +
            r_relax
        )
        r_guidance = float(np.clip(guidance_raw, -cfg["guidance_clip_neg"], cfg["guidance_clip_pos"]))
    else:
        r_relax = 0.0
        guidance_raw = 0.0
        r_guidance = 0.0

    r_bonus = float(bonus)
    r_fail = float(info.get("reward_fail_term", 0.0))

    total = r_progress + r_distance + r_step + r_collision + r_safety + r_guidance + r_bonus + r_fail
    terms = {
        "low_progress": r_progress,
        "low_distance": r_distance,
        "low_step": r_step,
        "low_collision": r_collision,
        "low_safety": r_safety,
        "low_relax": r_relax,
        "low_guidance_raw": guidance_raw,
        "low_guidance": r_guidance,
        "low_bonus": r_bonus,
        "low_fail": r_fail,
    }
    return float(total), terms




# 参考实现自检由 hrl_main.run_self_test 显式调用，避免导入时产生副作用。
def _pthrl_self_test():
    rng = np.random.default_rng(0)

    # 1. 预测器：随机正弦运动，历史 >= 8 帧时 48 步误差 < 0.5 mm
    worst = 0.0
    for _ in range(200):
        period = rng.uniform(36, 110)
        w = 2 * math.pi / period
        base = np.array([rng.uniform(-80, 80), rng.uniform(-80, 80), rng.uniform(-335, -300)])
        amp = np.array([rng.uniform(-40, 40), rng.uniform(-40, 40), rng.uniform(0, 10)])
        ph = rng.uniform(0, 2 * math.pi)
        pos = lambda t: (base + amp * np.sin(w * t + ph)).astype(np.float32).astype(np.float64)
        t0 = int(rng.integers(10, 150))
        N = int(rng.integers(PRED_VALID_MIN, HIST_LEN + 1))
        hist = np.array([pos(t) for t in range(t0 - N + 1, t0 + 1)])
        pred = predict_obstacle(hist, 48)
        true = np.array([pos(t0 + h) for h in range(1, 49)])
        worst = max(worst, float(np.max(np.linalg.norm(pred - true, axis=1))))
    assert worst < 0.5, f"预测误差过大：{worst:.3f} mm"
    print(f"[1] 预测器：通过（200 个随机正弦，48 步内最大误差 {worst:.4f} mm）")

    # 2. 历史缓存
    hb = ObstacleHistory()
    hb.reset([0, 0, 0])
    for i in range(1, 40):
        hb.push([i, 0, 0])
    assert hb.n == HIST_LEN and np.allclose(hb.last(), [39, 0, 0]) and np.allclose(hb.array()[0], [10, 0, 0])
    print("[2] 历史缓存：通过")

    # 3. 选项评估与规则老师
    ev_tool = OptionEvaluator()
    n_side_masked_reach = 0
    for _ in range(300):
        g = np.array([rng.uniform(-100, 100), rng.uniform(-100, 100), -345.0])
        period = rng.uniform(45, 110)
        w = 2 * math.pi / period
        ang = rng.uniform(0, 2 * math.pi)
        amp_h = rng.uniform(14, 35)
        base = g + np.array([rng.uniform(-6, 6), rng.uniform(-6, 6), 10.0])
        amp = np.array([amp_h * math.cos(ang), amp_h * math.sin(ang), 0.0])
        ph = rng.uniform(0, 2 * math.pi)
        t0 = int(rng.integers(1, 60))
        hist = np.array([(base + amp * np.sin(w * t + ph)) for t in range(max(0, t0 - 29), t0 + 1)])
        p = g + np.array([rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(0, 40)])
        ev = ev_tool.evaluate(p, g, hist)
        assert ev["points"].shape == (5, 3) and ev["score"].shape == (5,) and ev["mask"].shape == (5,)
        assert ev["mask"][GO] and ev["mask"][HOLD] and ev["mask"][RETREAT], "GO/HOLD/RETREAT 应始终可用"
        assert np.all(ev["points"][[RETREAT, SIDE_L, SIDE_R], 2] >= -345.0 - 1e-9), "指令点 z 低于 -345"
        assert np.linalg.norm(ev["points"][GO] - g) <= 3.5 + 1e-9, "GO 落点不在成功球内"
        for k in (SIDE_L, SIDE_R):
            if np.linalg.norm(ev["points"][k][:2]) > PTHRL_GEOM["R_reach"]:
                assert not ev["mask"][k]
                n_side_masked_reach += 1
        assert ev["goal_prof"].shape == (12,) and 0.0 <= ev["t_window"] <= 1.0
        opt = teacher_policy(ev, p)
        assert 0 <= opt < N_OPTIONS_V2 and ev["mask"][opt], "老师选了不可用的选项"
        obs = build_high_obs_v2([0.0] * 15, p, g, 40, 5, GO, ev)
        assert len(obs) == HIGH_OBS_DIM_V2 and all(math.isfinite(v) for v in obs)
        assert obs[44:49] == [1.0 if m else 0.0 for m in ev["mask"]]
        assert obs[5] == 1.0 and sum(obs[5:10]) == 1.0
    print(f"[3] 选项评估 / 规则老师 / 高层观测：通过（{n_side_masked_reach} 个待机点因超出可达半径被屏蔽）")

    # 4. 高层奖励：成功回合总和 = 10 - 0.02 × 介入后步数
    k = 37
    tot = sum(high_step_reward({}, False) for _ in range(k - 1)) + high_step_reward({"safe_success": True}, False)
    assert abs(tot - (10.0 - 0.02 * k)) < 1e-9
    assert abs(high_step_reward({}, True) - (-10.02)) < 1e-9
    print("[4] 高层奖励：通过")

    # 5. 低层到达奖励
    assert low_arrival_bonus(GO, False, {"reward_success_term": 50.0}) == 50.0
    assert low_arrival_bonus(SIDE_L, True, {}) == 5.0 and low_arrival_bonus(SIDE_L, False, {}) == 0.0
    assert low_arrival_bonus(HOLD, True, {}) == 0.0
    print("[5] 低层到达奖励：通过")
    print("===== 参考实现自检全部通过 =====")




# =====================================================================
# 第一部分：沿用 ppo_main_27 的环境与网络（只做文件头注明的四处改动）
# =====================================================================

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
        # HRL-2 补丁：motion_dir 决定水平运动方向
        #   "axis"（默认，原逻辑）：按 amp_x/amp_y/amp_z_range 分别采样
        #   "perpendicular"：水平方向垂直于起点-终点连线（横穿路径），可加角度扰动
        #   "random_h"：水平方向在 [0, 360°) 内均匀随机
        # 后两种用 amp_h_range 采样水平幅值，amp_z_range 采样竖直幅值；
        # 运动仍是一条直线上的正弦往复，只是方向不再固定为 y 轴
        motion_dir = level_cfg.get("motion_dir", "axis")
        if motion_dir == "axis":
            amp = np.array([
                self._sample_range(level_cfg.get("amp_x_range", [0.0, 0.0])),
                self._sample_range(level_cfg.get("amp_y_range", [0.0, 0.0])),
                self._sample_range(level_cfg.get("amp_z_range", [0.0, 0.0]))
            ], dtype=np.float32)
        else:
            amp_h = self._sample_range(level_cfg["amp_h_range"])
            amp_z = self._sample_range(level_cfg.get("amp_z_range", [0.0, 0.0]))
            if motion_dir == "perpendicular":
                path_xy = goal_pos[:2] - start_pos[:2]
                if float(np.linalg.norm(path_xy)) < 1e-6:
                    angle = random.uniform(0.0, 2.0 * math.pi)
                else:
                    angle = math.atan2(float(path_xy[1]), float(path_xy[0])) + 0.5 * math.pi
                angle += math.radians(
                    self._sample_range(level_cfg.get("dir_jitter_deg_range", [0.0, 0.0]))
                )
            elif motion_dir == "random_h":
                angle = random.uniform(0.0, 2.0 * math.pi)
            else:
                raise ValueError(f"未知 motion_dir: {motion_dir}")
            amp = np.array([
                amp_h * math.cos(angle),
                amp_h * math.sin(angle),
                amp_z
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

        # HRL-2 补丁：多级课程（级别名和概率都由配置决定）
        if self.obstacle_param_curriculum_mode == "multi_level":
            return self._sample_multi_level_obstacle_params(cfg)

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

    def _sample_multi_level_obstacle_params(self, cfg):
        """
        HRL-2 补丁：多级障碍物课程。

        cfg["level_probs"] = {级别名: 概率}，每个级别名在 cfg 里有一组参数：
            含 "base_pos" 的级别：固定参数（自动修正到安全盒子内），例如 easy
            其余级别：路径走廊采样，支持 motion_dir（见 _sample_path_corridor_obstacle_params）
        """
        level_probs = cfg["level_probs"]
        names = list(level_probs.keys())
        probs = np.array([float(level_probs[n]) for n in names], dtype=np.float64)
        if len(names) == 0 or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError(f"level_probs 需要至少一个非负概率，当前为 {level_probs}")

        cdf = np.cumsum(probs / probs.sum())
        idx = int(np.searchsorted(cdf, random.random(), side="right"))
        name = names[min(idx, len(names) - 1)]
        level_cfg = cfg[name]

        if "base_pos" in level_cfg:
            return self._make_bounded_obstacle_params(
                level_name=name,
                base_pos=level_cfg["base_pos"],
                amp=level_cfg["amp"],
                period=level_cfg["period"],
                workspace_bounds=level_cfg.get("workspace_bounds"),
                boundary_margin=float(level_cfg.get("boundary_margin", 2.0))
            )

        return self._sample_path_corridor_obstacle_params(
            level_cfg=level_cfg,
            level_name=name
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

        # ===== HRL-1：单独记录成功/越界两项，便于拆分两层奖励（不改变 reward 本身）=====
        reward_success_term = 0.0
        reward_fail_term = 0.0

        if obstacle_collision:
            done = True
            terminal_reason = "obstacle_collision"
        elif safe_success:
            reward += self.reward_success
            reward_success_term = float(self.reward_success)
            done = True
            terminal_reason = "safe_success"
        elif out_of_workspace:
            reward -= self.reward_fail
            reward_fail_term = -float(self.reward_fail)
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
            "reward_step": float(reward_step),

            # ===== HRL-1 新增：成功 +50 / 越界 -30 单独记录 =====
            "reward_success_term": reward_success_term,
            "reward_fail_term": reward_fail_term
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



def robot_udp(a, b, c):
    """
    HRL-1：原 robot() 改名为 robot_udp()，函数体完全不变。
    环境内部调用的是第二部分定义的 robot()，它在 robot_udp 与 mock_robot 之间切换。
    """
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
        state[:base_dim]  : 机器人/目标相关状态（低层 base_dim=6；高层 base_dim=7，多一维时间比例）
        state[base_dim:]  : 障碍物相关状态，共 9 维

    HRL-1：增加 base_dim 参数，默认 6。网络层名称与形状在 base_dim=6 时与原来完全相同，
    因此 ppo_main_26/27 的 actor_state_dict 可以直接加载。
    """

    def __init__(self, state_dim, hidden_dim, action_dim, base_dim=6):
        super(PolicyNet, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.base_dim = int(base_dim)
        self.obs_dim = state_dim - self.base_dim

        if self.base_dim <= 0 or self.obs_dim <= 0:
            raise ValueError(
                f"Dual-Branch Actor 需要 0 < base_dim < state_dim，"
                f"当前 state_dim={state_dim}, base_dim={self.base_dim}"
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
            entropy_adapt_lr=0.02,

            # ===== HRL-1：PolicyNet 目标分支维度（低层 6，高层 7）=====
            base_dim=6
    ):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, base_dim=base_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)

        # HRL-1：False 时 update() 只训练 critic（低层 critic 预热用）
        self.actor_trainable = True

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

    def _masked_logits(self, logits, mask=None):
        """在 actor 输出之后应用可选动作屏蔽，保持 PolicyNet 本身不变。"""
        if mask is None:
            return logits
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
        if mask_t.ndim == 1:
            mask_t = mask_t.unsqueeze(0)
        if mask_t.shape != logits.shape:
            raise ValueError(f"动作 mask 形状 {tuple(mask_t.shape)} 与 logits {tuple(logits.shape)} 不一致")
        if torch.any(mask_t.sum(dim=1) == 0):
            raise ValueError("动作 mask 至少要保留一个可行动作")
        return logits.masked_fill(~mask_t, -1e9)

    def take_action(self, state, mask=None):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        logits = self._masked_logits(self.actor(state), mask)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def predict_action(self, state, mask=None):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        logits = self._masked_logits(self.actor(state), mask)
        action = torch.argmax(logits, dim=1)
        return action.item()

    def set_actor_trainable(self, flag):
        """
        HRL-1：flag=False 时 update() 不更新 actor、不调节 entropy_coef，只训练 critic。
        用于低层热启动后的 critic 预热。
        """
        self.actor_trainable = bool(flag)

    def set_target_entropy_ratio(self, ratio):
        """HRL-7：训练过程中修改目标熵（目标熵 = ratio × ln(动作数)），用于目标熵逐渐降低"""
        self.target_entropy_ratio = float(ratio)
        self.target_entropy = self.target_entropy_ratio * self.max_entropy

    def clamp_entropy_coef(self):
        """HRL-7：把 entropy_coef 夹到 [entropy_coef_min, entropy_coef_max]（加载旧 checkpoint 后调用）"""
        self.entropy_coef = float(np.clip(self.entropy_coef, self.entropy_coef_min, self.entropy_coef_max))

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
        masks = transition_dict.get('masks')
        use_masks = masks is not None and len(masks) == len(transition_dict['rewards'])
        if use_masks:
            masks_t = torch.as_tensor(np.asarray(masks, dtype=np.bool_), dtype=torch.bool, device=self.device)
            if masks_t.ndim != 2 or masks_t.shape[1] != self.actor.action_dim:
                raise ValueError(f"PPO masks 形状 {tuple(masks_t.shape)} 与动作数 {self.actor.action_dim} 不一致")
            if torch.any(masks_t.sum(dim=1) == 0):
                raise ValueError("PPO masks 不能屏蔽全部动作")
        else:
            masks_t = None

        # HRL-1：高层缓冲区带逐样本折扣 discounts = γ^k（SMDP）；低层缓冲区没有这个字段
        use_smdp = (
            'discounts' in transition_dict and
            len(transition_dict['discounts']) == len(transition_dict['rewards'])
        )

        with torch.no_grad():
            values = self.critic(states)
            next_values = self.critic(next_states)

            if use_smdp:
                discounts = torch.tensor(
                    transition_dict['discounts'], dtype=torch.float
                ).view(-1, 1).to(self.device)

                # dones：只处理真实终止，timeout 不切断价值估计
                td_target = rewards + discounts * next_values * (1 - dones)
                td_delta = td_target - values

                advantage_np = compute_advantage_smdp(
                    discounts.cpu().numpy(),
                    self.lmbda,
                    td_delta.cpu().numpy(),
                    episode_ends.cpu().numpy()
                )
                advantage = torch.tensor(
                    advantage_np, dtype=torch.float
                ).view(-1, 1).to(self.device)
            else:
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

        # HRL-1：本次 update 是否训练 actor（一次 update 内固定）
        actor_trainable = self.actor_trainable

        actor_loss_list = []
        critic_loss_list = []
        entropy_list = []
        approx_kl_list = []
        clip_fraction_list = []

        for _ in range(self.epochs):
            logits = self.actor(states)
            if use_masks:
                logits = self._masked_logits(logits, masks_t)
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
            if actor_trainable:
                loss = actor_loss + 0.5 * critic_loss - entropy_coef_before * entropy
            else:
                # HRL-1：critic 预热，只反传 critic 损失
                loss = 0.5 * critic_loss

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()

            loss.backward()

            if actor_trainable:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)

            if actor_trainable:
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
        # HRL-1：actor 冻结时不调节
        if actor_trainable:
            self.update_entropy_coef(mean_entropy)

        return {
            "actor_trainable": actor_trainable,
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


# =====================================================================
# =====================================================================
#                第二部分：分层强化学习（HRL）新增代码
#   高层 PPO：16 维观测，10 个子目标选项，按 SMDP 训练
#   低层 PPO：15 维观测，26 个动作，与扁平 PPO 同格式，可直接热启动
# =====================================================================
# =====================================================================


# =========================
# robot 后端：真实 UDP 仿真 / 离线自检用的 mock
# =========================
USE_MOCK_ROBOT = False

# mock 正运动学系数：只用于离线自检，不代表真实 Delta 机构
MOCK_K_Z = 1.2
MOCK_K_XY = 2.5


def mock_robot(a, b, c):
    """
    离线自检用的假正运动学。
    返回顺序与真实 robot_udp() 一致：(x, z, y)。

    三个关节角相同时，末端沿中心线上下移动；
    关节角之差产生水平位移（三臂按 0°/120°/240° 分布）。
    """
    angles = np.array([a, b, c], dtype=np.float64)
    mean_angle = float(np.mean(angles))
    phis = np.deg2rad([0.0, 120.0, 240.0])
    dev = angles - mean_angle

    x = 0.0227 + MOCK_K_XY * float(np.sum(dev * np.cos(phis)))
    y = 0.0 + MOCK_K_XY * float(np.sum(dev * np.sin(phis)))
    z = -271.4648 - MOCK_K_Z * mean_angle

    return x, z, y


def robot(a, b, c):
    """
    DeltaEnv 内部统一调用这个函数。
    返回顺序与原 robot() 完全一致：(x, z, y)，调用处仍写 x, z, y = robot(...)
    """
    if USE_MOCK_ROBOT:
        return mock_robot(a, b, c)
    return robot_udp(a, b, c)


# =========================
# 维度约定
# =========================
LOW_OBS_DIM = 15          # 与扁平 PPO 的 state 完全相同的格式
HIGH_OBS_DIM = 16         # state[0:6] + t_frac + state[6:15]
HIGH_BASE_DIM = 7         # 高层 PolicyNet 目标分支看前 7 维
N_LOW_ACTIONS = 26


# =========================
# 由 state 还原几何量：不调用 robot()，不推进 step_count
# =========================
def ee_from_state(state, goal_pos, de0):
    """
    state[3:6] = (p - g) / de0_safe，所以 p = g + state[3:6] * de0_safe。
    前提：use_state_norm = True。
    """
    s = np.asarray(state, dtype=np.float64)
    de0_safe = max(float(de0), 1e-6)
    return np.asarray(goal_pos, dtype=np.float64) + s[3:6] * de0_safe


def obstacle_from_state(state, ee_pos, pos_scale):
    """
    state[6:9] = (obs - ee) / obstacle_pos_scale，所以 obs = ee + state[6:9] * pos_scale。
    """
    s = np.asarray(state, dtype=np.float64)
    return np.asarray(ee_pos, dtype=np.float64) + s[6:9] * float(pos_scale)


def build_low_obs(state, goal_pos, subgoal_pos, de0):
    """
    低层观测（15 维，与扁平 PPO 同格式）：
        [ state[0:3],  state[3:6] + (g - g_sub) / D,  state[6:15] ]
    中间一项等于 (p - g_sub) / D，D 为 episode 级 de0（整个 episode 不变）。

    当 g_sub == g 时，返回值与 state 逐元素相同。
    """
    s = np.asarray(state, dtype=np.float64)
    if s.shape[0] != LOW_OBS_DIM:
        raise ValueError(f"build_low_obs 需要 15 维 state，当前为 {s.shape[0]} 维")

    de0_safe = max(float(de0), 1e-6)
    goal = np.asarray(goal_pos, dtype=np.float64)
    subgoal = np.asarray(subgoal_pos, dtype=np.float64)
    offset = s[3:6] + (goal - subgoal) / de0_safe

    return (
        [float(v) for v in s[0:3]] +
        [float(v) for v in offset] +
        [float(v) for v in s[6:15]]
    )


def build_high_obs(state, steps_used, max_steps):
    """
    高层观测（16 维）：[ state[0:6], t_frac, state[6:15] ]
    t_frac 必须插在第 7 位：PolicyNet(base_dim=7) 会把前 7 维送进目标分支，
    后 9 维送进障碍物分支。拼在末尾会被切进障碍物分支。
    """
    s = [float(v) for v in state]
    if len(s) != LOW_OBS_DIM:
        raise ValueError(f"build_high_obs 需要 15 维 state，当前为 {len(s)} 维")
    t_frac = float(steps_used) / max(float(max_steps), 1.0)
    return s[0:6] + [t_frac] + s[6:15]


def risk_flag_from_state(state, env, hrl_cfg, obstacle_visible):
    """
    风险标志：clearance < risk_clearance，或 (closing_speed > 0 且 TTC < risk_ttc)。
    直接用 state 的障碍物 9 维反归一化，reset 时也能用。
    state[12] = clearance / pos_scale
    state[13] = closing_speed / vel_scale
    state[14] = ttc / ttc_max
    """
    if not obstacle_visible:
        return False

    clearance = float(state[12]) * float(env.obstacle_pos_scale)
    closing_speed = float(state[13]) * float(env.obstacle_vel_scale)
    ttc = float(state[14]) * float(env.ttc_max)

    if clearance < float(hrl_cfg["risk_clearance"]):
        return True
    if closing_speed > 1e-6 and ttc < float(hrl_cfg["risk_ttc"]):
        return True
    return False


# =========================
# 子目标空间
# =========================
class SubgoalSpace:
    """
    10 个离散子目标（目标对齐坐标系）：
        0     直达：子目标 = 终点本身（等价于扁平策略，不做任何修正）
        1~8   绕行：p + L_f·u + L_l·(cos θ·v + sin θ·w)，θ = (k-1)·45°
        9     退避：p - L_b·r_hat，r_hat 为末端指向障碍物的单位向量

    坐标系：u = (g - p)/|g - p|，v = normalize(u × e_z)（退化时改用 u × e_x），w = u × v
    距离：L_f = min(rho_f·K·δ, |g - p|)，L_l = rho_l·K·δ，L_b = rho_b·K·δ

    修正顺序（选项 1~9）：
        1. 邻接约束（HRAC）：|子目标 - p| <= rho_max·K·δ
        2. 工作空间裁剪：subgoal_bounds
        3. 推离障碍物当前位置：距离 >= collision_radius + margin，推开后再裁剪一次

    边界优先于邻接：末端本身在 subgoal_bounds 之外时（例如关节角为负使 z 高于 -271），
    裁剪会把子目标拉回边界内，子目标距离可能略超 rho_max·K·δ。
    """

    N_OPTIONS = 10
    OPTION_NAMES = ["direct"] + [f"detour_{k}" for k in range(1, 9)] + ["retreat"]

    def __init__(self, hrl_cfg, collision_radius):
        self.K = int(hrl_cfg["option_max_steps"])

        delta = hrl_cfg.get("step_displacement", None)
        self.delta = None if delta is None else float(delta)
        if self.delta is not None and self.delta <= 0.0:
            raise ValueError(f"step_displacement 必须为正数，当前为 {self.delta}")

        self.rho_f = float(hrl_cfg["rho_forward"])
        self.rho_l = float(hrl_cfg["rho_lateral"])
        self.rho_b = float(hrl_cfg["rho_back"])
        self.rho_max = float(hrl_cfg["rho_max"])

        bounds = hrl_cfg["subgoal_bounds"]
        self.low = np.array(
            [bounds["x"][0], bounds["y"][0], bounds["z"][0]], dtype=np.float64
        )
        self.high = np.array(
            [bounds["x"][1], bounds["y"][1], bounds["z"][1]], dtype=np.float64
        )
        if np.any(self.low > self.high):
            raise ValueError(f"subgoal_bounds 下限大于上限：{bounds}")

        self.margin = float(hrl_cfg["obstacle_push_margin"])
        self.collision_radius = float(collision_radius)

    @property
    def reach(self):
        """K 步名义可达距离 K·δ"""
        if self.delta is None:
            raise ValueError(
                "hrl_config['step_displacement']（δ）尚未设置。"
                "请先运行 stage0，把打印出的建议值填进 HRL_CONFIG['step_displacement']。"
            )
        return self.K * self.delta

    def config_dict(self):
        return {
            "K": self.K,
            "delta": self.delta,
            "rho_forward": self.rho_f,
            "rho_lateral": self.rho_l,
            "rho_back": self.rho_b,
            "rho_max": self.rho_max,
            "bounds_low": self.low.tolist(),
            "bounds_high": self.high.tolist(),
            "obstacle_push_margin": self.margin,
            "collision_radius": self.collision_radius,
            "option_names": list(self.OPTION_NAMES)
        }

    @staticmethod
    def _basis(u):
        v = np.cross(u, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(v) < 0.1:
            # 终点几乎在正下方/正上方时，改用 x 轴构造侧向基
            v = np.cross(u, np.array([1.0, 0.0, 0.0]))
        v = v / max(np.linalg.norm(v), 1e-12)
        w = np.cross(u, v)
        w = w / max(np.linalg.norm(w), 1e-12)
        return v, w

    def is_final(self, option_id):
        return int(option_id) == 0

    def decode(self, option_id, ee_pos, goal_pos, obs_pos=None):
        """
        返回：
            subgoal: np.ndarray, shape (3,), float64, 顺序 [x, y, z]
            flags:   dict，记录是否触发了邻接缩放 / 裁剪 / 推开
        """
        option_id = int(option_id)
        if not (0 <= option_id < self.N_OPTIONS):
            raise ValueError(f"非法子目标选项 {option_id}，应在 [0, {self.N_OPTIONS - 1}]")

        ee = np.asarray(ee_pos, dtype=np.float64)
        goal = np.asarray(goal_pos, dtype=np.float64)

        flags = {"adjacency_scaled": False, "clipped": False, "pushed": False}

        # ===== 选项 0：直达终点，不做任何修正 =====
        if option_id == 0:
            return goal.copy(), flags

        reach = self.reach

        d = goal - ee
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            u = np.array([0.0, 0.0, -1.0])
        else:
            u = d / dist
        v, w = self._basis(u)

        if 1 <= option_id <= 8:
            theta = (option_id - 1) * math.pi / 4.0
            L_f = min(self.rho_f * reach, dist)
            L_l = self.rho_l * reach
            subgoal = ee + L_f * u + L_l * (math.cos(theta) * v + math.sin(theta) * w)
        else:
            # 退避：远离障碍物；障碍物不可见时退回沿 -u 方向
            r_hat = u
            if obs_pos is not None:
                r = np.asarray(obs_pos, dtype=np.float64) - ee
                rn = float(np.linalg.norm(r))
                if rn > 1e-6:
                    r_hat = r / rn
            subgoal = ee - self.rho_b * reach * r_hat

        # 1. 邻接约束
        offset = subgoal - ee
        n = float(np.linalg.norm(offset))
        max_d = self.rho_max * reach
        if n > max_d and n > 1e-12:
            subgoal = ee + offset * (max_d / n)
            flags["adjacency_scaled"] = True

        # 2. 工作空间裁剪
        clipped = np.clip(subgoal, self.low, self.high)
        if np.any(np.abs(clipped - subgoal) > 1e-9):
            flags["clipped"] = True
        subgoal = clipped

        # 3. 推离障碍物当前位置
        #    依次尝试：径向推开 → 只在水平面内推开 → 推向末端一侧；
        #    取第一个裁剪后仍在安全距离外的结果（障碍物贴近 z = -345 下边界时，径向推开会被裁剪拉回）
        if obs_pos is not None:
            obs = np.asarray(obs_pos, dtype=np.float64)
            r = subgoal - obs
            rn = float(np.linalg.norm(r))
            min_d = self.collision_radius + self.margin
            if rn < min_d:
                candidates = []
                if rn > 1e-6:
                    candidates.append(r / rn)
                    r_h = np.array([r[0], r[1], 0.0])
                    if np.linalg.norm(r_h) > 1e-6:
                        candidates.append(r_h / np.linalg.norm(r_h))
                back = ee - obs
                if np.linalg.norm(back) > 1e-6:
                    candidates.append(back / np.linalg.norm(back))
                candidates.append(-u)

                pushed = None
                for direction in candidates:
                    trial = np.clip(obs + direction * min_d, self.low, self.high)
                    pushed = trial
                    if np.linalg.norm(trial - obs) >= min_d - 1e-9:
                        break

                subgoal = pushed
                flags["pushed"] = True
                if np.linalg.norm(subgoal - obs) < min_d - 1e-9:
                    # 所有方向都被边界挡住：保留最后一个候选，交给低层安全项处理
                    flags["push_blocked"] = True

        return subgoal.astype(np.float64), flags


# =========================
# 低层奖励：同一套公式换成子目标 + 原障碍物安全项
# =========================
def make_low_reward_cfg(env, hrl_cfg):
    """所有系数直接取自环境对象，保证与原奖励一致"""
    return {
        "progress_coef": float(env.reward_progress_coef),
        "distance_coef": float(env.reward_distance_coef),
        "step_penalty": float(env.reward_step_penalty),
        "relax_coef": float(env.reward_risk_progress_relax_coef),
        "guidance_clip_neg": float(env.reward_obstacle_guidance_clip_neg),
        "guidance_clip_pos": float(env.reward_obstacle_guidance_clip_pos),
        "reach_bonus": float(hrl_cfg["subgoal_reach_bonus"])
    }


def compute_low_reward(info, d_prev, d_now, de0, reached, cfg):
    """
    r_lo = P + distance + step + collision + safety
           + clip(approach + escape + recovery + relax_sub, -neg, pos)
           + reach_bonus·[到达] + fail_term

    P = progress_coef·(d_prev - d_now)/D，D 为 episode 级 de0
    relax_sub = -relax_coef·gate·P（仅 P > 0 时）

    approach / escape / recovery / gate / collision / safety 与目标无关，直接取 info；
    只有 relax 依赖进展，必须用子目标进展重算。
    不能在 env.step() 之后再调用 _compute_risk_guidance_reward()：
    那时 prev_obstacle_clearance 已被更新，clearance_delta 会变成 0。
    """
    D = max(float(de0), 1e-6)

    r_progress = cfg["progress_coef"] * (float(d_prev) - float(d_now)) / D
    r_distance = -cfg["distance_coef"] * float(d_now) / D
    r_step = -cfg["step_penalty"]

    r_collision = float(info.get("reward_obstacle_collision", 0.0))
    r_safety = float(info.get("reward_obstacle_safety_penalty", 0.0))

    if info.get("risk_guidance_active", False):
        gate = float(info.get("risk_guidance_gate", 0.0))
        if r_progress > 0.0:
            r_relax = -cfg["relax_coef"] * gate * r_progress
        else:
            r_relax = 0.0

        guidance_raw = (
            float(info.get("reward_obstacle_approach", 0.0)) +
            float(info.get("reward_obstacle_escape", 0.0)) +
            float(info.get("reward_clearance_recovery", 0.0)) +
            r_relax
        )
        r_guidance = float(np.clip(
            guidance_raw,
            -cfg["guidance_clip_neg"],
            cfg["guidance_clip_pos"]
        ))
    else:
        r_relax = 0.0
        guidance_raw = 0.0
        r_guidance = 0.0

    r_reach = cfg["reach_bonus"] if reached else 0.0
    r_fail = float(info.get("reward_fail_term", 0.0))

    total = (
        r_progress + r_distance + r_step +
        r_collision + r_safety + r_guidance +
        r_reach + r_fail
    )

    terms = {
        "low_progress": r_progress,
        "low_distance": r_distance,
        "low_step": r_step,
        "low_collision": r_collision,
        "low_safety": r_safety,
        "low_relax": r_relax,
        "low_guidance_raw": guidance_raw,
        "low_guidance": r_guidance,
        "low_reach": r_reach,
        "low_fail": r_fail
    }

    return float(total), terms


# =========================
# 子目标结束判定
# =========================
def option_end_reason(k, k_limit, reached, env_done, episode_timeout, risk_event):
    """
    优先级：环境终止 > 到达 > episode timeout > 满 K 步 > 风险中断
    返回 None 表示子目标继续执行。
    """
    if env_done:
        return "env_done"
    if reached:
        return "reached"
    if episode_timeout:
        return "timeout"
    if k >= k_limit:
        return "k_max"
    if risk_event:
        return "risk_interrupt"
    return None


OPTION_END_REASONS = ["env_done", "reached", "timeout", "k_max", "risk_interrupt"]


# =========================
# SMDP 优势估计（numpy 实现，便于独立测试）
# =========================
def compute_advantage_smdp(discounts, lmbda, td_delta, episode_ends):
    """
    A_t = δ_t + discounts[t]·λ·(1 - episode_ends[t])·A_{t+1}
    discounts 全部等于 γ 时，与原 compute_advantage() 完全一致。
    """
    disc = np.asarray(discounts, dtype=np.float64).reshape(-1)
    delta = np.asarray(td_delta, dtype=np.float64).reshape(-1)
    ends = np.asarray(episode_ends, dtype=np.float64).reshape(-1)

    if not (len(disc) == len(delta) == len(ends)):
        raise ValueError(
            f"compute_advantage_smdp 长度不一致：discounts={len(disc)}, "
            f"td_delta={len(delta)}, episode_ends={len(ends)}"
        )

    advantage = np.zeros_like(delta)
    gae = 0.0
    for t in reversed(range(len(delta))):
        mask = 1.0 - ends[t]
        gae = delta[t] + disc[t] * lmbda * mask * gae
        advantage[t] = gae
    return advantage


def make_high_transition_dict():
    """
    高层缓冲区：在 make_transition_dict() 的 7 个字段基础上增加
        discounts: γ^k，SMDP 折扣
        durations: k，子目标实际执行步数（只用于日志）
    """
    d = make_transition_dict()
    d["discounts"] = []
    d["durations"] = []
    d["masks"] = []
    return d


# =========================
# episode 统计：前半部分字段与 ppo_main_27 的 episode_log 一致
# =========================
class EpisodeTracker:
    def __init__(self, env, n_options):
        self.n_options = n_options

        self.ret = 0.0
        self.low_return = 0.0
        self.high_return = 0.0
        self.steps = 0

        self.success = False
        self.safe_success = False
        self.collision = False
        self.collision_count = 0
        self.terminal_reason = "not_terminal"
        self.final_distance = None

        self.target_x = float(env.xd)
        self.target_y = float(env.yd)
        self.target_z = float(env.zd)
        self.target_offset = float(math.sqrt(
            (env.xd - float(env.default_target_pos[0])) ** 2 +
            (env.yd - float(env.default_target_pos[1])) ** 2
        ))

        self.obstacle_level = env.current_obstacle_curriculum_level
        self.obstacle_phase = env.current_obstacle_phase
        base = env.current_obstacle_base_pos
        amp = env.current_obstacle_amp
        self.obstacle_base = [None, None, None] if base is None else [float(v) for v in base]
        self.obstacle_amp = [None, None, None] if amp is None else [float(v) for v in amp]
        self.obstacle_period = env.current_obstacle_period
        self.obstacle_radius = env.current_obstacle_radius

        # ===== 障碍物风险统计（与原日志一致）=====
        self.min_clearance = None
        self.min_center_dist = None
        self.danger_count = 0
        self.final_clearance = None

        self.near_count = 0
        self.ttc_count = 0
        self.near_sum = 0.0
        self.ttc_sum = 0.0
        self.safety_sum = 0.0
        self.min_ttc = None
        self.max_closing = None

        self.guid_sum = 0.0
        self.guid_raw_sum = 0.0
        self.relax_sum = 0.0
        self.recovery_sum = 0.0
        self.approach_sum = 0.0
        self.escape_sum = 0.0
        self.max_gate = 0.0
        self.gate_sum = 0.0
        self.gate_count = 0
        self.guid_active = 0

        # ===== 分层新增统计 =====
        self.option_counts = [0] * n_options
        self.n_decisions = 0
        self.option_lengths = []
        self.end_reason_counts = {r: 0 for r in OPTION_END_REASONS}
        self.n_adjacency_scaled = 0
        self.n_clipped = 0
        self.n_pushed = 0
        self.disps = []

    @staticmethod
    def _min(cur, v):
        return v if cur is None else min(cur, v)

    @staticmethod
    def _max(cur, v):
        return v if cur is None else max(cur, v)

    def on_decision(self, option, flags):
        self.n_decisions += 1
        self.option_counts[int(option)] += 1
        if flags.get("adjacency_scaled"):
            self.n_adjacency_scaled += 1
        if flags.get("clipped"):
            self.n_clipped += 1
        if flags.get("pushed"):
            self.n_pushed += 1

    def on_option_end(self, option, k, reason, option_reward):
        self.option_lengths.append(int(k))
        self.end_reason_counts[reason] = self.end_reason_counts.get(reason, 0) + 1
        self.high_return += float(option_reward)

    def on_step(self, info, reward_env, reward_low):
        self.steps += 1
        self.ret += float(reward_env)
        self.low_return += float(reward_low)

        if info.get("safe_success", False) or info.get("success", False):
            self.success = True
            self.safe_success = True
        if info.get("obstacle_collision", False):
            self.collision = True
            self.collision_count += 1

        self.final_distance = info["distance"]

        clearance = info.get("obstacle_clearance", None)
        center_dist = info.get("obstacle_center_dist", None)
        if clearance is not None:
            self.final_clearance = clearance
            self.min_clearance = self._min(self.min_clearance, clearance)
        if center_dist is not None:
            self.min_center_dist = self._min(self.min_center_dist, center_dist)
        if info.get("obstacle_in_danger_zone", False):
            self.danger_count += 1

        if info.get("obstacle_near_penalty_active", False):
            self.near_count += 1
        if info.get("obstacle_ttc_penalty_active", False):
            self.ttc_count += 1
        self.near_sum += float(info.get("reward_obstacle_near", 0.0))
        self.ttc_sum += float(info.get("reward_ttc", 0.0))
        self.safety_sum += float(info.get("reward_obstacle_safety_penalty", 0.0))

        self.guid_sum += float(info.get("reward_obstacle_guidance", 0.0))
        self.guid_raw_sum += float(info.get("reward_obstacle_guidance_raw", 0.0))
        self.relax_sum += float(info.get("reward_risk_progress_relax", 0.0))
        self.recovery_sum += float(info.get("reward_clearance_recovery", 0.0))
        self.approach_sum += float(info.get("reward_obstacle_approach", 0.0))
        self.escape_sum += float(info.get("reward_obstacle_escape", 0.0))

        gate = float(info.get("risk_guidance_gate", 0.0))
        self.max_gate = max(self.max_gate, gate)
        self.gate_sum += gate
        self.gate_count += 1
        if info.get("risk_guidance_active", False):
            self.guid_active += 1

        ttc = info.get("obstacle_ttc", None)
        if ttc is not None:
            self.min_ttc = self._min(self.min_ttc, ttc)
        closing = info.get("obstacle_closing_speed", None)
        if closing is not None:
            self.max_closing = self._max(self.max_closing, closing)

    def to_row(self, episode_number):
        n_opt = max(len(self.option_lengths), 1)
        row = {
            # ===== 与 ppo_main_27 episode_log 相同的字段 =====
            "episode": episode_number,
            "return": self.ret,
            "success": 1 if self.success else 0,
            "final_distance": self.final_distance,

            "target_x": self.target_x,
            "target_y": self.target_y,
            "target_z": self.target_z,
            "target_offset_xy_from_default": self.target_offset,

            "obstacle_curriculum_level": self.obstacle_level,
            "obstacle_phase": self.obstacle_phase,
            "obstacle_base_x": self.obstacle_base[0],
            "obstacle_base_y": self.obstacle_base[1],
            "obstacle_base_z": self.obstacle_base[2],
            "obstacle_amp_x": self.obstacle_amp[0],
            "obstacle_amp_y": self.obstacle_amp[1],
            "obstacle_amp_z": self.obstacle_amp[2],
            "obstacle_period": self.obstacle_period,
            "obstacle_radius": self.obstacle_radius,

            "near_penalty_count": self.near_count,
            "ttc_penalty_count": self.ttc_count,
            "near_penalty_sum": self.near_sum,
            "ttc_penalty_sum": self.ttc_sum,
            "safety_penalty_sum": self.safety_sum,
            "min_obstacle_ttc": self.min_ttc,
            "max_obstacle_closing_speed": self.max_closing,

            "risk_guidance_reward_sum": self.guid_sum,
            "risk_guidance_raw_sum": self.guid_raw_sum,
            "risk_progress_relax_sum": self.relax_sum,
            "clearance_recovery_sum": self.recovery_sum,
            "obstacle_approach_sum": self.approach_sum,
            "obstacle_escape_sum": self.escape_sum,
            "max_risk_guidance_gate": self.max_gate,
            "mean_risk_guidance_gate": (
                self.gate_sum / self.gate_count if self.gate_count > 0 else 0.0
            ),
            "risk_guidance_active_count": self.guid_active,
            "risk_guidance_active_ratio": self.guid_active / max(self.steps, 1),

            "min_obstacle_clearance": self.min_clearance,
            "min_obstacle_center_dist": self.min_center_dist,
            "danger_count": self.danger_count,
            "danger": 1 if self.danger_count > 0 else 0,
            "final_obstacle_clearance": self.final_clearance,

            "collision_count": self.collision_count,
            "collision": 1 if self.collision else 0,
            "safe_success": 1 if self.safe_success else 0,
            "terminal_reason": self.terminal_reason,

            # ===== 分层新增字段 =====
            # subgoal_reach_rate 只统计中间子目标的到达；到达终点记为 env_done（安全成功）
            "steps": self.steps,
            "n_high_decisions": self.n_decisions,
            "frac_option0": self.option_counts[0] / max(self.n_decisions, 1),
            "subgoal_reach_rate": self.end_reason_counts.get("reached", 0) / n_opt,
            "mean_option_len": float(np.mean(self.option_lengths)) if self.option_lengths else 0.0,
            "n_risk_interrupts": self.end_reason_counts.get("risk_interrupt", 0),
            "n_k_max": self.end_reason_counts.get("k_max", 0),
            "n_subgoal_adjacency_scaled": self.n_adjacency_scaled,
            "n_subgoal_clipped": self.n_clipped,
            "n_subgoal_pushed": self.n_pushed,
            "low_return": self.low_return,
            "high_return": self.high_return,
            "mean_step_displacement": float(np.mean(self.disps)) if self.disps else 0.0
        }
        for i in range(self.n_options):
            row[f"option_count_{i}"] = self.option_counts[i]
        return row


def make_trajectory_point(t, option, k, action, ee, subgoal, obstacle, clearance, dist_goal,
                          reward, collision, option_end):
    """轨迹中的一步（测试模式用）。t=0 为起点，此时还没有选项和动作"""
    def xyz(v):
        return [None, None, None] if v is None else [float(v[0]), float(v[1]), float(v[2])]

    ee_p, sg_p, ob_p = xyz(ee), xyz(subgoal), xyz(obstacle)
    return {
        "t": int(t),
        "option": None if option is None else int(option),
        "k_in_option": int(k),
        "action": action,
        "ee_x": ee_p[0], "ee_y": ee_p[1], "ee_z": ee_p[2],
        "subgoal_x": sg_p[0], "subgoal_y": sg_p[1], "subgoal_z": sg_p[2],
        "obstacle_x": ob_p[0], "obstacle_y": ob_p[1], "obstacle_z": ob_p[2],
        "clearance": None if clearance is None else float(clearance),
        "dist_goal": float(dist_goal),
        "reward": float(reward),
        "collision": bool(collision),
        "option_end": option_end
    }


# =========================
# 分层 episode 执行器
# =========================
class HRLRunner:
    def __init__(
            self,
            env,
            high_agent,
            low_agent,
            subgoal_space,
            hrl_cfg,
            episode_max_steps,
            high_gamma
    ):
        self.env = env
        self.high_agent = high_agent
        self.low_agent = low_agent
        self.subgoal_space = subgoal_space
        self.cfg = hrl_cfg
        self.max_steps = int(episode_max_steps)
        self.high_gamma = float(high_gamma)

        # 障碍物特征被遮蔽（全 0）时，不能用 state 还原障碍物位置，也不做风险判定
        self.obstacle_visible = bool(
            env.use_dynamic_obstacle and not env.mask_obstacle_features
        )

        self.low_reward_cfg = make_low_reward_cfg(env, hrl_cfg)
        self.r_sub = float(hrl_cfg["subgoal_reach_radius"])
        self.debug = bool(hrl_cfg.get("debug_checks", True))

        probs = np.asarray(hrl_cfg["scripted_option_probs"], dtype=np.float64)
        if probs.shape[0] != SubgoalSpace.N_OPTIONS or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError(f"scripted_option_probs 需要 10 个非负数，当前为 {probs.tolist()}")
        self.option_cdf = np.cumsum(probs / probs.sum())

        # 选项 0 时低层观测与 state 的最大差（等价性检验）
        self.max_abs_option0_diff = 0.0

    def _select_option(self, high_obs, mode):
        if mode == "fixed0":
            return 0, 0.0
        if mode == "scripted":
            r = random.random()
            idx = int(np.searchsorted(self.option_cdf, r, side="right"))
            return min(idx, SubgoalSpace.N_OPTIONS - 1), 0.0
        if mode == "policy":
            return self.high_agent.take_action(high_obs)
        if mode == "policy_greedy":
            return self.high_agent.predict_action(high_obs), 0.0
        raise ValueError(f"未知 high_mode: {mode}")

    def _select_action(self, low_obs, mode):
        if mode == "sample":
            return self.low_agent.take_action(low_obs)
        if mode == "greedy":
            return self.low_agent.predict_action(low_obs), 0.0
        raise ValueError(f"未知 low_mode: {mode}")

    def _option_step_limit(self, random_k):
        if random_k:
            lo, hi = self.cfg["option_steps_range"]
            return random.randint(int(lo), int(hi))
        return int(self.cfg["option_max_steps"])

    def run_episode(self, high_mode, low_mode="sample", high_buf=None, low_buf=None, random_k=False,
                    record=False):
        """
        跑一个完整 episode。
        high_buf / low_buf 为 None 时不收集该层样本。
        record=True 时把每一步的末端、子目标、障碍物位置记到 tracker.trajectory（测试模式画图用）。

        返回：tracker, 本 episode 新增高层样本数, 新增低层样本数
        """
        env = self.env

        state = env.reset()
        goal = np.array([env.xd, env.yd, env.zd], dtype=np.float64)
        de0 = max(float(env.de0), 1e-6)

        tracker = EpisodeTracker(env, SubgoalSpace.N_OPTIONS)

        steps = 0
        episode_done = False
        env_done = False
        info = {}

        ee_prev = ee_from_state(state, goal, de0)
        risk_prev = risk_flag_from_state(state, env, self.cfg, self.obstacle_visible)

        n_high_added = 0
        n_low_added = 0

        if record:
            tracker.trajectory = []
            obs0 = None
            if env.use_dynamic_obstacle:
                obs0, _ = env._get_obstacle_state()
            tracker.trajectory.append(make_trajectory_point(
                t=0, option=None, k=0, action=None, ee=ee_prev, subgoal=None,
                obstacle=obs0, clearance=None, dist_goal=float(np.linalg.norm(ee_prev - goal)),
                reward=0.0, collision=False, option_end=None
            ))

        while not episode_done:
            # ================= 高层决策 =================
            high_obs = build_high_obs(state, steps, self.max_steps)
            option, high_log_prob = self._select_option(high_obs, high_mode)
            option = int(option)

            ee_now = ee_from_state(state, goal, de0)
            obs_pos = (
                obstacle_from_state(state, ee_now, env.obstacle_pos_scale)
                if self.obstacle_visible else None
            )
            subgoal, sg_flags = self.subgoal_space.decode(option, ee_now, goal, obs_pos)
            k_limit = self._option_step_limit(random_k)
            tracker.on_decision(option, sg_flags)

            k = 0
            option_reward = 0.0       # 高层奖励：子目标执行期间原环境奖励的折扣和
            discount = 1.0            # 结束时等于 γ^k
            d_prev = float(np.linalg.norm(ee_now - subgoal))   # 换新子目标时重置
            pending_risk = False
            reason = None

            # ================= 低层执行 =================
            while reason is None:
                low_obs = build_low_obs(state, goal, subgoal, de0)

                if self.debug and option == 0:
                    diff = float(np.max(np.abs(
                        np.asarray(low_obs, dtype=np.float64) -
                        np.asarray(state, dtype=np.float64)
                    )))
                    self.max_abs_option0_diff = max(self.max_abs_option0_diff, diff)
                    if diff > 1e-9:
                        raise RuntimeError(
                            f"等价性检查失败：选项 0 时低层观测与 state 不一致，最大差 {diff:.3e}"
                        )

                action, low_log_prob = self._select_action(low_obs, low_mode)
                next_state, reward_env, env_done, info = env.step(action)
                steps += 1
                k += 1

                if self.debug and env.step_count != steps:
                    raise RuntimeError(
                        f"step_count 不同步：env.step_count={env.step_count}, 低层步数={steps}"
                    )

                ee_next = np.array([info["x"], info["y"], info["z"]], dtype=np.float64)
                tracker.disps.append(float(np.linalg.norm(ee_next - ee_prev)))
                ee_prev = ee_next

                d_now = float(np.linalg.norm(ee_next - subgoal))
                reached = (d_now <= self.r_sub) and (not info.get("obstacle_collision", False))
                episode_timeout = steps >= self.max_steps

                # 风险事件：上升沿记为待中断，至少执行 risk_min_hold 步后才触发；风险解除则取消
                risk_now = risk_flag_from_state(next_state, env, self.cfg, self.obstacle_visible)
                if risk_now and not risk_prev:
                    pending_risk = True
                if not risk_now:
                    pending_risk = False
                risk_event = bool(
                    self.cfg["use_risk_interrupt"] and
                    pending_risk and
                    k >= int(self.cfg["risk_min_hold"])
                )

                reason = option_end_reason(
                    k=k,
                    k_limit=k_limit,
                    reached=reached,
                    env_done=env_done,
                    episode_timeout=episode_timeout,
                    risk_event=risk_event
                )

                reward_low, _ = compute_low_reward(
                    info=info,
                    d_prev=d_prev,
                    d_now=d_now,
                    de0=de0,
                    reached=reached,
                    cfg=self.low_reward_cfg
                )

                if low_buf is not None:
                    # 关键：next_state 必须按“旧子目标”构造，满 K 步/风险中断时才能正确自举
                    next_low_obs = build_low_obs(next_state, goal, subgoal, de0)

                    low_buf["states"].append(low_obs)
                    low_buf["actions"].append(int(action))
                    low_buf["next_states"].append(next_low_obs)
                    low_buf["rewards"].append(float(reward_low))
                    # dones：真实终止（碰撞/越界/安全成功）或到达子目标，不自举
                    low_buf["dones"].append(bool(env_done or reached))
                    # episode_ends：子目标结束（含满 K 步、风险中断、timeout），GAE 不跨子目标
                    low_buf["episode_ends"].append(bool(reason is not None))
                    low_buf["log_probs"].append(float(low_log_prob))
                    n_low_added += 1

                option_reward += discount * float(reward_env)
                discount *= self.high_gamma

                tracker.on_step(info, reward_env, reward_low)

                if record:
                    obs_now = None
                    if info.get("obstacle_x") is not None:
                        obs_now = [info["obstacle_x"], info["obstacle_y"], info["obstacle_z"]]
                    tracker.trajectory.append(make_trajectory_point(
                        t=steps, option=option, k=k, action=int(action), ee=ee_next, subgoal=subgoal,
                        obstacle=obs_now, clearance=info.get("obstacle_clearance"),
                        dist_goal=float(np.linalg.norm(ee_next - goal)), reward=float(reward_env),
                        collision=bool(info.get("obstacle_collision", False)), option_end=reason
                    ))

                state = next_state
                d_prev = d_now
                risk_prev = risk_now

            # ================= 子目标结束 =================
            miss_penalty = float(self.cfg.get("miss_penalty", 0.0))
            if miss_penalty > 0.0 and option != 0 and reason in ("k_max", "risk_interrupt"):
                option_reward -= miss_penalty

            episode_done = bool(env_done or steps >= self.max_steps)
            tracker.on_option_end(option, k, reason, option_reward)

            if high_buf is not None:
                next_high_obs = build_high_obs(state, steps, self.max_steps)

                high_buf["states"].append(high_obs)
                high_buf["actions"].append(option)
                high_buf["next_states"].append(next_high_obs)
                high_buf["rewards"].append(float(option_reward))
                # 高层 dones：只有环境真实终止
                high_buf["dones"].append(bool(env_done))
                # 高层 episode_ends：环境终止或 250 步 timeout
                high_buf["episode_ends"].append(bool(episode_done))
                high_buf["log_probs"].append(float(high_log_prob))
                high_buf["discounts"].append(float(discount))
                high_buf["durations"].append(int(k))
                # HRL-7 旧 runner 不使用屏蔽，显式记录全 True 以兼容 PPO 新接口。
                if "masks" in high_buf:
                    high_buf["masks"].append([True] * SubgoalSpace.N_OPTIONS)
                n_high_added += 1

        if env_done:
            tracker.terminal_reason = info.get("terminal_reason", "env_done")
        else:
            tracker.terminal_reason = "timeout"

        return tracker, n_high_added, n_low_added


# =========================
# checkpoint 工具
# =========================
class HRLRunnerV2:
    """PT-HRL v2 五选项时机管理器，旧版 HRLRunner 保留兼容。"""
    def __init__(self, env, high_agent, low_agent, evaluator, cfg, max_steps):
        self.env = env
        self.high_agent = high_agent
        self.low_agent = low_agent
        self.evaluator = evaluator if evaluator is not None else OptionEvaluator()
        self.cfg = dict(PTHRL_CONFIG)
        if cfg:
            self.cfg.update(cfg)
        self.max_steps = int(max_steps)
        self.high_gamma = float(HIGH_REWARD_CFG["gamma_decision"])
        self.low_reward_cfg = make_low_reward_cfg(env, self.cfg)
        self.r_sub = float(self.cfg.get("subgoal_reach_radius", PTHRL_GEOM["success_radius"]))
        self.r_zone = float(self.cfg.get("R_zone", PTHRL_GEOM["R_zone"]))
        self.debug = bool(self.cfg.get("debug_checks", True))
        self.obstacle_visible = bool(env.use_dynamic_obstacle and not env.mask_obstacle_features)
        self.max_abs_option0_diff = 0.0

    def _initial_obstacle_history(self):
        if self.obstacle_visible:
            pos, _ = self.env._get_obstacle_state()
            if pos is not None:
                return np.asarray(pos, dtype=np.float64)
        return np.array([1e6, 1e6, 1e6], dtype=np.float64)

    @staticmethod
    def _safe_mask(mask):
        value = np.asarray(mask, dtype=bool).reshape(-1)
        if value.shape[0] != N_OPTIONS_V2:
            raise ValueError(f"PT-HRL mask 必须有 {N_OPTIONS_V2} 个元素")
        if not np.any(value):
            value[:] = True
        return value

    def _select_option(self, high_obs, ev, p, mode):
        mask = self._safe_mask(ev["mask"])
        valid = np.flatnonzero(mask)
        if mode == "always_go":
            return GO, 0.0
        if mode == "teacher":
            return int(teacher_policy(ev, p)), 0.0
        if mode == "teacher_eps":
            eps = float(self.cfg.get("teacher_epsilon", 0.10))
            if random.random() < eps:
                return int(random.choice(valid.tolist())), 0.0
            return int(teacher_policy(ev, p)), 0.0
        if mode == "random":
            return int(random.choice(valid.tolist())), 0.0
        if mode == "policy":
            return self.high_agent.take_action(high_obs, mask=mask)
        if mode == "policy_greedy":
            return self.high_agent.predict_action(high_obs, mask=mask), 0.0
        raise ValueError(f"未知 high_mode: {mode}")

    def _select_action(self, low_obs, mode):
        if mode == "sample":
            return self.low_agent.take_action(low_obs)
        if mode in ("greedy", "policy_greedy"):
            return self.low_agent.predict_action(low_obs), 0.0
        raise ValueError(f"未知 low_mode: {mode}")

    def _option_step_limit(self, option, random_k):
        if random_k:
            lo, hi = self.cfg.get("option_steps_range", [4, 30])
            return random.randint(int(lo), int(hi))
        return int(option_spec(option)["max_steps"])

    def _option_finished(self, option, k, d_now, arrival_seen, arrival_step, hold_count,
                        env_done, timeout):
        spec = option_spec(option)
        reached = d_now <= self.r_sub
        if env_done or timeout:
            return True, reached, arrival_seen, arrival_step, hold_count
        if reached and not arrival_seen:
            arrival_seen = True
            arrival_step = k
            hold_count = 1
        elif arrival_seen and reached:
            hold_count += 1
        if arrival_seen:
            if spec["after_reach"] is None:
                done = hold_count >= int(spec["min_hold"])
            else:
                done = (k - arrival_step) >= int(spec["after_reach"]) and hold_count >= int(spec["min_hold"])
            if done:
                return True, reached, arrival_seen, arrival_step, hold_count
        if k >= int(spec["max_steps"]):
            return True, reached, arrival_seen, arrival_step, hold_count
        return False, reached, arrival_seen, arrival_step, hold_count

    def run_episode(self, high_mode, low_mode="sample", high_buf=None, low_buf=None,
                    random_k=False, record=False):
        env = self.env
        state = env.reset()
        goal = np.array([env.xd, env.yd, env.zd], dtype=np.float64)
        de0 = max(float(env.de0), 1e-6)
        hist = ObstacleHistory()
        hist.reset(self._initial_obstacle_history())
        tracker = EpisodeTracker(env, N_OPTIONS_V2)
        if record:
            tracker.trajectory = []
        steps = 0
        episode_done = False
        env_done = False
        info = {}
        prev_option = GO
        n_high_added = 0
        n_low_added = 0
        ee_prev = ee_from_state(state, goal, de0)
        if record:
            obs0 = hist.last() if self.obstacle_visible else None
            tracker.trajectory.append(make_trajectory_point(
                0, None, 0, None, ee_prev, None, obs0, None,
                float(np.linalg.norm(ee_prev - goal)), 0.0, False, None
            ))

        while not episode_done:
            p = ee_from_state(state, goal, de0)
            dist_goal = float(np.linalg.norm(p - goal))
            engaged = dist_goal <= self.r_zone
            if engaged:
                ev = self.evaluator.evaluate(p, goal, hist)
                t_zone = max(self.r_zone - dist_goal, 0.0)
                high_obs = build_high_obs_v2(state, p, goal, steps, t_zone,
                                              prev_option, ev, self.max_steps)
                option, high_log_prob = self._select_option(high_obs, ev, p, high_mode)
                option = int(option)
                if not bool(ev["mask"][option]):
                    raise RuntimeError(f"high_mode={high_mode} 选择了被屏蔽的选项 {option}")
                subgoal = np.asarray(ev["points"][option], dtype=np.float64)
                decision_mask = [bool(v) for v in ev["mask"]]
                decision_high_obs = high_obs
                tracker.on_decision(option, {})
            else:
                option = GO
                high_log_prob = 0.0
                subgoal = goal.copy()
                decision_mask = [True] * N_OPTIONS_V2
                decision_high_obs = None

            k_limit = self._option_step_limit(option, random_k)
            d_prev = float(np.linalg.norm(p - subgoal))
            arrival_seen = False
            arrival_step = 0
            hold_count = 0
            option_reward = 0.0
            reason = None
            k = 0

            while reason is None and not episode_done:
                low_obs = build_low_obs(state, goal, subgoal, de0)
                if self.debug and option == GO:
                    diff = float(np.max(np.abs(np.asarray(low_obs) - np.asarray(state))))
                    self.max_abs_option0_diff = max(self.max_abs_option0_diff, diff)
                    if diff > 1e-9:
                        raise RuntimeError(f"always_go 时低层观测未保持 state，最大差 {diff:.3e}")
                action, low_log_prob = self._select_action(low_obs, low_mode)
                next_state, reward_env, env_done, info = env.step(action)
                steps += 1
                k += 1
                ee_next = np.array([info["x"], info["y"], info["z"]], dtype=np.float64)
                tracker.disps.append(float(np.linalg.norm(ee_next - ee_prev)))
                ee_prev = ee_next
                if self.obstacle_visible and info.get("obstacle_x") is not None:
                    hist.push(obstacle_pos_from_info(info))
                d_now = float(np.linalg.norm(ee_next - subgoal))
                timeout = steps >= self.max_steps
                reason_done, reached, arrival_seen, arrival_step, hold_count = self._option_finished(
                    option, k, d_now, arrival_seen, arrival_step, hold_count,
                    bool(env_done), bool(timeout)
                )
                first_arrival = bool(reached and arrival_seen and hold_count == 1)
                bonus = low_arrival_bonus(option, first_arrival, info)
                reward_low, _ = compute_low_reward_v2(
                    info, d_prev, d_now, de0, bonus, self.low_reward_cfg
                )
                if low_buf is not None:
                    next_low_obs = build_low_obs(next_state, goal, subgoal, de0)
                    low_buf["states"].append(low_obs)
                    low_buf["actions"].append(int(action))
                    low_buf["next_states"].append(next_low_obs)
                    low_buf["rewards"].append(float(reward_low))
                    low_buf["dones"].append(bool(env_done))
                    low_buf["episode_ends"].append(bool(reason_done or env_done or timeout))
                    low_buf["log_probs"].append(float(low_log_prob))
                    n_low_added += 1
                option_reward += high_step_reward(info, bool(timeout))
                tracker.on_step(info, reward_env, reward_low)
                if record:
                    obs_now = None
                    if info.get("obstacle_x") is not None:
                        obs_now = [info["obstacle_x"], info["obstacle_y"], info["obstacle_z"]]
                    tracker.trajectory.append(make_trajectory_point(
                        steps, option, k, int(action), ee_next, subgoal, obs_now,
                        info.get("obstacle_clearance"),
                        float(np.linalg.norm(ee_next - goal)), float(reward_env),
                        bool(info.get("obstacle_collision", False)),
                        reason if reason_done else None
                    ))
                state = next_state
                d_prev = d_now
                episode_done = bool(env_done or timeout)
                if reason_done:
                    reason = "env_done" if env_done else ("timeout" if timeout else ("reached" if reached else "k_max"))
                if episode_done and reason is None:
                    reason = "timeout" if timeout else "env_done"

            tracker.on_option_end(option, k, reason or "k_max", option_reward)
            if engaged and decision_high_obs is not None and high_buf is not None:
                next_p = ee_from_state(state, goal, de0)
                next_ev = self.evaluator.evaluate(next_p, goal, hist)
                next_high_obs = build_high_obs_v2(
                    state, next_p, goal, steps,
                    max(self.r_zone - float(np.linalg.norm(next_p - goal)), 0.0),
                    option, next_ev, self.max_steps
                )
                high_buf["states"].append(decision_high_obs)
                high_buf["actions"].append(option)
                high_buf["next_states"].append(next_high_obs)
                high_buf["rewards"].append(float(option_reward))
                high_buf["dones"].append(bool(env_done or steps >= self.max_steps))
                high_buf["episode_ends"].append(bool(episode_done))
                high_buf["log_probs"].append(float(high_log_prob))
                high_buf["discounts"].append(float(self.high_gamma))
                high_buf["durations"].append(int(k))
                high_buf["masks"].append(decision_mask)
                n_high_added += 1
            prev_option = option

        tracker.terminal_reason = info.get("terminal_reason", "timeout" if not env_done else "env_done")
        return tracker, n_high_added, n_low_added


def set_optimizer_lr(optimizer, lr):
    """加载优化器状态会把旧学习率一起恢复，必须在加载后显式重设"""
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def load_flat_actor_into(agent, path, device, load_critic=False):
    """
    从扁平 PPO checkpoint 加载低层参数。
    load_critic=True 时同时加载 critic：子目标到达奖励与环境成功奖励相同（都是 50）时，
    选项 0 的低层奖励与原环境奖励逐步相同，扁平 critic 正是选项 0 的价值函数。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到扁平 PPO checkpoint：\n{path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if "actor_state_dict" not in checkpoint:
        raise KeyError(
            f"扁平 checkpoint 中没有 actor_state_dict：{path}\n"
            f"实际包含的键：{list(checkpoint.keys())}"
        )

    try:
        agent.actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            f"扁平 actor 加载失败：{path}\n"
            f"常见原因：LOW_PPO_CONFIG['hidden_dim'] 与训练扁平模型时不同（ppo_main_27 为 1024），"
            f"或 PolicyNet 结构被改动。\n原始错误：{e}"
        ) from e

    if load_critic:
        if "critic_state_dict" not in checkpoint:
            raise KeyError(
                f"扁平 checkpoint 中没有 critic_state_dict：{path}\n"
                f"可以把 TRAIN_CONFIG['low_critic_from_flat'] 改成 False，改用新建的 critic。"
            )
        try:
            agent.critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                f"扁平 critic 加载失败：{path}\n"
                f"常见原因：LOW_PPO_CONFIG['hidden_dim'] 与训练扁平模型时不同（为 1024），"
                f"或 ValueNet 结构被改动。\n原始错误：{e}"
            ) from e

    return checkpoint


HRL_CHECKPOINT_LEVEL_KEYS = [
    "actor_state_dict",
    "critic_state_dict",
    "actor_optimizer_state_dict",
    "critic_optimizer_state_dict"
]


def build_hrl_checkpoint(high_agent, low_agent, extra):
    ckpt = {}
    is_pt_hrl = bool(
        high_agent is not None and
        getattr(high_agent.actor, "state_dim", None) == HIGH_OBS_DIM_V2 and
        getattr(high_agent.actor, "action_dim", None) == N_OPTIONS_V2
    )
    ckpt["version"] = "pt-hrl-v2" if is_pt_hrl else "hrl"
    if is_pt_hrl:
        ckpt["pthrl_config"] = copy.deepcopy(PTHRL_CONFIG)
        ckpt["pthrl_geom"] = copy.deepcopy(PTHRL_GEOM)
        ckpt["option_specs"] = copy.deepcopy(OPTION_SPECS)
    for prefix, agent in (("high", high_agent), ("low", low_agent)):
        ckpt[f"{prefix}_actor_state_dict"] = agent.actor.state_dict()
        ckpt[f"{prefix}_critic_state_dict"] = agent.critic.state_dict()
        ckpt[f"{prefix}_actor_optimizer_state_dict"] = agent.actor_optimizer.state_dict()
        ckpt[f"{prefix}_critic_optimizer_state_dict"] = agent.critic_optimizer.state_dict()
        ckpt[f"{prefix}_entropy_coef"] = float(agent.entropy_coef)
    ckpt.update(extra)
    return ckpt


def load_hrl_checkpoint(path, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到分层 checkpoint：\n{path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    missing = [
        f"{p}_{k}" for p in ("high", "low") for k in HRL_CHECKPOINT_LEVEL_KEYS
        if f"{p}_{k}" not in checkpoint
    ]
    if missing:
        raise KeyError(f"分层 checkpoint 缺少键：{missing}\n文件：{path}")
    return checkpoint


def apply_hrl_checkpoint(checkpoint, agent, prefix, load_actor, load_critic, load_optimizer, path):
    try:
        if load_actor:
            agent.actor.load_state_dict(checkpoint[f"{prefix}_actor_state_dict"], strict=True)
            if f"{prefix}_entropy_coef" in checkpoint:
                agent.entropy_coef = float(checkpoint[f"{prefix}_entropy_coef"])
        if load_critic:
            agent.critic.load_state_dict(checkpoint[f"{prefix}_critic_state_dict"], strict=True)
        if load_optimizer:
            agent.actor_optimizer.load_state_dict(checkpoint[f"{prefix}_actor_optimizer_state_dict"])
            agent.critic_optimizer.load_state_dict(checkpoint[f"{prefix}_critic_optimizer_state_dict"])
    except (RuntimeError, ValueError, KeyError) as e:
        raise RuntimeError(
            f"{prefix} 层参数加载失败：{path}\n"
            f"常见原因：hidden_dim 或观测维度与保存时不同。\n原始错误：{e}"
        ) from e


# =========================
# PPO 更新封装
# =========================
def perform_update(
        agent,
        buf,
        level,
        counters,
        update_log_list,
        total_episodes,
        reason,
        actor_trainable,
        new_buf_fn
):
    n = len(buf["states"])
    if n < 2:
        print(f"\n[{level}] 剩余样本数={n}，不足 2，跳过本次更新。")
        return buf

    if buf["episode_ends"] and not buf["episode_ends"][-1]:
        # 正常更新只在 episode 结束后触发；只有手动中断时才可能出现
        print(f"\n[{level}] 注意：缓冲区最后一条不是 episode 结束（多半是手动中断）。")

    agent.set_actor_trainable(actor_trainable)
    info = agent.update(buf)
    counters[level] += 1

    print(
        f"\n[{level}] PPO 更新 #{counters[level]}（{reason}）："
        f"samples={n}, actor_trainable={actor_trainable}, "
        f"entropy={info['entropy']:.3f}, target_entropy={info['target_entropy']:.3f}, "
        f"entropy_coef={info['entropy_coef']:.6f}, approx_kl={info['approx_kl']:.5f}, "
        f"clip_fraction={info['clip_fraction']:.3f}, "
        f"actor_loss={info['actor_loss']:.3f}, critic_loss={info['critic_loss']:.3f}"
    )

    update_log_list.append({
        "level": level,
        "update": counters[level],
        "update_reason": reason,
        "total_episodes": total_episodes,
        "samples": n,
        "actor_trainable": actor_trainable,

        "entropy": info["entropy"],
        "target_entropy": info["target_entropy"],
        "entropy_coef_before": info["entropy_coef_before"],
        "entropy_coef": info["entropy_coef"],

        "approx_kl": info["approx_kl"],
        "clip_fraction": info["clip_fraction"],
        "actor_loss": info["actor_loss"],
        "critic_loss": info["critic_loss"]
    })

    return new_buf_fn()


# =========================
# 固定种子评估（不收集样本，结束后恢复随机数状态）
# =========================
def evaluate(runner, n_episodes, seed, high_mode, low_mode, env_override=None):
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    safe = 0
    collision = 0
    steps = []
    old_env = runner.env
    if env_override is not None:
        runner.env = env_override
    try:
        for _ in range(n_episodes):
            tracker, _, _ = runner.run_episode(
                high_mode=high_mode,
                low_mode=low_mode,
                high_buf=None,
                low_buf=None,
                random_k=False
            )
            safe += 1 if tracker.safe_success else 0
            collision += 1 if tracker.collision else 0
            steps.append(tracker.steps)
    finally:
        runner.env = old_env
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)

    return {
        "eval_episodes": n_episodes,
        "safe_success_rate": safe / max(n_episodes, 1),
        "collision_rate": collision / max(n_episodes, 1),
        "mean_steps": float(np.mean(steps)) if steps else 0.0
    }


# =====================================================================
# 超参数与实验设置：以后主要只改这里
# =====================================================================

# =========================
# 运行设置
# =========================
SETTINGS = {
    # 实验编号：输出文件前缀 hrl{id}，模型为 saved_models/{id}_hrl_checkpoint.pth
    # 每次新训练换一个没用过的编号，否则会覆盖同编号的旧结果
    "current_exp_id": "6",

    # 低层初始化来源：../ppo_main_{flat_exp_id}/saved_models/{flat_exp_id}_checkpoint.pth
    "flat_exp_id": "26",
    "flat_folder_prefix": "ppo_main_",

    # 低层从之前的分层模型开始：填编号（例如 "4"，表示 saved_models/4_hrl_checkpoint.pth），
    # 或者填 saved_models 里的文件名（例如 "5_hrl_best.pth"）。
    # 会读取低层的 actor、critic、优化器，高层从零开始；
    # 子目标到达奖励自动沿用那次训练时的设置，保证低层任务定义不变。
    # HRL-7：用 test1 里测过的 5_hrl_best.pth（第 4000 轮的模型），配合 TRAIN_CONFIG['train_low'] = False 冻结低层
    # None 表示低层从扁平模型（flat_exp_id）开始
    "low_from_hrl_exp_id": "5_hrl_best.pth",

    # 续训（可选）：填之前某次分层训练的编号，例如 "5"。
    # 会从本文件夹的 saved_models/{编号}_hrl_checkpoint.pth 读取两层的全部参数和优化器，接着训练；
    # None 表示从扁平模型开始一次全新的训练
    "resume_exp_id": None,

    # None 时使用 TRAIN_CONFIG['num_episodes']
    "num_episodes": None,

    # None 时为本文件所在目录
    "script_dir": None,

    # True：使用 mock_robot，不连接仿真器（只用于自检）
    "use_mock_robot": False,

    "seed": 0,
    "save_model": True,

    # 对 TRAIN_CONFIG、HRL_CONFIG、两层 PPO 配置的局部覆盖
    "train_overrides": {},
    "hrl_overrides": {},
    "low_ppo_overrides": {},
    "high_ppo_overrides": {}
}

# True：只运行自检（mock_robot，不连接仿真器）
RUN_SELF_TEST = False


# =========================
# 测试设置：加载训练好的模型，只跑、不训练
# =========================
# True：运行测试模式（需要打开仿真器）；False：正常训练
RUN_TEST = False

# 常用的几组测试设置（HRL-7）。把 TEST_SETTINGS['preset'] 改成其中一个名字即可，
# 预设里的项会覆盖 TEST_SETTINGS 里的同名项；preset 设为 None 时完全按 TEST_SETTINGS 手动填写的内容测试
TEST_PRESETS = {
    # 训练前（约 6~8 分钟）：冻结的低层单独面对 guard 和 guard_hold 时的成功率，
    # 看看高层能帮忙的空间有多大；结果在 testcal/ 里，按级别看“分级别”工作表
    "before_train": {
        "test_id": "cal",
        "n_episodes": 400,
        "level_probs": {"guard": 0.5, "guard_hold": 0.5},
        "models": [
            {"name": "low_only", "type": "hrl_low_only", "file": "5_hrl_best.pth"}
        ]
    },
    # 训练后①：标准 5 级混合，场景与 test1 完全相同（看在常规任务上有没有变差）
    "after_train_standard": {
        "test_id": "2",
        "n_episodes": 500,
        "level_probs": None,
        "models": [
            {"name": "hrl6_best", "type": "hrl", "file": "6_hrl_best.pth"},
            {"name": "hrl6_best_greedy", "type": "hrl", "file": "6_hrl_best.pth", "high_mode": "greedy"},
            {"name": "low_only", "type": "hrl_low_only", "file": "5_hrl_best.pth"}
        ]
    },
    # 训练后②：只测 guard_hold（看高层在最需要它的场景里帮了多少）
    "after_train_guard_hold": {
        "test_id": "3",
        "n_episodes": 400,
        "level_probs": {"guard_hold": 1.0},
        "models": [
            {"name": "hrl6_best", "type": "hrl", "file": "6_hrl_best.pth"},
            {"name": "hrl6_best_greedy", "type": "hrl", "file": "6_hrl_best.pth", "high_mode": "greedy"},
            {"name": "low_only", "type": "hrl_low_only", "file": "5_hrl_best.pth"}
        ]
    }
}

TEST_SETTINGS = {
    # 使用哪一组预设（见上面的 TEST_PRESETS）；None 表示按下面手动填写的设置测试
    "preset": "before_train",

    # 测试编号：结果保存在本文件夹的 test{编号}/ 子文件夹里，换编号就不会覆盖之前的测试
    "test_id": "1",

    # 要测试的模型，按顺序逐个测；第一个是对比基准，其余模型都和它逐轮对比
    #   type = "hrl"          分层模型，高层和低层都用。
    #                         file 填 saved_models 里的文件名（如 "5_hrl_best.pth"），
    #                         或者只填训练编号（"5" 表示 5_hrl_checkpoint.pth，即训练结束时的模型）
    #   type = "hrl_low_only" 只用分层模型的低层，高层固定选“直达终点”（用来看高层到底帮了多少）
    #   type = "flat"         原来的扁平 PPO。file 填编号，如 "26" 表示 ../ppo_main_26/saved_models/26_checkpoint.pth
    #   file 也可以填完整路径，例如 r"C:\...\xxx.pth"（引号前加 r）
    #   name 是你给它起的名字，会出现在结果表格里，不能重复
    #   还可以给某个模型单独加 "high_mode" / "low_mode"，覆盖下面的全局设置
    "models": [
        {"name": "hrl5_best", "type": "hrl", "file": "5_hrl_best.pth"},
        {"name": "hrl5_best_low_only", "type": "hrl_low_only", "file": "5_hrl_best.pth"},
        {"name": "flat26", "type": "flat", "file": "26"},
        # {"name": "hrl5_final", "type": "hrl", "file": "5_hrl_checkpoint.pth"},
        # {"name": "hrl5_best_greedy", "type": "hrl", "file": "5_hrl_best.pth",
        #  "high_mode": "greedy", "low_mode": "greedy"},
    ],

    # 每个模型测多少轮；所有模型面对完全相同的场景（第 i 轮用种子 seed + i）
    "n_episodes": 500,
    "seed": 20261120,

    # 动作选择方式：sample = 按概率抽样（与训练时的评估相同）；greedy = 每次都选概率最大的
    "high_mode": "sample",
    "low_mode": "sample",

    # 只测某几种障碍物：None 表示与训练时相同的 5 级混合；
    # 例如 {"guard": 1.0} 只测终点封堵，{"guard": 0.5, "cross": 0.5} 两种各一半
    "level_probs": None,

    # 重放指定的几轮：填轮次编号列表（例如 [17, 203]，编号见 test 结果表格的 episode 列），
    # 种子相同所以场景完全相同，每一轮都会画图；None 表示正常跑 n_episodes 轮
    "replay_episodes": None,

    # 失败轮次最多画几张轨迹图（0 表示不画）
    "plot_failures": 10,

    # 轨迹保存：failures = 只保存有模型失败的轮次（该轮所有模型的轨迹都存，方便对照）；
    #           all = 全部保存；none = 不保存
    "save_trajectories": "failures",

    # 计算设备：auto = 有 GPU 就用 GPU；cpu = 强制用 CPU（测试只做前向计算，CPU 也够快）
    "device": "auto",

    # True：使用 mock_robot，不连接仿真器（只用于自检）
    "use_mock_robot": False,
    # None 时为本文件所在目录
    "script_dir": None
}


# =========================
# 训练设置：一次跑完，高层和低层从头到尾一起训练
# =========================
# HRL-7：低层沿用 5_hrl_best.pth 并冻结，只训练高层（高层从零开始）。
# 想回到两层一起训练：把 train_low 改成 True、train_level_probs 改成 None。
TRAIN_CONFIG = {
    "num_episodes": 6000,

    # 高层：policy = 按高层策略采样；低层：sample = 按低层策略采样
    "high_mode": "policy",
    "low_mode": "sample",

    # 是否训练这一层。HRL-7：低层冻结（False），只训练高层
    "train_high": True,
    "train_low": False,

    # 训练时的障碍物级别概率（None 表示用 obstacle_config 里的标准 5 级混合）。
    # HRL-7：多放终点封堵类场景，让高层有足够多“需要它出手”的机会；easy/medium 留一点，让高层也学会“没必要就直达”
    "train_level_probs": {
        "easy": 0.05,
        "medium": 0.10,
        "hard": 0.15,
        "cross": 0.15,
        "guard": 0.25,
        "guard_hold": 0.30
    },

    # True：每个子目标的最长步数 K 在 option_steps_range 内随机（HiPPO 做法）
    "random_option_steps": True,

    # True：低层 critic 也从扁平模型加载（推荐）；False：新建 critic
    "low_critic_from_flat": True,

    # 低层前几次更新只训练 critic、不动 actor（续训时自动设为 0）。
    # 沿用扁平 critic 时它已经会估计价值，设为 0；改用新建 critic 时建议设为 5
    "low_critic_warmup_updates": 0,

    # 低层 actor 学习率；None 表示使用 LOW_PPO_CONFIG['actor_lr']（1e-4）
    "low_actor_lr": 5e-5,

    # 每隔多少轮用固定种子评估一次，并保存评估成绩最好的模型；0 表示不评估
    "eval_interval": 500
}


# =========================
# 环境基础参数（与 ppo_main_27 相同）
# =========================
up = 90
down = -10
episode_max_steps = 250
use_state_norm = True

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
    # HRL-2：改用多级课程。easy/medium/hard 参数不变，新增 cross（快速横穿）和 guard（终点封堵）
    "obstacle_param_curriculum_mode": "multi_level",

    "obstacle_param_curriculum_config": {
        "level_probs": {
            "easy": 0.10,
            "medium": 0.15,
            "hard": 0.25,
            "cross": 0.25,
            "guard": 0.25
        },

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
        },

        # ===== HRL-2 新增：cross，快速横穿路径 =====
        # 放在路径中段，垂直于路径来回运动（±30° 扰动），比 hard 更快，竖直方向也有起伏
        "cross": {
            "alpha_range": [0.35, 0.75],
            "offset_x_range": [-5.0, 5.0],
            "offset_y_range": [-5.0, 5.0],
            "offset_z_range": [-5.0, 5.0],

            "motion_dir": "perpendicular",
            "dir_jitter_deg_range": [-30.0, 30.0],
            "amp_h_range": [30.0, 48.0],
            "amp_z_range": [6.0, 14.0],

            "period_range": [36.0, 60.0],

            "workspace_bounds": {
                "x": [-180.0, 180.0],
                "y": [-180.0, 180.0],
                "z": [-345.0, -271.0]
            },
            "boundary_margin": 2.0
        },

        # ===== HRL-7 新增：guard_hold，慢速压住终点（标准混合里概率为 0，只在训练和专项测试中使用）=====
        # 比 guard 更靠近终点、幅值更小、周期更长：终点被压住的时间约占 46%，最长一次约 23 步。
        # 脚本验算（2000 个场景）：直线冲过去只有 38% 能成功；沿直线“前进/原地等/后退”能到 76%；
        # 先到侧面 30 mm 处等、再切入能到 97.5%。也就是说它可解，但需要“先退开等待或绕到侧面”这种长时间决策
        "guard_hold": {
            "alpha_range": [0.97, 1.0],
            "offset_x_range": [-3.0, 3.0],
            "offset_y_range": [-3.0, 3.0],
            "offset_z_range": [-4.0, 0.0],

            "motion_dir": "random_h",
            "amp_h_range": [14.0, 22.0],
            "amp_z_range": [0.0, 2.0],

            "period_range": [80.0, 110.0],

            "workspace_bounds": {
                "x": [-180.0, 180.0],
                "y": [-180.0, 180.0],
                "z": [-345.0, -271.0]
            },
            "boundary_margin": 2.0
        },

        # ===== HRL-2 新增：guard，终点封堵 =====
        # 放在终点附近，沿随机水平方向来回运动，周期性地压住终点；
        # 末端需要等障碍物离开再进去，或者从侧面切入
        "guard": {
            "alpha_range": [0.92, 1.0],
            "offset_x_range": [-6.0, 6.0],
            "offset_y_range": [-6.0, 6.0],
            "offset_z_range": [-6.0, 0.0],

            "motion_dir": "random_h",
            "amp_h_range": [18.0, 35.0],
            "amp_z_range": [0.0, 6.0],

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


# =========================
# 分层参数
# =========================
HRL_CONFIG = {
    # 子目标最长执行步数 K；随机时在 option_steps_range 内均匀采样
    "option_max_steps": 10,
    "option_steps_range": [6, 14],

    # δ：单步末端位移中位数。先运行 stage0，把打印出的建议值填在这里
    "step_displacement": 3.453,

    # 子目标距离系数（乘以 K·δ）
    "rho_forward": 0.6,
    "rho_lateral": 0.5,
    "rho_back": 0.4,
    "rho_max": 0.8,

    "subgoal_reach_radius": 5.0,      # 与 success_radius 一致
    # 低层到达子目标奖励（所有子目标相同）。HRL-4：10 → 50，与环境安全成功奖励相同，
    # 这样选项 0 时低层奖励与原环境奖励逐步相同，扁平 critic 可以直接沿用，
    # 低层面对的“到达 vs 碰撞”权衡也和扁平策略训练时一致
    "subgoal_reach_bonus": 50.0,

    # 子目标边界：z 下限 -345，不从障碍物下方绕行
    "subgoal_bounds": {
        "x": [-130.0, 130.0],
        "y": [-130.0, 130.0],
        "z": [-345.0, -271.0]
    },
    "obstacle_push_margin": 5.0,

    # 风险事件中断
    "use_risk_interrupt": True,
    "risk_clearance": 25.0,
    "risk_ttc": 8.0,
    "risk_min_hold": 3,

    # 子目标未到达且非选项 0 时给高层的额外惩罚（0 为关闭）
    "miss_penalty": 0.0,

    # 阶段 1 脚本采样概率：30% 直达，60% 绕行（8 个方向平分），10% 退避
    "scripted_option_probs": [0.30] + [0.60 / 8.0] * 8 + [0.10],

    # 更新阈值：都只在 episode 结束后检查
    "low_rollout_steps": 2048,
    "high_rollout_decisions": 256,

    # 评估
    "eval_episodes": 200,
    "eval_seed": 12345,
    "eval_high_mode": "policy",
    "eval_low_mode": "sample",

    # 运行时断言：选项 0 等价性、step_count 同步
    "debug_checks": True
}


# =========================
# 两层 PPO 参数
# =========================
# =========================
# PT-HRL v2 配置
# =========================
PTHRL_CONFIG = {
    "R_zone": float(PTHRL_GEOM["R_zone"]),
    "teacher_epsilon": 0.10,
    "use_forecast": True,
    "high_reward": "outcome",
    "high_init": "bc",
    "teacher_eps": 0.10,
    "debug_checks": True,
    "subgoal_reach_bonus": 0.0,
}
PTHRL_HIGH_PPO_CONFIG = {
    "hidden_dim": 256, "actor_lr": 3e-4, "critic_lr": 1e-3,
    "lmbda": 0.95, "epochs": 8, "eps": 0.2,
    "gamma": float(HIGH_REWARD_CFG["gamma_decision"]),
    "entropy_coef": 0.01, "adaptive_entropy": False,
    "entropy_coef_min": 0.01, "entropy_coef_max": 0.01,
    "target_entropy_ratio": 0.40, "entropy_adapt_lr": 0.0,
}

LOW_PPO_CONFIG = {
    # hidden_dim 必须与扁平模型一致才能加载
    "hidden_dim": 1024,
    "actor_lr": 1e-4,
    "critic_lr": 5e-4,
    "lmbda": 0.95,
    "epochs": 3,
    "eps": 0.2,
    "gamma": 0.95,
    "entropy_coef": 0.01,
    "adaptive_entropy": True,
    "entropy_coef_min": 1e-4,
    "entropy_coef_max": 0.02,
    "target_entropy_ratio": 0.40,
    "entropy_adapt_lr": 0.02
}

HIGH_PPO_CONFIG = {
    "hidden_dim": 256,
    # HRL-7：1e-4 → 3e-4，每次更新 4 → 8 轮。第 5 次训练每次更新的 approx_kl 只有约 1e-4、
    # clip_fraction 为 0，高层每次几乎不动，只能靠长期累积慢慢滑向“一律直达”
    "actor_lr": 3e-4,
    "critic_lr": 1e-3,
    "lmbda": 0.95,
    "epochs": 8,
    "eps": 0.2,
    # 每个低层步的折扣；高层 SMDP 折扣为 gamma^k
    "gamma": 0.95,

    # ===== 熵（HRL-7 重新设计）=====
    # 第 5 次训练的问题：一开始熵（2.30）远高于目标（0.69），熵系数被一路调低，
    # 70 次更新后只剩 0.0004；等熵真的掉到目标以下，系数要从 0.0004 慢慢往回涨，已经来不及，熵塌到 0.1。
    # 现在：系数下限 0.01（不会先掉光）、上限 0.1（熵过低时有足够的拉力）、
    # 调节速度 1.0（熵比目标低 0.3 时约 5 次更新翻倍；0.5 时要 10 次以上，跟不上熵的下降）
    "entropy_coef": 0.02,
    "adaptive_entropy": True,
    "entropy_coef_min": 0.01,
    "entropy_coef_max": 0.1,
    "entropy_adapt_lr": 1.0,
    # 目标熵 = 比例 × ln10。比例从 target_entropy_ratio 线性降到 target_entropy_ratio_end，
    # 在训练的前 target_entropy_schedule_frac（80%）内完成，之后保持不变。
    # 0.5 大约相当于 70% 选直达、其余 9 个选项分 30%；0.2 大约相当于 93% 选直达
    # target_entropy_ratio_end 设为 None 时目标熵固定不变
    "target_entropy_ratio": 0.5,
    "target_entropy_ratio_end": 0.2,
    "target_entropy_schedule_frac": 0.8
}


def make_env(obstacle_cfg=None):
    """obstacle_cfg 为 None 时使用上面的 obstacle_config（测试模式可以传入修改过的副本）"""
    return DeltaEnv(
        up=up,
        down=down,
        episode_max_steps=episode_max_steps,
        use_state_norm=use_state_norm,
        **reward_config,
        **target_config,
        **(obstacle_config if obstacle_cfg is None else obstacle_cfg)
    )


def make_ppo(state_dim, action_dim, base_dim, cfg, device):
    return PPO(
        state_dim=state_dim,
        hidden_dim=cfg["hidden_dim"],
        action_dim=action_dim,
        actor_lr=cfg["actor_lr"],
        critic_lr=cfg["critic_lr"],
        lmbda=cfg["lmbda"],
        epochs=cfg["epochs"],
        eps=cfg["eps"],
        gamma=cfg["gamma"],
        device=device,
        entropy_coef=cfg["entropy_coef"],
        adaptive_entropy=cfg["adaptive_entropy"],
        entropy_coef_min=cfg["entropy_coef_min"],
        entropy_coef_max=cfg["entropy_coef_max"],
        target_entropy_ratio=cfg["target_entropy_ratio"],
        entropy_adapt_lr=cfg["entropy_adapt_lr"],
        base_dim=base_dim
    )


def hrl_checkpoint_path(model_save_dir, ref):
    """ref 可以是训练编号（"5" → 5_hrl_checkpoint.pth）、saved_models 里的文件名（"5_hrl_best.pth"）或完整路径"""
    ref = str(ref).strip()
    if os.path.isabs(ref):
        return ref
    if ref.lower().endswith(".pth"):
        return os.path.join(model_save_dir, ref)
    return os.path.join(model_save_dir, f"{ref}_hrl_checkpoint.pth")


def apply_level_probs(obs_cfg, level_probs, where):
    """把障碍物级别概率写进 obs_cfg（副本），并检查级别名是否存在"""
    if level_probs is None:
        return obs_cfg
    if obs_cfg.get("obstacle_param_curriculum_mode") != "multi_level":
        raise ValueError(f"{where} 只能在障碍物课程为 multi_level 时使用")
    curr = obs_cfg["obstacle_param_curriculum_config"]
    avail = [k for k in curr if k != "level_probs"]
    unknown = [k for k in level_probs if k not in avail]
    if unknown:
        raise ValueError(f"{where} 里有不存在的级别 {unknown}，可选：{avail}")
    probs = {k: float(v) for k, v in level_probs.items()}
    if any(v < 0 for v in probs.values()) or sum(probs.values()) <= 0:
        raise ValueError(f"{where} 需要非负概率且总和大于 0，当前为 {level_probs}")
    curr["level_probs"] = probs
    return obs_cfg


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    return obj


# =====================================================================
# 主训练流程
# =====================================================================
def main(overrides=None):
    global USE_MOCK_ROBOT

    S = copy.deepcopy(SETTINGS)
    if overrides:
        S.update(copy.deepcopy(overrides))

    USE_MOCK_ROBOT = bool(S["use_mock_robot"])

    preset = copy.deepcopy(TRAIN_CONFIG)
    preset.update(S.get("train_overrides") or {})

    hrl_cfg = copy.deepcopy(HRL_CONFIG)
    hrl_cfg.update(S.get("hrl_overrides") or {})

    low_cfg = copy.deepcopy(LOW_PPO_CONFIG)
    low_cfg.update(S.get("low_ppo_overrides") or {})
    if preset.get("low_actor_lr") is not None:
        low_cfg["actor_lr"] = float(preset["low_actor_lr"])

    high_cfg = copy.deepcopy(HIGH_PPO_CONFIG)
    high_cfg.update(S.get("high_ppo_overrides") or {})

    num_episodes = int(S["num_episodes"] or preset["num_episodes"])

    if preset["high_mode"] != "fixed0" and hrl_cfg["step_displacement"] is None:
        raise ValueError(
            "需要 δ（HRL_CONFIG['step_displacement']，单步末端位移）。"
            "之前用 26 版扁平模型实测为 3.453，请填入这个值。"
        )

    if not use_state_norm:
        raise ValueError("分层版本依赖 use_state_norm=True（低层观测由归一化 state 变换得到）")

    # =========================
    # 路径
    # =========================
    current_dir = S["script_dir"] or os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(current_dir, ".."))
    output_dir = current_dir
    os.makedirs(output_dir, exist_ok=True)

    exp_id = str(S["current_exp_id"])
    prefix = f"hrl{exp_id}"

    def out_path(filename):
        return os.path.join(output_dir, filename)

    config_path = out_path(f"{prefix}_config.json")
    success_record_path = out_path(f"{prefix}_success_record.json")
    episode_log_path = out_path(f"{prefix}_episode_log.xlsx")
    update_log_path = out_path(f"{prefix}_update_log.xlsx")
    excel_file = f"{prefix}_return.xlsx"

    model_save_dir = os.path.join(current_dir, "saved_models")
    checkpoint_path = os.path.join(model_save_dir, f"{exp_id}_hrl_checkpoint.pth")
    best_checkpoint_path = os.path.join(model_save_dir, f"{exp_id}_hrl_best.pth")

    flat_exp_id = str(S["flat_exp_id"])
    flat_checkpoint_path = os.path.join(
        project_dir,
        f"{S['flat_folder_prefix']}{flat_exp_id}",
        "saved_models",
        f"{flat_exp_id}_checkpoint.pth"
    )

    # 续训：从本文件夹 saved_models/{编号}_hrl_checkpoint.pth 读取两层参数
    resume_id = S.get("resume_exp_id")
    resume_path = None
    if resume_id is not None:
        resume_id = str(resume_id)
        resume_path = hrl_checkpoint_path(model_save_dir, resume_id)
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(
                f"找不到续训用的分层 checkpoint：\n{resume_path}\n"
                f"请检查 resume_exp_id 是否填对、那次训练是否保存了模型。"
            )
        if os.path.abspath(resume_path) == os.path.abspath(checkpoint_path):
            print(
                f"注意：resume_exp_id 与 current_exp_id 相同（{exp_id}），"
                f"本次结束时会覆盖原来的 checkpoint 和日志。"
            )

    # 低层从之前的分层模型开始：从本文件夹 saved_models/{编号}_hrl_checkpoint.pth 读取低层
    low_hrl_id = S.get("low_from_hrl_exp_id")
    low_hrl_path = None
    if low_hrl_id is not None:
        if resume_path is not None:
            raise ValueError(
                "resume_exp_id（两层一起续训）和 low_from_hrl_exp_id（只沿用低层）只能填一个，"
                "另一个请设为 None。"
            )
        low_hrl_id = str(low_hrl_id)
        low_hrl_path = hrl_checkpoint_path(model_save_dir, low_hrl_id)
        if not os.path.isfile(low_hrl_path):
            raise FileNotFoundError(
                f"找不到低层要沿用的分层 checkpoint：\n{low_hrl_path}\n"
                f"请检查 low_from_hrl_exp_id 是否填对；想从扁平模型开始就设为 None。"
            )

    obs_cfg = apply_level_probs(
        copy.deepcopy(obstacle_config), preset.get("train_level_probs"), "TRAIN_CONFIG['train_level_probs']"
    )

    if preset["train_low"] and preset["train_high"]:
        print("训练方式：一次跑完，高层和低层一起训练")
    elif preset["train_high"]:
        print("训练方式：低层冻结，只训练高层")
    elif preset["train_low"]:
        print("训练方式：高层不训练，只训练低层")
    else:
        print("注意：train_high 和 train_low 都是 False，本次只运行、不更新任何网络")
    print("障碍物级别概率：", obs_cfg["obstacle_param_curriculum_config"].get("level_probs"))
    print("统一输出目录 output_dir：", output_dir)

    # =========================
    # 环境与智能体
    # =========================
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    env = make_env(obs_cfg)

    random.seed(S["seed"])
    np.random.seed(S["seed"])
    torch.manual_seed(S["seed"])

    low_agent = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, low_cfg, device)
    high_agent = make_ppo(HIGH_OBS_DIM, SubgoalSpace.N_OPTIONS, HIGH_BASE_DIM, high_cfg, device)

    # =========================
    # 加载参数（说明由实际开关自动生成）
    # =========================
    load_notes = []
    if low_hrl_path is not None:
        low_checkpoint = load_hrl_checkpoint(low_hrl_path, device)
        old_cfg = (low_checkpoint.get("run_config") or {}).get("hrl_config", {})
        # 低层任务定义要和那次训练一致：到达奖励直接沿用，其余关键设置不同时提醒
        old_bonus = old_cfg.get("subgoal_reach_bonus")
        if old_bonus is not None and float(old_bonus) != float(hrl_cfg["subgoal_reach_bonus"]):
            print(
                f"子目标到达奖励沿用 低层来源模型（{low_hrl_id}）训练时的 {float(old_bonus)}"
                f"（HRL_CONFIG 里的默认值 {hrl_cfg['subgoal_reach_bonus']} 用于从扁平模型开始的训练）"
            )
            hrl_cfg["subgoal_reach_bonus"] = float(old_bonus)
        for key in ("option_max_steps", "option_steps_range", "step_displacement",
                    "subgoal_bounds", "subgoal_reach_radius"):
            if key in old_cfg and old_cfg[key] != hrl_cfg[key]:
                print(f"注意：{key} 与低层来源模型（{low_hrl_id}）训练时不同（原来 {old_cfg[key]}，当前 {hrl_cfg[key]}）")
        apply_hrl_checkpoint(
            low_checkpoint, low_agent, "low",
            load_actor=True, load_critic=True, load_optimizer=True,
            path=low_hrl_path
        )
        load_notes.append(f"低层 actor、critic、优化器来自分层模型 {low_hrl_path}")
        load_notes.append("高层从零初始化")
        # critic 已经训练过，不再预热
        low_warmup_updates = 0
    elif resume_path is None:
        critic_from_flat = bool(preset.get("low_critic_from_flat", False))
        load_flat_actor_into(low_agent, flat_checkpoint_path, device, load_critic=critic_from_flat)
        if critic_from_flat:
            load_notes.append(f"低层 actor 和 critic 都来自扁平模型 {flat_checkpoint_path}；低层优化器为新建")
        else:
            load_notes.append(f"低层 actor 来自扁平模型 {flat_checkpoint_path}；低层 critic 和优化器为新建")
        load_notes.append("高层从零初始化")
        low_warmup_updates = int(preset["low_critic_warmup_updates"])
    else:
        resume_checkpoint = load_hrl_checkpoint(resume_path, device)
        old_cfg = (resume_checkpoint.get("run_config") or {}).get("hrl_config", {})
        for key in ("option_max_steps", "step_displacement", "subgoal_bounds"):
            if key in old_cfg and old_cfg[key] != hrl_cfg[key]:
                print(f"注意：{key} 与续训来源不同（原来 {old_cfg[key]}，当前 {hrl_cfg[key]}）")
        for level, agent in (("low", low_agent), ("high", high_agent)):
            apply_hrl_checkpoint(
                resume_checkpoint, agent, level,
                load_actor=True, load_critic=True, load_optimizer=True,
                path=resume_path
            )
        load_notes.append(f"续训：高层和低层的 actor、critic、优化器都来自 {resume_path}")
        # critic 已经训练过，不再预热
        low_warmup_updates = 0

    # 从 checkpoint 恢复的熵系数可能不在本次配置的上下限内（例如第 5 次训练结束时高层只有 0.003）
    low_agent.clamp_entropy_coef()
    high_agent.clamp_entropy_coef()

    # 加载优化器后显式重设学习率，保证本次配置生效
    set_optimizer_lr(low_agent.actor_optimizer, low_cfg["actor_lr"])
    set_optimizer_lr(low_agent.critic_optimizer, low_cfg["critic_lr"])
    set_optimizer_lr(high_agent.actor_optimizer, high_cfg["actor_lr"])
    set_optimizer_lr(high_agent.critic_optimizer, high_cfg["critic_lr"])

    if not preset["train_low"]:
        load_notes.append("低层冻结：本次训练不更新低层")
    if not preset["train_high"]:
        load_notes.append("高层不训练")
    for note in load_notes:
        print(note)

    collision_radius = (
        float(env.ee_radius) +
        float(env.default_obstacle_radius) +
        float(env.safety_margin)
    )
    subgoal_space = SubgoalSpace(hrl_cfg, collision_radius=collision_radius)

    runner = HRLRunner(
        env=env,
        high_agent=high_agent,
        low_agent=low_agent,
        subgoal_space=subgoal_space,
        hrl_cfg=hrl_cfg,
        episode_max_steps=episode_max_steps,
        high_gamma=high_cfg["gamma"]
    )

    # =========================
    # 保存本次配置
    # =========================
    run_config = {
        "mode": "joint",
        "settings": S,
        "train_config": preset,
        "num_episodes": num_episodes,
        "hrl_config": hrl_cfg,
        "low_ppo_config": low_cfg,
        "high_ppo_config": high_cfg,
        "dims": {
            "low_obs_dim": LOW_OBS_DIM,
            "high_obs_dim": HIGH_OBS_DIM,
            "high_base_dim": HIGH_BASE_DIM,
            "n_low_actions": N_LOW_ACTIONS,
            "n_options": SubgoalSpace.N_OPTIONS
        },
        "subgoal_space": subgoal_space.config_dict(),
        "up": up,
        "down": down,
        "episode_max_steps": episode_max_steps,
        "use_state_norm": use_state_norm,
        "reward_config": reward_config,
        "target_config": target_config,
        "obstacle_config": obs_cfg,
        "paths": {
            "output_dir": output_dir,
            "config_path": config_path,
            "success_record_path": success_record_path,
            "episode_log_path": episode_log_path,
            "update_log_path": update_log_path,
            "checkpoint_path": checkpoint_path,
            "best_checkpoint_path": best_checkpoint_path,
            "flat_checkpoint_path": flat_checkpoint_path,
            "low_from_hrl_path": low_hrl_path,
            "resume_path": resume_path
        },
        "load_notes": load_notes
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(run_config), f, ensure_ascii=False, indent=4)
    print("本次训练配置已保存为：", config_path)

    # =========================
    # 训练循环
    # =========================
    start_time = time.time()

    low_buf = make_transition_dict()
    high_buf = make_high_transition_dict()
    counters = {"high": 0, "low": 0}

    rows = []
    return_list = []
    update_log_list = []
    disps_all = []
    eval_history = []
    best_eval_rate = None

    training_finished_cleanly = False
    training_interrupted = False

    def low_actor_trainable():
        return counters["low"] >= low_warmup_updates

    def high_target_ratio(episodes_done):
        """高层目标熵比例：从 target_entropy_ratio 线性降到 target_entropy_ratio_end"""
        start_ratio = float(high_cfg["target_entropy_ratio"])
        end_ratio = high_cfg.get("target_entropy_ratio_end")
        if end_ratio is None:
            return start_ratio
        span = max(1.0, float(high_cfg.get("target_entropy_schedule_frac", 0.8)) * num_episodes)
        frac = min(1.0, episodes_done / span)
        return start_ratio + (float(end_ratio) - start_ratio) * frac

    try:
        with tqdm(total=num_episodes, desc="HRL 训练") as pbar:
            for ep in range(num_episodes):
                episode_number = ep + 1

                tracker, _, _ = runner.run_episode(
                    high_mode=preset["high_mode"],
                    low_mode=preset["low_mode"],
                    high_buf=high_buf if preset["train_high"] else None,
                    low_buf=low_buf if preset["train_low"] else None,
                    random_k=bool(preset["random_option_steps"])
                )

                row = tracker.to_row(episode_number)
                rows.append(row)
                return_list.append(row["return"])
                disps_all.extend(tracker.disps)

                # ===== 只在 episode 结束后检查是否更新 =====
                if preset["train_low"] and len(low_buf["states"]) >= int(hrl_cfg["low_rollout_steps"]):
                    low_buf = perform_update(
                        agent=low_agent, buf=low_buf, level="low",
                        counters=counters, update_log_list=update_log_list,
                        total_episodes=episode_number, reason="regular",
                        actor_trainable=low_actor_trainable(),
                        new_buf_fn=make_transition_dict
                    )

                if preset["train_high"] and len(high_buf["states"]) >= int(hrl_cfg["high_rollout_decisions"]):
                    high_agent.set_target_entropy_ratio(high_target_ratio(episode_number))
                    high_buf = perform_update(
                        agent=high_agent, buf=high_buf, level="high",
                        counters=counters, update_log_list=update_log_list,
                        total_episodes=episode_number, reason="regular",
                        actor_trainable=True,
                        new_buf_fn=make_high_transition_dict
                    )

                # ===== 固定种子评估 =====
                eval_interval = int(preset.get("eval_interval") or 0)
                if eval_interval > 0 and episode_number % eval_interval == 0:
                    result = evaluate(
                        runner,
                        n_episodes=int(hrl_cfg["eval_episodes"]),
                        seed=int(hrl_cfg["eval_seed"]),
                        high_mode=hrl_cfg["eval_high_mode"],
                        low_mode=hrl_cfg["eval_low_mode"]
                    )
                    result["episode"] = episode_number
                    eval_history.append(result)
                    print(f"\n评估 @episode {episode_number}：{result}")

                    # 成绩持平时也更新为较新的模型（训练得更久）
                    if S["save_model"] and (
                            best_eval_rate is None or result["safe_success_rate"] >= best_eval_rate
                    ):
                        best_eval_rate = result["safe_success_rate"]
                        os.makedirs(model_save_dir, exist_ok=True)
                        torch.save(build_hrl_checkpoint(high_agent, low_agent, {
                            "mode": "joint",
                            "run_config": _to_jsonable(run_config),
                            "eval_result": result,
                            "high_update_count": counters["high"],
                            "low_update_count": counters["low"],
                            "subgoal_space_config": subgoal_space.config_dict()
                        }), best_checkpoint_path)
                        print("最佳 checkpoint 已保存为：", best_checkpoint_path)

                recent = rows[-10:]
                pbar.set_postfix({
                    "return": "%.2f" % np.mean([r["return"] for r in recent]),
                    "safe_10": "%.2f" % np.mean([r["safe_success"] for r in recent]),
                    "coll_10": "%.2f" % np.mean([r["collision"] for r in recent]),
                    "opt0": "%.2f" % np.mean([r["frac_option0"] for r in recent]),
                    "reach": "%.2f" % np.mean([r["subgoal_reach_rate"] for r in recent]),
                    "term": row["terminal_reason"],
                    "steps": row["steps"]
                })
                pbar.update(1)

        training_finished_cleanly = True

    except KeyboardInterrupt:
        training_interrupted = True
        print("\n检测到你主动终止训练，正在保存当前结果...")

    finally:
        # =========================
        # 补充更新剩余样本
        # =========================
        if training_finished_cleanly or training_interrupted:
            final_reason = "final_clean" if training_finished_cleanly else "final_interrupted"
            try:
                if preset["train_low"] and len(low_buf["states"]) > 0:
                    low_buf = perform_update(
                        agent=low_agent, buf=low_buf, level="low",
                        counters=counters, update_log_list=update_log_list,
                        total_episodes=len(rows), reason=final_reason,
                        actor_trainable=low_actor_trainable(),
                        new_buf_fn=make_transition_dict
                    )
                if preset["train_high"] and len(high_buf["states"]) > 0:
                    high_agent.set_target_entropy_ratio(high_target_ratio(len(rows)))
                    high_buf = perform_update(
                        agent=high_agent, buf=high_buf, level="high",
                        counters=counters, update_log_list=update_log_list,
                        total_episodes=len(rows), reason=final_reason,
                        actor_trainable=True,
                        new_buf_fn=make_high_transition_dict
                    )
            except Exception as e:
                print("\n补充更新时出现异常，继续保存已有结果。异常信息：", repr(e))
        else:
            print("\n训练不是自然结束或手动终止，跳过补充更新，优先保留报错现场。")

        n_eps = len(rows)

        def rate(key):
            return float(np.mean([r[key] for r in rows])) if n_eps > 0 else 0.0

        # =========================
        # 保存模型
        # =========================
        saved_checkpoint = None
        if S["save_model"] and n_eps > 0:
            os.makedirs(model_save_dir, exist_ok=True)
            torch.save(build_hrl_checkpoint(high_agent, low_agent, {
                "mode": "joint",
                "run_config": _to_jsonable(run_config),
                "high_update_count": counters["high"],
                "low_update_count": counters["low"],
                "total_episodes": n_eps,
                "subgoal_space_config": subgoal_space.config_dict(),
                "return_list": return_list,
                "safe_success_list": [r["safe_success"] for r in rows],
                "collision_list": [r["collision"] for r in rows]
            }), checkpoint_path)
            saved_checkpoint = checkpoint_path
            print("分层 checkpoint 已保存为：", checkpoint_path)

        # =========================
        # 单步位移统计（只作参考，用来核对 δ）
        # =========================
        displacement_stats = None
        if len(disps_all) > 0:
            d = np.asarray(disps_all, dtype=np.float64)
            moving = d[d > 1e-9]
            displacement_stats = {
                "n_steps": int(d.size),
                "median_moving": float(np.median(moving)) if moving.size else 0.0,
                "mean_moving": float(np.mean(moving)) if moving.size else 0.0,
                "zero_step_ratio": float(np.mean(d <= 1e-9))
            }
            print(
                f"本次单步末端位移中位数：{displacement_stats['median_moving']:.3f}"
                f"（当前 δ = {hrl_cfg['step_displacement']}）"
            )
        print(f"选项 0 时低层观测与 state 的最大差：{runner.max_abs_option0_diff:.3e}（应为 0）")

        # =========================
        # 成功记录
        # =========================
        option_totals = [int(sum(r[f"option_count_{i}"] for r in rows)) for i in range(SubgoalSpace.N_OPTIONS)]
        success_record = {
            "mode": "joint",
            "resume_from": resume_path,
            "low_from_hrl": low_hrl_path,
            "total_episodes": n_eps,
            "safe_success_rate": rate("safe_success"),
            "collision_rate": rate("collision"),
            "danger_rate": rate("danger"),
            "mean_steps": rate("steps"),
            "mean_return": rate("return"),
            "terminal_reason_counts": {
                k: int(sum(1 for r in rows if r["terminal_reason"] == k))
                for k in sorted(set(r["terminal_reason"] for r in rows))
            },
            "option_usage_totals": dict(zip(SubgoalSpace.OPTION_NAMES, option_totals)),
            "mean_frac_option0": rate("frac_option0"),
            "mean_subgoal_reach_rate": rate("subgoal_reach_rate"),
            "mean_option_len": rate("mean_option_len"),
            "risk_interrupts_total": int(sum(r["n_risk_interrupts"] for r in rows)),
            "step_displacement_stats": displacement_stats,
            "max_abs_option0_obs_diff": runner.max_abs_option0_diff,
            "high_update_count": counters["high"],
            "low_update_count": counters["low"],
            "eval_history": eval_history,
            "best_eval_safe_success_rate": best_eval_rate,
            "checkpoint_path": saved_checkpoint,
            "best_checkpoint_path": best_checkpoint_path if best_eval_rate is not None else None,
            "load_notes": load_notes,
            "training_finished_cleanly": training_finished_cleanly,
            "training_interrupted": training_interrupted,
            "execution_time_sec": time.time() - start_time
        }
        with open(success_record_path, "w", encoding="utf-8") as f:
            json.dump(_to_jsonable(success_record), f, ensure_ascii=False, indent=4)
        print("成功记录已保存为：", success_record_path)
        print(
            f"安全成功率：{success_record['safe_success_rate']:.4f}，"
            f"碰撞率：{success_record['collision_rate']:.4f}，"
            f"episode 数：{n_eps}"
        )

        # =========================
        # 日志与曲线
        # =========================
        if n_eps > 0:
            save_training_results(
                return_list=return_list,
                plot_name_prefix=prefix,
                excel_file=excel_file,
                output_dir=output_dir
            )
            pd.DataFrame(rows).to_excel(episode_log_path, index=False)
            print("每轮训练记录已保存为：", episode_log_path)

        if len(update_log_list) > 0:
            pd.DataFrame(update_log_list).to_excel(update_log_path, index=False)
            print("PPO 更新日志已保存为：", update_log_path)

        print("代码执行时间：", time.time() - start_time, "秒")

    return success_record


# =====================================================================
# 测试模式：加载训练好的模型，在仿真器里只跑、不训练
# =====================================================================
TEST_LEVEL_ORDER = ["easy", "medium", "hard", "cross", "guard", "guard_hold"]
TEST_HIGH_MODES = {"sample": "policy", "greedy": "policy_greedy"}
TEST_LOW_MODES = {"sample": "sample", "greedy": "greedy"}
# 画图用的模型颜色（按顺序固定分配）和线型（色弱时也能区分）
TEST_MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
TEST_MODEL_STYLES = ["-", "--", "-.", ":", "-", "--"]


def wilson_interval(k, n, z=1.96):
    """成功率的 95% 置信区间（Wilson 法；成功率接近 1 时比“p ± 1.96·标准误”可靠）"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(b, c):
    """
    配对比较的精确 McNemar 检验（双侧）。
    b、c：同一批场景里“只有 A 成功”和“只有 B 成功”的轮数。两者都成功或都失败的轮次不提供差异信息。
    """
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)   # 大整数精确相除
    return min(1.0, 2.0 * tail)


def resolve_test_model_path(spec, current_dir, project_dir):
    for key in ("name", "type", "file"):
        if key not in spec:
            raise ValueError(f"TEST_SETTINGS['models'] 里每个模型都要有 name、type、file，这一项缺少 {key}：{spec}")

    mtype = spec["type"]
    f = str(spec["file"]).strip()

    if mtype in ("hrl", "hrl_low_only", "pthrl", "pthrl_go", "pthrl_teacher"):
        if os.path.isabs(f):
            path = f
        elif f.lower().endswith(".pth"):
            path = os.path.join(current_dir, "saved_models", f)
        else:
            path = os.path.join(current_dir, "saved_models", f"{f}_hrl_checkpoint.pth")
    elif mtype == "flat":
        if os.path.isabs(f):
            path = f
        elif f.lower().endswith(".pth"):
            raise ValueError(
                f"扁平模型 {spec['name']} 的 file 请填编号（例如 \"26\"）或完整路径，当前为 {f}"
            )
        else:
            path = os.path.join(
                project_dir, f"{SETTINGS['flat_folder_prefix']}{f}", "saved_models", f"{f}_checkpoint.pth"
            )
    else:
        raise ValueError(
            f"模型 {spec['name']} 的 type 只能是 hrl / hrl_low_only / flat，当前为 {mtype}"
        )

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"找不到模型 {spec['name']} 的文件：\n{path}\n"
            f"请检查 TEST_SETTINGS['models'] 里的 file 是否填对。"
        )
    return path


def build_test_runner(spec, path, env, device):
    """按模型类型建立智能体并加载参数，返回 HRLRunner 和说明信息"""
    mtype = spec["type"]
    hrl_cfg = copy.deepcopy(HRL_CONFIG)
    low_cfg = copy.deepcopy(LOW_PPO_CONFIG)
    high_cfg = copy.deepcopy(HIGH_PPO_CONFIG)
    info = {"type": mtype, "path": path}

    if mtype in ("pthrl", "pthrl_go", "pthrl_teacher"):
        ckpt = load_hrl_checkpoint(path, device)
        pt_cfg = copy.deepcopy(PTHRL_CONFIG)
        pt_cfg.update(ckpt.get("pthrl_config") or {})
        pt_low_cfg = copy.deepcopy(LOW_PPO_CONFIG)
        pt_low_cfg.update(ckpt.get("low_ppo_config") or {})
        pt_high_cfg = copy.deepcopy(PTHRL_HIGH_PPO_CONFIG)
        pt_high_cfg.update(ckpt.get("high_ppo_config") or {})
        low_agent = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, pt_low_cfg, device)
        apply_hrl_checkpoint(ckpt, low_agent, "low", load_actor=True, load_critic=False,
                             load_optimizer=False, path=path)
        high_agent = make_ppo(HIGH_OBS_DIM_V2, N_OPTIONS_V2, HIGH_BASE_DIM_V2,
                              pt_high_cfg, device)
        apply_hrl_checkpoint(ckpt, high_agent, "high", load_actor=True, load_critic=False,
                             load_optimizer=False, path=path)
        runner = HRLRunnerV2(
            env=env, high_agent=high_agent, low_agent=low_agent,
            evaluator=OptionEvaluator(), cfg=pt_cfg, max_steps=episode_max_steps
        )
        info["note"] = "PT-HRL v2 五选项"
        info["default_high_mode"] = {
            "pthrl": "policy", "pthrl_go": "always_go", "pthrl_teacher": "teacher"
        }[mtype]
        info["hrl_config_used"] = pt_cfg
        return runner, info

    if mtype == "flat":
        low_agent = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, low_cfg, device)
        load_flat_actor_into(low_agent, path, device, load_critic=False)
        high_agent = None
        info["note"] = "扁平 PPO 的 actor；高层固定选直达（此时低层输入与扁平 PPO 完全相同）"
    else:
        ckpt = load_hrl_checkpoint(path, device)
        rc = ckpt.get("run_config") or {}
        # 用训练时保存的配置（K、δ、子目标边界、风险中断等），子目标的执行方式与训练时一致
        hrl_cfg.update(rc.get("hrl_config") or {})
        low_cfg.update(rc.get("low_ppo_config") or {})
        high_cfg.update(rc.get("high_ppo_config") or {})
        if hrl_cfg.get("step_displacement") is None:
            hrl_cfg["step_displacement"] = HRL_CONFIG["step_displacement"]

        low_agent = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, low_cfg, device)
        apply_hrl_checkpoint(ckpt, low_agent, "low", load_actor=True, load_critic=False,
                             load_optimizer=False, path=path)
        if mtype == "hrl":
            high_agent = make_ppo(HIGH_OBS_DIM, SubgoalSpace.N_OPTIONS, HIGH_BASE_DIM, high_cfg, device)
            apply_hrl_checkpoint(ckpt, high_agent, "high", load_actor=True, load_critic=False,
                                 load_optimizer=False, path=path)
            info["note"] = "分层模型：高层选子目标，低层执行"
        else:
            high_agent = None
            info["note"] = "只用分层模型的低层；高层固定选直达"

        eval_result = ckpt.get("eval_result")
        if eval_result:
            info["saved_at_episode"] = eval_result.get("episode")
            info["saved_eval_safe_success_rate"] = eval_result.get("safe_success_rate")
        if ckpt.get("total_episodes") is not None:
            info["saved_at_episode"] = ckpt.get("total_episodes")

    collision_radius = (
        float(env.ee_radius) +
        float(env.default_obstacle_radius) +
        float(env.safety_margin)
    )
    subgoal_space = SubgoalSpace(hrl_cfg, collision_radius=collision_radius)
    runner = HRLRunner(
        env=env,
        high_agent=high_agent,
        low_agent=low_agent,
        subgoal_space=subgoal_space,
        hrl_cfg=hrl_cfg,
        episode_max_steps=episode_max_steps,
        high_gamma=high_cfg["gamma"]
    )
    info["hrl_config_used"] = {
        k: hrl_cfg.get(k) for k in (
            "option_max_steps", "step_displacement", "subgoal_bounds", "subgoal_reach_radius",
            "use_risk_interrupt", "risk_clearance", "risk_ttc", "risk_min_hold"
        )
    }
    return runner, info


def _test_scenario_key(row):
    """用目标点和障碍物参数识别场景，检查各模型是否真的面对同一批场景"""
    vals = [
        row["target_x"], row["target_y"], row["target_z"], row["obstacle_phase"],
        row["obstacle_base_x"], row["obstacle_base_y"], row["obstacle_base_z"],
        row["obstacle_amp_x"], row["obstacle_amp_y"], row["obstacle_amp_z"], row["obstacle_period"]
    ]
    return (row["obstacle_curriculum_level"],) + tuple(
        None if v is None else round(float(v), 6) for v in vals
    )


def _ordered_levels(rows):
    present = []
    for r in rows:
        lvl = r["obstacle_curriculum_level"]
        if lvl not in present:
            present.append(lvl)
    known = [lvl for lvl in TEST_LEVEL_ORDER if lvl in present]
    return known + sorted((lvl for lvl in present if lvl not in TEST_LEVEL_ORDER), key=str)


def summarize_test_rows(rows):
    n = len(rows)
    if n == 0:
        return {"n_episodes": 0}

    def mean_of(key):
        return float(np.mean([r[key] for r in rows]))

    k = int(sum(r["safe_success"] for r in rows))
    lo, hi = wilson_interval(k, n)

    reasons = {}
    for r in rows:
        reasons[r["terminal_reason"]] = reasons.get(r["terminal_reason"], 0) + 1

    succ_steps = [r["steps"] for r in rows if r["safe_success"]]
    clear = [
        float(r["min_obstacle_clearance"]) for r in rows
        if r["min_obstacle_clearance"] is not None and math.isfinite(float(r["min_obstacle_clearance"]))
    ]

    count_keys = sorted(
        (key for key in rows[0] if str(key).startswith("option_count_")),
        key=lambda key: int(str(key).rsplit("_", 1)[1])
    )
    n_opt = len(count_keys)
    opt_tot = [int(sum(r.get(key, 0) for r in rows)) for key in count_keys]
    option_names = OPTION_NAMES_V2 if n_opt == N_OPTIONS_V2 else SubgoalSpace.OPTION_NAMES
    n_dec = max(sum(opt_tot), 1)
    non_direct = sum(1 for r in rows if any(r.get(key, 0) > 0 for key in count_keys[1:]))

    by_level = {}
    for lvl in _ordered_levels(rows):
        sub = [r for r in rows if r["obstacle_curriculum_level"] == lvl]
        ks = int(sum(r["safe_success"] for r in sub))
        lo_l, hi_l = wilson_interval(ks, len(sub))
        ss = [r["steps"] for r in sub if r["safe_success"]]
        by_level[str(lvl)] = {
            "n": len(sub),
            "safe_success_rate": ks / len(sub),
            "safe_success_ci95": [lo_l, hi_l],
            "collision_rate": float(np.mean([r["collision"] for r in sub])),
            "timeout_rate": sum(1 for r in sub if r["terminal_reason"] == "timeout") / len(sub),
            "mean_steps_success": float(np.mean(ss)) if ss else None
        }

    failed = [
        {
            "episode": r["episode"],
            "seed": r["seed"],
            "level": r["obstacle_curriculum_level"],
            "terminal_reason": r["terminal_reason"],
            "steps": r["steps"]
        }
        for r in rows if not r["safe_success"]
    ]

    return {
        "n_episodes": n,
        "safe_success": k,
        "safe_success_rate": k / n,
        "safe_success_ci95": [lo, hi],
        "collision_rate": mean_of("collision"),
        "timeout_rate": reasons.get("timeout", 0) / n,
        "out_of_workspace_rate": reasons.get("out_of_workspace", 0) / n,
        "terminal_reason_counts": reasons,
        "mean_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
        "mean_return": mean_of("return"),
        "danger_rate": mean_of("danger"),
        "mean_min_clearance": float(np.mean(clear)) if clear else None,
        "mean_frac_option0": mean_of("frac_option0"),
        "detour_or_retreat_episode_rate": non_direct / n,
        "option_usage_share": {
            name: opt_tot[i] / n_dec for i, name in enumerate(option_names)
        },
        "by_level": by_level,
        "failed_episodes": failed
    }


def paired_compare(base_rows, other_rows):
    """base_rows / other_rows：{轮次: row}。只比较两者都跑过的轮次"""
    common = sorted(set(base_rows) & set(other_rows))
    both = only_base = only_other = neither = mismatch = 0
    only_base_eps, only_other_eps = [], []
    for ep in common:
        a, b = base_rows[ep], other_rows[ep]
        if _test_scenario_key(a) != _test_scenario_key(b):
            mismatch += 1
        sa, sb = bool(a["safe_success"]), bool(b["safe_success"])
        if sa and sb:
            both += 1
        elif sa:
            only_base += 1
            only_base_eps.append(ep)
        elif sb:
            only_other += 1
            only_other_eps.append(ep)
        else:
            neither += 1
    n = len(common)
    return {
        "n_common": n,
        "both_success": both,
        "only_baseline_success": only_base,
        "only_this_success": only_other,
        "both_fail": neither,
        "success_rate_diff": (only_other - only_base) / n if n > 0 else 0.0,
        "mcnemar_p": mcnemar_exact_p(only_base, only_other),
        "scenario_mismatch": mismatch,
        "only_baseline_success_episodes": only_base_eps,
        "only_this_success_episodes": only_other_eps
    }


def _test_outcome_text(row):
    reason = row["terminal_reason"]
    if reason == "safe_success":
        return f"success, {row['steps']} steps"
    if reason == "obstacle_collision":
        return f"collision at t={row['steps']}"
    if reason == "timeout":
        return f"timeout ({row['steps']} steps)"
    if reason == "out_of_workspace":
        return f"out of workspace at t={row['steps']}"
    return f"{reason} at t={row['steps']}"


def plot_test_episode(ep, seed, names, rows, trajs, out_file, collision_radius, success_radius):
    """
    一轮的轨迹对照图（同一场景下各模型的表现）：
      左上：俯视图 x-y；右上：高度 z 随时间；左下：与障碍物的安全余量随时间；右下：到终点的距离随时间
    names：按 TEST_SETTINGS['models'] 顺序的全部模型名（决定颜色）；rows / trajs：{模型名: 该轮数据}
    """
    ink, muted, grid = "#0b0b0b", "#898781", "#e1e0d9"
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    ax_top, ax_z = axes[0]
    ax_clr, ax_dist = axes[1]

    plotted = [n for n in names if n in trajs and trajs[n]]
    longest = max((trajs[n] for n in plotted), key=len)
    first_row = rows[plotted[0]]

    # 障碍物运动只取决于时间和本轮参数，各模型相同；取最长的一条轨迹画障碍物路径
    ob_t = [p["t"] for p in longest if p["obstacle_x"] is not None]
    ob_x = [p["obstacle_x"] for p in longest if p["obstacle_x"] is not None]
    ob_y = [p["obstacle_y"] for p in longest if p["obstacle_x"] is not None]
    ob_z = [p["obstacle_z"] for p in longest if p["obstacle_x"] is not None]
    if ob_x:
        ax_top.plot(ob_x, ob_y, linestyle=":", color=muted, linewidth=1.5, label="obstacle path")
        ax_top.add_patch(plt.Circle((ob_x[0], ob_y[0]), collision_radius, fill=False,
                                    edgecolor=muted, linewidth=1.0, linestyle="-",
                                    label="obstacle at start (collision zone)"))
        ax_z.plot(ob_t, ob_z, linestyle=":", color=muted, linewidth=1.5)

    gx, gy, gz = first_row["target_x"], first_row["target_y"], first_row["target_z"]
    ax_top.plot([gx], [gy], marker="*", markersize=14, color=ink, linestyle="none", label="goal")
    ax_top.add_patch(plt.Circle((gx, gy), success_radius, fill=False, edgecolor=ink, linewidth=0.8))
    start = longest[0]
    ax_top.plot([start["ee_x"]], [start["ee_y"]], marker="o", markersize=8, color=ink,
                linestyle="none", label="start")
    ax_z.axhline(gz, color=ink, linewidth=0.8)
    ax_clr.axhline(0.0, color=ink, linewidth=0.8)
    ax_dist.axhline(success_radius, color=ink, linewidth=0.8)

    for n in plotted:
        i = names.index(n)
        color = TEST_MODEL_COLORS[i % len(TEST_MODEL_COLORS)]
        style = TEST_MODEL_STYLES[i % len(TEST_MODEL_STYLES)]
        tr = trajs[n]
        t = [p["t"] for p in tr]
        label = f"{n}: {_test_outcome_text(rows[n])}"

        ax_top.plot([p["ee_x"] for p in tr], [p["ee_y"] for p in tr],
                    color=color, linestyle=style, linewidth=2.0, label=label)
        ax_z.plot(t, [p["ee_z"] for p in tr], color=color, linestyle=style, linewidth=2.0)
        ax_dist.plot(t, [p["dist_goal"] for p in tr], color=color, linestyle=style, linewidth=2.0)

        clr_pts = [(p["t"], p["clearance"]) for p in tr
                   if p["clearance"] is not None and math.isfinite(p["clearance"])]
        if clr_pts:
            ax_clr.plot([a for a, _ in clr_pts], [b for _, b in clr_pts],
                        color=color, linestyle=style, linewidth=2.0)
            # 高层选了绕行/退避的步，用圆点标出
            det = [(p["t"], p["clearance"]) for p in tr
                   if p["option"] not in (None, 0) and p["clearance"] is not None
                   and math.isfinite(p["clearance"])]
            if det:
                ax_clr.plot([a for a, _ in det], [b for _, b in det], marker="o", markersize=4,
                            linestyle="none", color=color)

        # 绕行/退避子目标（每次决策一个点）
        sg_seen = set()
        for p in tr:
            if p["option"] not in (None, 0) and p["subgoal_x"] is not None:
                key = (round(p["subgoal_x"], 3), round(p["subgoal_y"], 3), p["option"])
                if key not in sg_seen:
                    sg_seen.add(key)
                    ax_top.plot([p["subgoal_x"]], [p["subgoal_y"]], marker="D", markersize=7,
                                markerfacecolor="none", markeredgewidth=1.5, color=color,
                                linestyle="none")

        # 碰撞时刻：画出碰撞区（末端中心进入这个圆即碰撞）
        hit = [p for p in tr if p["collision"]]
        if hit and hit[0]["obstacle_x"] is not None:
            h = hit[0]
            ax_top.add_patch(plt.Circle((h["obstacle_x"], h["obstacle_y"]), collision_radius,
                                        fill=False, edgecolor=color, linewidth=1.5, linestyle="--"))
            ax_top.plot([h["ee_x"]], [h["ee_y"]], marker="X", markersize=11, color=color,
                        markeredgecolor="#fcfcfb", linestyle="none")

    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_title("Top view (x-y)   diamond = detour/retreat subgoal, X + dashed circle = collision",
                     fontsize=10)
    ax_top.set_xlabel("x (mm)")
    ax_top.set_ylabel("y (mm)")
    ax_z.set_title("Height z vs time (dotted = obstacle, thin line = goal z)", fontsize=10)
    ax_z.set_xlabel("step")
    ax_z.set_ylabel("z (mm)")
    ax_clr.set_title("Clearance to obstacle (<= 0 is collision; dots = detour/retreat steps)", fontsize=10)
    ax_clr.set_xlabel("step")
    ax_clr.set_ylabel("clearance (mm)")
    ax_dist.set_title("Distance to goal (thin line = success radius)", fontsize=10)
    ax_dist.set_xlabel("step")
    ax_dist.set_ylabel("distance (mm)")

    for ax in (ax_top, ax_z, ax_clr, ax_dist):
        ax.grid(True, color=grid, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#52514e", labelsize=9)

    handles, labels = ax_top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        f"Episode {ep}   seed {seed}   obstacle level: {first_row['obstacle_curriculum_level']}",
        fontsize=12
    )
    n_legend_rows = (len(labels) + 1) // 2
    fig.tight_layout(rect=[0, 0.03 + 0.025 * n_legend_rows, 1, 0.97])
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def run_test(overrides=None):
    global USE_MOCK_ROBOT

    T = copy.deepcopy(TEST_SETTINGS)
    preset_name = (overrides or {}).get("preset", T.get("preset"))
    if preset_name is not None:
        if preset_name not in TEST_PRESETS:
            raise ValueError(f"TEST_SETTINGS['preset'] 只能是 {list(TEST_PRESETS)} 或 None，当前为 {preset_name}")
        T.update(copy.deepcopy(TEST_PRESETS[preset_name]))
    if overrides:
        T.update(copy.deepcopy(overrides))
    T["preset"] = preset_name

    if not use_state_norm:
        raise ValueError("分层版本依赖 use_state_norm=True")

    USE_MOCK_ROBOT = bool(T["use_mock_robot"])

    current_dir = T["script_dir"] or os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(current_dir, ".."))
    test_id = str(T["test_id"])
    out_dir = os.path.join(current_dir, f"test{test_id}")
    plot_dir = os.path.join(out_dir, "plots")
    prefix = f"test{test_id}"

    # =========================
    # 检查设置（所有模型文件都先确认存在，避免跑到一半才报错）
    # =========================
    models = list(T["models"])
    if not models:
        raise ValueError("TEST_SETTINGS['models'] 为空，至少要填一个模型")
    paths = {}
    for spec in models:
        path = resolve_test_model_path(spec, current_dir, project_dir)
        if spec["name"] in paths:
            raise ValueError(f"模型名字重复：{spec['name']}，每个模型的 name 要不同")
        paths[spec["name"]] = path
        for key, table in (("high_mode", TEST_HIGH_MODES), ("low_mode", TEST_LOW_MODES)):
            mode = spec.get(key, T[key])
            allowed = table
            if key == "high_mode" and spec.get("type") in ("pthrl", "pthrl_go", "pthrl_teacher"):
                allowed = {"policy", "policy_greedy", "always_go", "teacher", "teacher_eps", "random"}
            if mode not in allowed:
                raise ValueError(f"{spec['name']} 的 {key} 不支持模式 {mode}")
    names = [spec["name"] for spec in models]

    obs_cfg = apply_level_probs(copy.deepcopy(obstacle_config), T.get("level_probs"), "TEST_SETTINGS['level_probs']")

    replay = T.get("replay_episodes")
    if replay:
        episodes = sorted(set(int(e) for e in replay))
        if episodes[0] < 1:
            raise ValueError("replay_episodes 里的轮次编号从 1 开始")
    else:
        episodes = list(range(1, int(T["n_episodes"]) + 1))
    seed0 = int(T["seed"])

    save_mode = T["save_trajectories"]
    if save_mode not in ("failures", "all", "none"):
        raise ValueError(f"save_trajectories 只能是 failures / all / none，当前为 {save_mode}")
    n_plot = len(episodes) if replay else int(T["plot_failures"])
    need_traj = save_mode != "none" or n_plot > 0

    if os.path.isdir(out_dir) and os.listdir(out_dir):
        print(f"注意：{out_dir} 已存在，本次会覆盖其中的同名文件")
    os.makedirs(out_dir, exist_ok=True)

    device_opt = str(T.get("device", "auto"))
    if device_opt == "auto":
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    elif device_opt in ("cpu", "cuda"):
        if device_opt == "cuda" and not torch.cuda.is_available():
            raise ValueError("TEST_SETTINGS['device'] 为 cuda，但当前没有可用的 GPU，请改成 auto 或 cpu")
        device = torch.device(device_opt)
    else:
        raise ValueError(f"TEST_SETTINGS['device'] 只能是 auto / cpu / cuda，当前为 {device_opt}")

    print("测试模式：只运行、不训练、不保存模型" + (f"（预设 {preset_name}）" if preset_name else ""))
    print("结果保存在：", out_dir)
    if replay:
        print(f"重放轮次：{episodes}")
    else:
        print(f"每个模型 {len(episodes)} 轮，场景种子 {seed0 + 1} ~ {seed0 + len(episodes)}（所有模型相同）")
    print("障碍物级别概率：", obs_cfg["obstacle_param_curriculum_config"].get("level_probs"))

    # =========================
    # 逐个模型测试
    # =========================
    results = {n: {} for n in names}
    trajs = {n: {} for n in names}
    model_infos = {}
    interrupted = False
    start_time = time.time()

    try:
        for spec in models:
            name = spec["name"]
            env = make_env(obs_cfg)
            runner, info = build_test_runner(spec, paths[name], env, device)

            low_mode = TEST_LOW_MODES[spec.get("low_mode", T["low_mode"])]
            if spec["type"] == "hrl":
                high_mode = TEST_HIGH_MODES[spec.get("high_mode", T["high_mode"])]
            else:
                high_mode = "fixed0"
            info["high_mode"] = high_mode
            info["low_mode"] = low_mode
            model_infos[name] = info

            print(f"\n[{name}] {info['note']}")
            print(f"  文件：{paths[name]}")
            print(f"  高层：{high_mode}，低层：{low_mode}")

            with torch.no_grad():
                with tqdm(total=len(episodes), desc=f"测试 {name}") as pbar:
                    for ep in episodes:
                        s = seed0 + ep
                        # 每轮开始前重设种子：各模型的第 ep 轮是同一个场景，单独重放也能复现
                        random.seed(s)
                        np.random.seed(s % (2 ** 32))
                        torch.manual_seed(s)

                        tracker, _, _ = runner.run_episode(
                            high_mode=high_mode,
                            low_mode=low_mode,
                            high_buf=None,
                            low_buf=None,
                            random_k=False,
                            record=need_traj
                        )
                        row = {"model": name, "seed": s}
                        row.update(tracker.to_row(ep))
                        results[name][ep] = row
                        if need_traj:
                            trajs[name][ep] = tracker.trajectory

                        done_rows = results[name].values()
                        pbar.set_postfix({
                            "safe": "%.3f" % np.mean([r["safe_success"] for r in done_rows]),
                            "coll": "%.3f" % np.mean([r["collision"] for r in done_rows]),
                            "term": row["terminal_reason"]
                        })
                        pbar.update(1)

            info["max_abs_option0_obs_diff"] = runner.max_abs_option0_diff

    except KeyboardInterrupt:
        interrupted = True
        print("\n检测到你主动终止测试，正在保存已经跑完的结果...")

    # =========================
    # 统计
    # =========================
    tested = [n for n in names if results[n]]
    summaries = {
        n: summarize_test_rows([results[n][ep] for ep in sorted(results[n])]) for n in tested
    }

    baseline = names[0]
    paired = {}
    if baseline in tested:
        for n in tested[1:]:
            paired[n] = paired_compare(results[baseline], results[n])
    mismatch_total = sum(p["scenario_mismatch"] for p in paired.values())
    if mismatch_total > 0:
        print(f"\n警告：有 {mismatch_total} 轮的场景与基准不一致，逐轮对比结果不可靠")

    # 有模型失败的轮次（第一个模型失败的排在前面，画图时优先）
    all_eps = sorted(set(ep for n in tested for ep in results[n]))
    fail_eps = [ep for ep in all_eps
                if any(ep in results[n] and not results[n][ep]["safe_success"] for n in tested)]
    fail_eps.sort(key=lambda ep: (
        0 if (ep in results[baseline] and not results[baseline][ep]["safe_success"]) else 1, ep
    ))

    # =========================
    # 保存
    # =========================
    summary_path = os.path.join(out_dir, f"{prefix}_summary.json")
    excel_path = os.path.join(out_dir, f"{prefix}_results.xlsx")
    traj_path = os.path.join(out_dir, f"{prefix}_trajectories.csv")

    summary_record = {
        "test_settings": T,
        "episodes_tested": len(all_eps),
        "baseline": baseline,
        "models": {
            n: {"info": model_infos.get(n), "summary": summaries.get(n)} for n in names
        },
        "paired_vs_baseline": paired,
        "episodes_with_any_failure": sorted(fail_eps),
        "level_probs": obs_cfg["obstacle_param_curriculum_config"].get("level_probs"),
        "interrupted": interrupted,
        "execution_time_sec": time.time() - start_time
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(summary_record), f, ensure_ascii=False, indent=4)

    summary_table = []
    level_table = []
    for n in tested:
        sm = summaries[n]
        info = model_infos[n]
        summary_table.append({
            "模型": n,
            "类型": info["type"],
            "高层": info["high_mode"],
            "低层": info["low_mode"],
            "轮数": sm["n_episodes"],
            "安全成功率": sm["safe_success_rate"],
            "95%区间下限": sm["safe_success_ci95"][0],
            "95%区间上限": sm["safe_success_ci95"][1],
            "碰撞率": sm["collision_rate"],
            "超时率": sm["timeout_rate"],
            "越界率": sm["out_of_workspace_rate"],
            "成功轮平均步数": sm["mean_steps_success"],
            "平均回报": sm["mean_return"],
            "进入危险区的轮次比例": sm["danger_rate"],
            "平均最小安全余量": sm["mean_min_clearance"],
            "用到绕行或退避的轮次比例": sm["detour_or_retreat_episode_rate"],
            "直达选项占比": sm["mean_frac_option0"],
            "文件": info["path"]
        })
        for lvl, d in sm["by_level"].items():
            level_table.append({
                "模型": n,
                "障碍物级别": lvl,
                "轮数": d["n"],
                "安全成功率": d["safe_success_rate"],
                "95%区间下限": d["safe_success_ci95"][0],
                "95%区间上限": d["safe_success_ci95"][1],
                "碰撞率": d["collision_rate"],
                "超时率": d["timeout_rate"],
                "成功轮平均步数": d["mean_steps_success"]
            })
    paired_table = [{
        "模型": n,
        "基准": baseline,
        "共同轮数": p["n_common"],
        "都成功": p["both_success"],
        "只有基准成功": p["only_baseline_success"],
        "只有该模型成功": p["only_this_success"],
        "都失败": p["both_fail"],
        "成功率差（该模型-基准）": p["success_rate_diff"],
        "McNemar p 值": p["mcnemar_p"],
        "场景不一致轮数": p["scenario_mismatch"]
    } for n, p in paired.items()]
    episode_rows = [results[n][ep] for n in tested for ep in sorted(results[n])]

    if episode_rows:
        with pd.ExcelWriter(excel_path) as writer:
            pd.DataFrame(summary_table).to_excel(writer, sheet_name="总表", index=False)
            pd.DataFrame(level_table).to_excel(writer, sheet_name="分级别", index=False)
            if paired_table:
                pd.DataFrame(paired_table).to_excel(writer, sheet_name="逐轮对比", index=False)
            pd.DataFrame(episode_rows).to_excel(writer, sheet_name="每轮明细", index=False)

    if save_mode != "none" and need_traj:
        keep = set(all_eps) if (save_mode == "all" or replay) else set(fail_eps)
        records = []
        for n in tested:
            for ep in sorted(trajs[n]):
                if ep in keep:
                    for p in trajs[n][ep]:
                        rec = {"model": n, "episode": ep, "seed": seed0 + ep}
                        rec.update(p)
                        records.append(rec)
        if records:
            pd.DataFrame(records).to_csv(traj_path, index=False, encoding="utf-8-sig")
        else:
            traj_path = None
    else:
        traj_path = None

    plot_files = []
    plot_eps = all_eps if replay else fail_eps[:max(n_plot, 0)]
    if plot_eps and need_traj:
        os.makedirs(plot_dir, exist_ok=True)
        probe_env = make_env(obs_cfg)
        collision_radius = (
            float(probe_env.ee_radius) +
            float(probe_env.default_obstacle_radius) +
            float(probe_env.safety_margin)
        )
        for ep in plot_eps:
            rows_ep = {n: results[n][ep] for n in tested if ep in results[n]}
            trajs_ep = {n: trajs[n][ep] for n in tested if ep in trajs[n]}
            if not trajs_ep:
                continue
            out_file = os.path.join(plot_dir, f"{prefix}_ep{ep:04d}.png")
            plot_test_episode(
                ep=ep, seed=seed0 + ep, names=names, rows=rows_ep, trajs=trajs_ep,
                out_file=out_file, collision_radius=collision_radius,
                success_radius=float(probe_env.success_radius)
            )
            plot_files.append(out_file)

    # =========================
    # 打印结果
    # =========================
    print("\n" + "=" * 70)
    print(f"测试结果（{len(all_eps)} 个场景，所有模型相同）" + ("，测试被中途终止" if interrupted else ""))
    print("=" * 70)
    for n in tested:
        sm = summaries[n]
        lo, hi = sm["safe_success_ci95"]
        steps_txt = "-" if sm["mean_steps_success"] is None else f"{sm['mean_steps_success']:.1f}"
        print(
            f"{n}：安全成功率 {sm['safe_success_rate']:.3f}（95% 区间 {lo:.3f}~{hi:.3f}），"
            f"碰撞率 {sm['collision_rate']:.3f}，超时率 {sm['timeout_rate']:.3f}，"
            f"越界率 {sm['out_of_workspace_rate']:.3f}，成功轮平均步数 {steps_txt}，"
            f"用到绕行/退避的轮次 {sm['detour_or_retreat_episode_rate']:.1%}"
        )

    if tested:
        print("\n各障碍物级别的安全成功率（括号里是轮数）：")
        for n in tested:
            parts = [f"{lvl} {d['safe_success_rate']:.3f}({d['n']})"
                     for lvl, d in summaries[n]["by_level"].items()]
            print(f"  {n}：" + "，".join(parts))

    if paired:
        print(f"\n与基准 {baseline} 逐轮对比（同一场景）：")
        for n, p in paired.items():
            print(
                f"  {n}：只有基准成功 {p['only_baseline_success']} 轮，只有它成功 {p['only_this_success']} 轮，"
                f"成功率差 {p['success_rate_diff']:+.3f}，McNemar p = {p['mcnemar_p']:.3g}"
            )
        print("  （p < 0.05 说明差异不太可能只是运气；只有一方成功的轮数太少时 p 会偏大）")

    print("\n汇总：", summary_path)
    if episode_rows:
        print("表格：", excel_path)
    if traj_path:
        print("轨迹：", traj_path)
    if plot_files:
        print(f"轨迹图 {len(plot_files)} 张：", plot_dir)
    print("测试用时：%.1f 秒" % (time.time() - start_time))

    summary_record["paths"] = {
        "out_dir": out_dir,
        "summary": summary_path,
        "excel": excel_path if episode_rows else None,
        "trajectories": traj_path,
        "plots": plot_files
    }
    summary_record["episode_rows"] = {n: results[n] for n in names}
    return summary_record


# =====================================================================
# 自检：使用 mock_robot，不连接仿真器（需要 torch）
# =====================================================================
def run_pthrl_self_checks(env=None):
    """运行方案第 10.9 节的 M1/M2 mock 自检。"""
    print("===== PT-HRL v2 自检开始 =====")
    _pthrl_self_test()
    if env is None:
        env = make_env()

    # 1. reset 后的历史首帧必须等于环境精确障碍物位置。
    state = env.reset()
    history = ObstacleHistory()
    pos, _ = env._get_obstacle_state()
    history.reset(pos)
    assert np.allclose(history.last(), pos), "历史首帧与环境障碍物状态不一致"
    print("[PT-1] 历史首帧：通过")

    # 2. 参考实现自检已覆盖 200 个随机正弦场景。
    print("[PT-2] 48 步预测误差：已由参考实现自检覆盖")

    # 3. 五个选项的几何屏蔽规则。
    goal = np.array([env.xd, env.yd, env.zd], dtype=np.float64)
    p = ee_from_state(state, goal, env.de0)
    ev = OptionEvaluator().evaluate(p, goal, history)
    assert np.all(ev["points"][:, 2] >= PTHRL_GEOM["z_min"] - 1e-9)
    assert ev["mask"][GO] and ev["mask"][HOLD] and ev["mask"][RETREAT]
    for option in (SIDE_L, SIDE_R):
        if np.linalg.norm(ev["points"][option][:2]) > PTHRL_GEOM["R_reach"]:
            assert not ev["mask"][option]
    print("[PT-3] 选项几何与 mask：通过")

    # 4. 51 维观测和高层 PolicyNet 的 base_dim=10。
    obs = build_high_obs_v2(state, p, goal, 0, 0, GO, ev)
    assert len(obs) == HIGH_OBS_DIM_V2 and obs[44:49] == [1.0 if m else 0.0 for m in ev["mask"]]
    net = PolicyNet(HIGH_OBS_DIM_V2, 32, N_OPTIONS_V2, base_dim=HIGH_BASE_DIM_V2)
    assert net.base_dim == HIGH_BASE_DIM_V2
    print("[PT-4] 高层观测 51 维 / base_dim=10：通过")

    # 5. 屏蔽采样和带 mask 的 PPO update，不产生 NaN，冻结 actor 后参数不变。
    device = torch.device("cpu")
    cfg = dict(PTHRL_HIGH_PPO_CONFIG, hidden_dim=32, epochs=1)
    agent = make_ppo(HIGH_OBS_DIM_V2, N_OPTIONS_V2, HIGH_BASE_DIM_V2, cfg, device)
    mask = [True, False, True, False, False]
    for _ in range(1000):
        action, _ = agent.take_action(obs, mask=mask)
        assert mask[action]
    buf = make_high_transition_dict()
    rng = np.random.default_rng(123)
    for i in range(32):
        buf["states"].append([float(v) for v in rng.normal(size=HIGH_OBS_DIM_V2)])
        buf["actions"].append(0 if i % 2 == 0 else 2)
        buf["next_states"].append([float(v) for v in rng.normal(size=HIGH_OBS_DIM_V2)])
        buf["rewards"].append(float(rng.normal()))
        buf["dones"].append(False)
        buf["episode_ends"].append(i == 31)
        buf["log_probs"].append(-0.7)
        buf["discounts"].append(HIGH_REWARD_CFG["gamma_decision"])
        buf["durations"].append(1)
        buf["masks"].append(mask)
    update_info = agent.update(buf)
    assert all(math.isfinite(float(v)) for v in update_info.values() if isinstance(v, (float, int)))
    before = [p.detach().clone() for p in agent.actor.parameters()]
    agent.set_actor_trainable(False)
    agent.update(buf)
    assert all(torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))
    agent.set_actor_trainable(True)
    print("[PT-5] 动作屏蔽采样 / PPO update：通过")

    # 6. 高层奖励总和。
    total = sum(high_step_reward({}, False) for _ in range(36)) + high_step_reward({"safe_success": True}, False)
    assert abs(total - (10.0 - 0.02 * 37)) < 1e-9
    print("[PT-6] 高层结果奖励：通过")

    # 7/8. runner 的低层 dones 只表示环境终止，always_go 保持原始 state 观测。
    class _DeterministicLow:
        def take_action(self, state):
            return 13, 0.0
        def predict_action(self, state):
            return 13

    runner = HRLRunnerV2(env, None, _DeterministicLow(), OptionEvaluator(), PTHRL_CONFIG, episode_max_steps)
    low_buf = make_transition_dict()
    tracker, _, n_low = runner.run_episode("always_go", low_mode="greedy", low_buf=low_buf)
    assert n_low == len(low_buf["dones"]) and len(low_buf["dones"]) > 0
    assert all((not done) or end for done, end in zip(low_buf["dones"], low_buf["episode_ends"]))
    assert runner.max_abs_option0_diff == 0.0
    print("[PT-7] 低层 dones 语义：通过")
    print("[PT-8] always_go 低层观测等价性：通过")

    # 9. 固定 seed、固定 greedy 动作下结果可复现。
    def rollout_once(seed):
        random.seed(seed)
        np.random.seed(seed)
        local_env = make_env()
        local_runner = HRLRunnerV2(local_env, None, _DeterministicLow(), OptionEvaluator(), PTHRL_CONFIG, episode_max_steps)
        tr, _, _ = local_runner.run_episode("always_go", low_mode="greedy")
        return (tr.safe_success, tr.collision, tr.steps, tr.terminal_reason)
    assert rollout_once(77) == rollout_once(77)
    print("[PT-9] 固定 seed 场景复现：通过")
    print("===== PT-HRL v2 自检全部通过 =====")


def run_self_test(keep_files=False):
    import tempfile
    import shutil

    global USE_MOCK_ROBOT
    old_mock = USE_MOCK_ROBOT
    USE_MOCK_ROBOT = True

    print("===== HRL 自检开始（mock_robot，不连接仿真器）=====")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    hrl_cfg = copy.deepcopy(HRL_CONFIG)
    hrl_cfg["step_displacement"] = 2.0

    env = make_env()
    collision_radius = env.ee_radius + env.default_obstacle_radius + env.safety_margin

    run_pthrl_self_checks(env)

    # ---------- 1. 观测构造 ----------
    state = env.reset()
    goal = np.array([env.xd, env.yd, env.zd], dtype=np.float64)
    assert len(state) == LOW_OBS_DIM
    assert build_low_obs(state, goal, goal, env.de0) == [float(v) for v in state], "选项 0 观测不等价"
    high_obs = build_high_obs(state, 0, episode_max_steps)
    assert len(high_obs) == HIGH_OBS_DIM and high_obs[6] == 0.0 and high_obs[7:] == [float(v) for v in state[6:]]
    x0, z0, y0 = robot(0, 0, 0)
    assert np.allclose(ee_from_state(state, goal, env.de0), [x0, y0, z0], atol=1e-4), "ee_from_state 还原错误"
    print("[1] 观测构造：通过")

    # ---------- 2. 子目标解码 ----------
    sg = SubgoalSpace(hrl_cfg, collision_radius)
    n_adjacency_checked = 0
    for _ in range(100):
        state = env.reset()
        goal = np.array([env.xd, env.yd, env.zd], dtype=np.float64)
        for _ in range(random.randint(0, 60)):
            state, _, done, _ = env.step(random.randrange(N_LOW_ACTIONS))
            if done:
                break
        ee = ee_from_state(state, goal, env.de0)
        obs = obstacle_from_state(state, ee, env.obstacle_pos_scale)
        # 末端本身是否在子目标边界内（关节角为负时末端可能高于 z = -271，落在边界外）
        ee_inside = bool(np.all(ee >= sg.low - 1e-9) and np.all(ee <= sg.high + 1e-9))
        for opt in range(SubgoalSpace.N_OPTIONS):
            sub, flags = sg.decode(opt, ee, goal, obs)
            assert sub.shape == (3,) and np.all(np.isfinite(sub)), "子目标含非法数值"
            if opt == 0:
                assert np.array_equal(sub, goal), "选项 0 的子目标不等于终点"
            else:
                assert np.all(sub >= sg.low - 1e-9) and np.all(sub <= sg.high + 1e-9), "子目标超出边界"
                # 邻接上限只在“末端在边界内、且没有推离障碍物”时成立：
                # 末端在边界外时，边界裁剪优先，子目标距离可能略超上限（见 SubgoalSpace 注释）
                if ee_inside and not flags["pushed"]:
                    assert np.linalg.norm(sub - ee) <= sg.rho_max * sg.reach + 1e-6, "子目标超出邻接上限"
                    n_adjacency_checked += 1
    assert n_adjacency_checked > 0, "邻接上限一次都没有检查到"
    print("[2] 子目标解码：通过")

    # ---------- 3. 奖励拆分：子目标 = 终点时 r_lo - r_env = bonus·到达 - 成功奖励 ----------
    low_cfg_r = make_low_reward_cfg(env, hrl_cfg)
    max_err = 0.0
    n_checked = 0
    for _ in range(30):
        state = env.reset()
        goal = np.array([env.xd, env.yd, env.zd], dtype=np.float64)
        ee = ee_from_state(state, goal, env.de0)
        d_prev = float(np.linalg.norm(ee - goal))
        for _ in range(episode_max_steps):
            state, r_env, done, info = env.step(random.randrange(N_LOW_ACTIONS))
            ee = np.array([info["x"], info["y"], info["z"]], dtype=np.float64)
            d_now = float(np.linalg.norm(ee - goal))
            reached = d_now <= hrl_cfg["subgoal_reach_radius"] and not info.get("obstacle_collision", False)
            r_lo, _ = compute_low_reward(info, d_prev, d_now, env.de0, reached, low_cfg_r)
            expected = (hrl_cfg["subgoal_reach_bonus"] if reached else 0.0) - info["reward_success_term"]
            max_err = max(max_err, abs((r_lo - r_env) - expected))
            n_checked += 1
            d_prev = d_now
            if done:
                break
    assert max_err < 1e-6, f"低层奖励拆分与原环境奖励不一致，最大误差 {max_err}"
    print(f"[3] 奖励拆分：通过（{n_checked} 步，最大误差 {max_err:.2e}）")

    # ---------- 4. SMDP 优势 ----------
    td = np.random.randn(50)
    ends = (np.random.rand(50) < 0.1).astype(np.float64)
    ends[-1] = 1.0
    a_smdp = compute_advantage_smdp(np.full(50, 0.95), 0.95, td, ends)
    a_orig = compute_advantage(
        0.95, 0.95,
        torch.tensor(td, dtype=torch.float).view(-1, 1),
        torch.tensor(ends, dtype=torch.float).view(-1, 1)
    ).numpy().reshape(-1)
    assert np.allclose(a_smdp, a_orig, atol=1e-5), "SMDP 优势与原 GAE 不一致"
    print("[4] SMDP 优势：通过")

    # ---------- 5. 网络与 PPO 更新 ----------
    device = torch.device("cpu")
    flat_like = PolicyNet(LOW_OBS_DIM, 64, N_LOW_ACTIONS)
    with_base = PolicyNet(LOW_OBS_DIM, 64, N_LOW_ACTIONS, base_dim=6)
    assert list(flat_like.state_dict().keys()) == list(with_base.state_dict().keys())
    high_net = PolicyNet(HIGH_OBS_DIM, 64, SubgoalSpace.N_OPTIONS, base_dim=HIGH_BASE_DIM)
    assert tuple(high_net(torch.zeros(4, HIGH_OBS_DIM)).shape) == (4, SubgoalSpace.N_OPTIONS)

    small_cfg = dict(LOW_PPO_CONFIG, hidden_dim=64)
    agent = make_ppo(HIGH_OBS_DIM, SubgoalSpace.N_OPTIONS, HIGH_BASE_DIM, small_cfg, device)
    buf = make_high_transition_dict()
    for i in range(40):
        s = [float(v) for v in np.random.randn(HIGH_OBS_DIM)]
        a, lp = agent.take_action(s)
        buf["states"].append(s)
        buf["actions"].append(a)
        buf["next_states"].append([float(v) for v in np.random.randn(HIGH_OBS_DIM)])
        buf["rewards"].append(float(np.random.randn()))
        buf["dones"].append(i % 13 == 12)
        buf["episode_ends"].append(i % 13 == 12 or i == 39)
        buf["log_probs"].append(lp)
        buf["discounts"].append(0.95 ** random.randint(1, 10))
        buf["durations"].append(1)
    agent.update(buf)

    before = [p.detach().clone() for p in agent.actor.parameters()]
    agent.set_actor_trainable(False)
    agent.update(buf)
    after = list(agent.actor.parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after)), "冻结 actor 后参数仍被更新"
    agent.set_actor_trainable(True)
    print("[5] 网络与 PPO 更新：通过")

    # ---------- 6. 一次性训练与续训 ----------
    tmp = tempfile.mkdtemp(prefix="hrl_selftest_")
    try:
        flat_dir = os.path.join(tmp, "ppo_main_27", "saved_models")
        os.makedirs(flat_dir)
        flat_agent = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, LOW_PPO_CONFIG, device)
        torch.save({
            "actor_state_dict": flat_agent.actor.state_dict(),
            "critic_state_dict": flat_agent.critic.state_dict(),
            "actor_optimizer_state_dict": flat_agent.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": flat_agent.critic_optimizer.state_dict()
        }, os.path.join(flat_dir, "27_checkpoint.pth"))

        # load_critic=True 时，低层 critic 参数应与扁平 critic 完全相同
        probe = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, LOW_PPO_CONFIG, device)
        load_flat_actor_into(probe, os.path.join(flat_dir, "27_checkpoint.pth"), device, load_critic=True)
        for (ka, va), (kb, vb) in zip(probe.critic.state_dict().items(), flat_agent.critic.state_dict().items()):
            assert ka == kb and torch.equal(va, vb), f"critic 参数 {ka} 没有加载成功"

        # 隐藏层不一致时应明确报错
        wrong = make_ppo(LOW_OBS_DIM, N_LOW_ACTIONS, 6, dict(LOW_PPO_CONFIG, hidden_dim=64), device)
        try:
            load_flat_actor_into(wrong, os.path.join(flat_dir, "27_checkpoint.pth"), device)
            raise AssertionError("hidden_dim 不一致时没有报错")
        except RuntimeError:
            pass

        script_dir = os.path.join(tmp, "hrl_main")
        os.makedirs(script_dir)
        # 下面几项测的是“两层一起训练”的流程，显式打开低层训练、用标准障碍物混合
        both = {"train_low": True, "train_level_probs": None}
        common = {
            "flat_exp_id": "27",
            "low_from_hrl_exp_id": None,
            "script_dir": script_dir,
            "use_mock_robot": True,
            "hrl_overrides": {
                "low_rollout_steps": 300,
                "high_rollout_decisions": 30,
                "eval_episodes": 2
            }
        }

        # 一次性联合训练：低层第 1 次更新只训 critic，之后两层都训练，并按间隔评估
        record = main(dict(
            common, current_exp_id="1", num_episodes=8,
            train_overrides=dict(both, low_critic_warmup_updates=1, eval_interval=4)
        ))
        assert record["total_episodes"] == 8
        assert record["max_abs_option0_obs_diff"] == 0.0
        assert any("critic 都来自扁平模型" in n for n in record["load_notes"]), "低层 critic 没有从扁平模型加载"
        assert record["low_update_count"] >= 2, "低层更新次数不足"
        assert record["high_update_count"] >= 1, "高层没有更新"
        assert len(record["eval_history"]) == 2
        assert os.path.isfile(os.path.join(script_dir, "saved_models", "1_hrl_checkpoint.pth"))
        assert os.path.isfile(os.path.join(script_dir, "saved_models", "1_hrl_best.pth"))
        ul = pd.read_excel(os.path.join(script_dir, "hrl1_update_log.xlsx"))
        low_flags = [bool(v) for v in ul[ul["level"] == "low"]["actor_trainable"]]
        assert (not low_flags[0]) and all(low_flags[1:]), f"低层预热不对：{low_flags}"

        # 续训：从 1 号 checkpoint 接着训练，不再预热
        record2 = main(dict(
            common, current_exp_id="2", num_episodes=4, resume_exp_id="1",
            train_overrides=dict(both, eval_interval=0)
        ))
        assert record2["total_episodes"] == 4
        assert str(record2["resume_from"]).endswith("1_hrl_checkpoint.pth")
        ul2 = pd.read_excel(os.path.join(script_dir, "hrl2_update_log.xlsx"))
        assert all(bool(v) for v in ul2[ul2["level"] == "low"]["actor_trainable"]), "续训时不应再预热"

        # 低层沿用 1 号模型（训练时到达奖励设为 10），高层从零开始：到达奖励应自动沿用 10
        main(dict(
            common, current_exp_id="4", num_episodes=2,
            hrl_overrides=dict(common["hrl_overrides"], subgoal_reach_bonus=10.0),
            train_overrides=dict(both)
        ))
        record3 = main(dict(
            common, current_exp_id="5", num_episodes=4, low_from_hrl_exp_id="4",
            train_overrides=dict(both, eval_interval=0)
        ))
        assert str(record3["low_from_hrl"]).endswith("4_hrl_checkpoint.pth")
        assert any("来自分层模型" in n for n in record3["load_notes"])
        with open(os.path.join(script_dir, "hrl5_config.json"), encoding="utf-8") as f:
            assert json.load(f)["hrl_config"]["subgoal_reach_bonus"] == 10.0, "没有沿用旧模型的到达奖励"

        # HRL-7：低层沿用 1_hrl_best.pth 并冻结，只训练高层，只出现 guard_hold，目标熵逐渐降低
        n7 = 6
        record7 = main(dict(
            common, current_exp_id="7", num_episodes=n7, low_from_hrl_exp_id="1_hrl_best.pth",
            train_overrides={"train_low": False, "train_level_probs": {"guard_hold": 1.0}, "eval_interval": 0}
        ))
        assert record7["low_update_count"] == 0, "低层冻结时不应更新"
        assert record7["high_update_count"] >= 1, "高层没有更新"
        assert any("低层冻结" in n for n in record7["load_notes"])
        src_ckpt = load_hrl_checkpoint(os.path.join(script_dir, "saved_models", "1_hrl_best.pth"), device)
        out_ckpt = load_hrl_checkpoint(os.path.join(script_dir, "saved_models", "7_hrl_checkpoint.pth"), device)
        for k, v in src_ckpt["low_actor_state_dict"].items():
            assert torch.equal(v, out_ckpt["low_actor_state_dict"][k]), f"冻结的低层参数 {k} 被改动了"
        el7 = pd.read_excel(os.path.join(script_dir, "hrl7_episode_log.xlsx"))
        assert set(el7["obstacle_curriculum_level"]) == {"guard_hold"}, "训练时的障碍物级别概率没有生效"
        with open(os.path.join(script_dir, "hrl7_config.json"), encoding="utf-8") as f:
            cfg7 = json.load(f)
        assert cfg7["obstacle_config"]["obstacle_param_curriculum_config"]["level_probs"] == {"guard_hold": 1.0}
        ul7 = pd.read_excel(os.path.join(script_dir, "hrl7_update_log.xlsx"))
        hi7 = ul7[ul7["level"] == "high"]
        assert len(ul7[ul7["level"] == "low"]) == 0
        span7 = HIGH_PPO_CONFIG["target_entropy_schedule_frac"] * n7
        for _, r in hi7.iterrows():
            ratio = HIGH_PPO_CONFIG["target_entropy_ratio"] + (
                HIGH_PPO_CONFIG["target_entropy_ratio_end"] - HIGH_PPO_CONFIG["target_entropy_ratio"]
            ) * min(1.0, r["total_episodes"] / span7)
            assert abs(r["target_entropy"] - ratio * math.log(SubgoalSpace.N_OPTIONS)) < 1e-6, "目标熵日程不对"
            assert HIGH_PPO_CONFIG["entropy_coef_min"] - 1e-12 <= r["entropy_coef"] <= HIGH_PPO_CONFIG["entropy_coef_max"] + 1e-12

        # 续训编号填错时应明确报错
        try:
            main(dict(common, current_exp_id="3", num_episodes=1, resume_exp_id="99"))
            raise AssertionError("续训编号不存在时没有报错")
        except FileNotFoundError:
            pass
        print(f"[6] 一次性训练与续训：通过（临时目录 {tmp}）")

        # ---------- 7. 测试模式 ----------
        test_common = {
            "preset": None,
            "script_dir": script_dir,
            "use_mock_robot": True,
            "device": "cpu",
            "models": [
                {"name": "hrl1_best", "type": "hrl", "file": "1_hrl_best.pth"},
                {"name": "hrl1_low_only", "type": "hrl_low_only", "file": "1"},
                {"name": "flat27", "type": "flat", "file": "27"}
            ],
            "n_episodes": 6,
            "seed": 777,
            "level_probs": None,
            "replay_episodes": None,
            "plot_failures": 2,
            "save_trajectories": "all"
        }
        rec_a = run_test(dict(test_common, test_id="1"))
        rows_a = rec_a["episode_rows"]
        for n in ("hrl1_best", "hrl1_low_only", "flat27"):
            assert rec_a["models"][n]["summary"]["n_episodes"] == 6, f"{n} 轮数不对"
        for n, p in rec_a["paired_vs_baseline"].items():
            assert p["n_common"] == 6 and p["scenario_mismatch"] == 0, f"{n} 与基准面对的场景不同"
        assert rec_a["models"]["flat27"]["summary"]["mean_frac_option0"] == 1.0
        assert rec_a["models"]["hrl1_low_only"]["summary"]["mean_frac_option0"] == 1.0
        assert os.path.isfile(rec_a["paths"]["summary"]) and os.path.isfile(rec_a["paths"]["excel"])
        traj_df = pd.read_csv(rec_a["paths"]["trajectories"])
        for n in rows_a:
            for ep, row in rows_a[n].items():
                n_pts = int(((traj_df["model"] == n) & (traj_df["episode"] == ep)).sum())
                assert n_pts == row["steps"] + 1, f"{n} 第 {ep} 轮轨迹点数 {n_pts} != 步数 + 1"

        # 同样的设置再跑一次：逐轮结果相同（可复现）
        rec_b = run_test(dict(test_common, test_id="2", plot_failures=0, save_trajectories="none"))
        # 单独重放第 4 轮：与完整测试的第 4 轮相同，并画出轨迹图
        rec_c = run_test(dict(test_common, test_id="3", replay_episodes=[4]))
        for n in rows_a:
            for ep in rows_a[n]:
                a, b = rows_a[n][ep], rec_b["episode_rows"][n][ep]
                assert (a["steps"], a["terminal_reason"], a["return"]) == \
                       (b["steps"], b["terminal_reason"], b["return"]), f"{n} 第 {ep} 轮两次测试结果不同"
            a, c = rows_a[n][4], rec_c["episode_rows"][n][4]
            assert (a["steps"], a["terminal_reason"], a["return"]) == \
                   (c["steps"], c["terminal_reason"], c["return"]), f"{n} 重放第 4 轮与原测试不同"
        assert len(rec_c["paths"]["plots"]) == 1 and os.path.isfile(rec_c["paths"]["plots"][0])

        # 只测 guard
        rec_d = run_test(dict(
            test_common, test_id="4", models=test_common["models"][:1],
            level_probs={"guard": 1.0}, plot_failures=0, save_trajectories="none"
        ))
        assert list(rec_d["models"]["hrl1_best"]["summary"]["by_level"]) == ["guard"]

        # 模型文件不存在时应明确报错
        try:
            run_test(dict(test_common, test_id="5", models=[{"name": "x", "type": "hrl", "file": "99"}]))
            raise AssertionError("模型文件不存在时没有报错")
        except FileNotFoundError:
            pass
        print("[7] 测试模式：通过")
    finally:
        USE_MOCK_ROBOT = old_mock
        if not keep_files:
            shutil.rmtree(tmp, ignore_errors=True)

    print("===== HRL 自检全部通过 =====")


if __name__ == "__main__":
    if RUN_SELF_TEST:
        run_self_test()
    elif RUN_TEST:
        run_test()
    else:
        main()
