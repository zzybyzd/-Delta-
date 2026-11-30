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


class DeltaEnv:
    def __init__(
        self,
        up,
        down,
        episode_max_steps,

        # ===== 奖励函数超参数 =====
        reward_progress_coef=20.0,    # 距离进展奖励系数
        reward_distance_coef=1.0,     # 当前距离惩罚系数
        reward_step_penalty=0.02,     # 每走一步的惩罚
        reward_success=50.0,          # 到达目标奖励
        reward_fail=30.0,             # 越界/失败惩罚
        success_radius=5.0,            # 成功距离阈值

        use_state_norm = True          # 是否使用状态归一化
    ):
        self.n0 = 0
        self.n1 = 0
        self.n2 = 0
        self.up = up
        self.down = down
        self.episode_max_steps = episode_max_steps
        self.step_count = 0

        # 目标点
        self.xd = 49.37
        self.yd = -81.39
        self.zd = -345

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

    def _distance_to_goal(self, x, y, z):
        return math.sqrt(
            (x - self.xd) ** 2 +
            (y - self.yd) ** 2 +
            (z - self.zd) ** 2
        )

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

        原始状态：
            [n0, n1, n2, x, y, z]

        归一化状态：
            [
                归一化角度n0,
                归一化角度n1,
                归一化角度n2,
                相对目标点的x偏差 / 初始距离,
                相对目标点的y偏差 / 初始距离,
                相对目标点的z偏差 / 初始距离
            ]
        """
        if not self.use_state_norm:
            return [self.n0, self.n1, self.n2, x, y, z]

        de0_safe = max(self.de0 if self.de0 is not None else 1.0, 1e-6)

        state = [
            self._angle_to_norm(self.n0),
            self._angle_to_norm(self.n1),
            self._angle_to_norm(self.n2),
            (x - self.xd) / de0_safe,
            (y - self.yd) / de0_safe,
            (z - self.zd) / de0_safe
        ]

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

        done = False

        # 4. 成功奖励：中等尺度，不要再用100000
        success = de <= self.success_radius
        if success:
            reward += self.reward_success
            done = True

        # 5. 安全边界惩罚
        out_of_workspace = (
                z < -386 or
                x < -180 or x > 180 or
                y < -180 or y > 180
        )

        if out_of_workspace:
            reward -= self.reward_fail
            done = True

        # 记录本步关键信息
        info = {
            "success": success,
            "out_of_workspace": out_of_workspace,
            "distance": de,
            "x": x,
            "y": y,
            "z": z
        }

        self.prev_de = de

        return next_state, reward, done, info

    def reset(self):
        self.n0 = 0
        self.n1 = 0
        self.n2 = 0
        self.step_count = 0

        x, z, y = robot(self.n0, self.n1, self.n2)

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


def save_training_results(return_list, plot_name_prefix="ppo_delta", excel_file="DELTAreturn_PPO.xlsx"):
    if len(return_list) == 0:
        print("当前没有可保存的训练结果。")
        return

    raw_plot_file = f"{plot_name_prefix}_raw_return.png"
    mv_plot_file = f"{plot_name_prefix}_moving_avg_return.png"

    episodes_list = list(range(len(return_list)))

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
    plt.plot(range(len(mv_return)), mv_return)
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
        'x': mv_pad,
        'y': raw_pad
    }
    df = pd.DataFrame(data)
    df.to_excel(excel_file, index=False)
    print("训练数据已保存为：", excel_file)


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
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)        # 加入规范层
        self.fc2 = nn.Linear(hidden_dim, action_dim)

        # # 更稳定的初始化
        # nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2))
        # nn.init.zeros_(self.fc1.bias)
        #
        # # 关键：actor输出层初始化得很小，避免一开始某个动作概率过大
        # nn.init.orthogonal_(self.fc2.weight, gain=0.01)
        # nn.init.zeros_(self.fc2.bias)

        orthogonal_init(self.fc1, gain=math.sqrt(2))

        # actor 输出层小初始化，避免初始动作分布过早偏向某个动作
        orthogonal_init(self.fc2, gain=0.01)

    def forward(self, x):
        x = torch.tanh(self.ln1(self.fc1(x)))
        logits = self.fc2(x)

        # 防止logits过大导致动作分布直接塌缩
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
plot_name_prefix = "9"
excel_file = "ppo_main_9.xlsx"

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

"entropy_config": {
        "adaptive_entropy": adaptive_entropy,
        "entropy_coef_init": entropy_coef,
        "entropy_coef_min": entropy_coef_min,
        "entropy_coef_max": entropy_coef_max,
        "target_entropy_ratio": target_entropy_ratio,
        "target_entropy": target_entropy_ratio * math.log(26),
        "entropy_adapt_lr": entropy_adapt_lr
    },

    "plot_name_prefix": plot_name_prefix,
    "excel_file": excel_file,
    "use_state_norm": use_state_norm,
    "state_norm_type": "angle_center_scale + target_relative_position_by_initial_distance",

    "network_config": {
            "actor_type": "1_hidden_layer_layernorm_tanh",
            "critic_type": "2_hidden_layer_layernorm_tanh",
            "critic_use_layernorm": True,
            "critic_output_gain": 1.0,
            "actor_output_gain": 0.01
        },


    "reward_config": reward_config
}

with open(f"{plot_name_prefix}_config.json", "w", encoding="utf-8") as f:
    json.dump(run_config, f, ensure_ascii=False, indent=4)

print(f"本次训练配置已保存为：{plot_name_prefix}_config.json")

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env = DeltaEnv(
    up=up,
    down=down,
    episode_max_steps=episode_max_steps,
    use_state_norm=use_state_norm,
    **reward_config
)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

state_dim = 6
action_dim = 26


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

return_list = []
action_list = []
action_list_op = []
return_list_op = []
return_list_op_act = []
action_len_list = []
episode_return_op = 0
episode_return_op_act = 0
rollout_dict = make_transition_dict()
rollout_episode_count = 0
rollout_episode_count = 0
rollout_step_count = 0
update_count = 0
update_log_list = []    # 后面每次 PPO 更新后，把这一轮 update 的诊断指标追加进去

success_list = []              # 每轮是否成功，成功为1，失败为0
final_distance_list = []       # 每轮结束时距离目标多远
success_episode_list = []      # 成功发生在哪些episode
success_action_list = []       # 每次成功对应的动作序列

best_success_actions = []
best_success_steps = None
best_success_return = None
first_success_episode = None

try:
    for i in range(10):
        with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):
                episode_steps = 0
                episode_return = 0
                action_list = []

                episode_success = False
                episode_final_distance = None
                episode_final_pos = None


                state = env.reset()
                done = False

                while not done:
                    episode_steps += 1

                    action, log_prob = agent.take_action(state)
                    next_state, reward, env_done, info = env.step(action)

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

                    if info["success"]:
                        episode_success = True

                    episode_final_distance = info["distance"]
                    episode_final_pos = (info["x"], info["y"], info["z"])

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
                # 每个 episode 结束后更新成功记录
                # =========================
                success_value = 1 if episode_success else 0
                success_list.append(success_value)
                final_distance_list.append(episode_final_distance)

                global_episode = int(num_episodes / 10) * i + i_episode

                if episode_success:
                    success_episode_list.append(global_episode + 1)
                    success_action_list.append(action_list.copy())

                    if first_success_episode is None:
                        first_success_episode = global_episode + 1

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
                    update_info = agent.update(rollout_dict)
                    update_count += 1

                    print(
                        f"\nPPO更新一次："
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

                    # =========================
                    # 保存本次 PPO 更新日志
                    # 注意：必须放在清空 rollout_episode_count 和 rollout_step_count 之前
                    # =========================
                    update_log_list.append({
                        "update": update_count,
                        "total_episodes": len(return_list),
                        "rollout_episodes": rollout_episode_count,
                        "rollout_steps": rollout_step_count,
                        "entropy": update_info["entropy"],
                        "target_entropy": update_info["target_entropy"],
                        "entropy_coef_before": update_info["entropy_coef_before"],
                        "entropy_coef": update_info["entropy_coef"],
                        "approx_kl": update_info["approx_kl"],
                        "clip_fraction": update_info["clip_fraction"],
                        "actor_loss": update_info["actor_loss"],
                        "critic_loss": update_info["critic_loss"]
                    })

                    # 清空本次 rollout 数据，准备收集下一批
                    rollout_dict = make_transition_dict()
                    rollout_episode_count = 0
                    rollout_step_count = 0

                global_episode = int(num_episodes / 10) * i + i_episode

                if global_episode > int(num_episodes * 0.75):
                    return_list_op.append(episode_return)
                    act_len = len(action_list)
                    action_len_list.append(act_len)
                    if episode_return >= max(return_list_op):
                        action_list_op = action_list
                        episode_return_op = episode_return
                    if episode_success == True:
                        return_list_op_act = action_list
                        episode_return_op_act = episode_return

                if (i_episode + 1) % 10 == 0:
                    recent_success_rate = np.mean(success_list[-10:]) if len(success_list) >= 1 else 0.0

                    pbar.set_postfix({
                        'episode': '%d' % (int(num_episodes / 10) * i + i_episode + 1),
                        'return': '%.3f' % np.mean(return_list[-10:]),
                        'success_rate_10': '%.2f' % recent_success_rate,
                        'ep_steps': episode_steps
                    })
                pbar.update(1)

        # 没凑够rollout_episode数据更新一次避免浪费
        # if len(rollout_dict['states']) > 0:
        #     agent.update(rollout_dict)
        #     print(
        #         f"\n训练结束前补充更新一次："
        #         f"rollout_episodes={rollout_episode_count}, "
        #         f"rollout_steps={rollout_step_count}"
        #     )

except KeyboardInterrupt:
    print("\n检测到你主动终止训练，正在保存当前 PPO 结果...")

finally:
    print("奖励列表：", return_list)
    print("所需动作序列：", action_list_op)
    print("所需动作数量：", len(action_list_op))
    print("奖励值：", episode_return_op)
    print("所需动作序列1：", return_list_op_act)
    print("所需动作数量1：", len(return_list_op_act))
    print("奖励值1：", episode_return_op_act)
    total_success = sum(success_list)
    success_rate = total_success / len(success_list) if len(success_list) > 0 else 0.0

    print("成功次数：", total_success)
    print("成功率：", success_rate)
    print("第一次成功episode：", first_success_episode)
    print("最短成功步数：", best_success_steps)
    print("最短成功动作序列：", best_success_actions)
    print("最短成功轨迹奖励：", best_success_return)

    success_record = {
        "total_episodes": len(return_list),
        "total_success": int(sum(success_list)),
        "success_rate": float(sum(success_list) / len(success_list)) if len(success_list) > 0 else 0.0,
        "first_success_episode": first_success_episode,
        "success_episode_list": success_episode_list,
        "best_success_steps": best_success_steps,
        "best_success_return": best_success_return,
        "best_success_actions": best_success_actions
    }

    with open(f"{plot_name_prefix}_success_record.json", "w", encoding="utf-8") as f:
        json.dump(success_record, f, ensure_ascii=False, indent=4)

    print(f"成功记录已保存为：{plot_name_prefix}_success_record.json")

    end_time = time.time()
    execution_time = end_time - start_time
    print("代码执行时间：", execution_time, "秒")
    print("当前已完成 episode 数：", len(return_list))

    save_training_results(
        return_list=return_list,
        plot_name_prefix=plot_name_prefix,
        excel_file=excel_file
    )

    episode_log_df = pd.DataFrame({
        "episode": list(range(1, len(return_list) + 1)),
        "return": return_list,
        "success": success_list,
        "final_distance": final_distance_list
    })


    episode_log_file = f"{plot_name_prefix}_episode_log.xlsx"
    episode_log_df.to_excel(episode_log_file, index=False)
    print("每轮训练记录已保存为：", episode_log_file)

    # =========================
    # 保存每次 PPO 更新的诊断日志
    # =========================
    if len(update_log_list) > 0:
        update_log_file = f"{plot_name_prefix}_update_log.xlsx"
        pd.DataFrame(update_log_list).to_excel(update_log_file, index=False)
        print("PPO更新日志已保存为：", update_log_file)

    # 4
    # _raw_return.png
    # 4
    # _moving_avg_return.png
    # 4
    # _config.json
    # 4
    # _success_record.json
    # 4
    # _episode_log.xlsx
