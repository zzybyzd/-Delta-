# 1-把静态障碍物DQN改成PPO，指定生成图片名字，加入最大步数限制
# 2-随时停止都可以生成图片文件
# 3-隐去最大步数设定；新增def make_transition_dict，收集一定波次再更新；调大熵系数
# 4-更改actor网络，让其更稳定，现在基本上完全随机了，走了很多步，熵总是最大
#   熵参数改回0.01，重新加入max_step = 250
#   累计轮次更新改为累计步数更新
#   无障碍物到达终点，不是很收敛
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


class DeltaEnv:
    def __init__(self, up, down, episode_max_steps):   # 三轴角度范围
        self.n0 = 0
        self.n1 = 0
        self.n2 = 0
        self.up = up
        self.down = down
        self.episode_max_steps = episode_max_steps
        self.step_count = 0

    def step(self, action):
        self.step_count += 1

        w1 = 1.9
        change = [
            [1, 1, 1], [1, 1, 0], [1, 1, -1], [1, 0, 1], [1, 0, 0], [1, 0, -1], [1, -1, 1],
            [1, -1, 0], [1, -1, -1], [0, 1, 1], [0, 1, 0], [0, 1, -1], [0, 0, 1],
            [0, 0, -1], [0, -1, 1], [0, -1, 0], [0, -1, -1], [-1, 1, 1], [-1, 1, 0], [-1, 1, -1],
            [-1, 0, 1], [-1, 0, 0], [-1, 0, -1], [-1, -1, 1], [-1, -1, 0], [-1, -1, -1]
        ]

        xd = 49.37
        yd = -81.39
        zd = -345

        self.n0 = min(self.up, max(self.down, self.n0 + change[action][0]))
        self.n1 = min(self.up, max(self.down, self.n1 + change[action][1]))
        self.n2 = min(self.up, max(self.down, self.n2 + change[action][2]))

        x, z, y = robot(self.n0, self.n1, self.n2)
        next_state = [self.n0, self.n1, self.n2, x, y, z]

        x0 = 0.02271271
        y0 = 4.983108E-05
        z0 = -271.4648
        de0 = math.sqrt((xd - x0) * (xd - x0) + (yd - y0) * (yd - y0) + (zd - z0) * (zd - z0))
        de = math.sqrt((x - xd) * (x - xd) + (y - yd) * (y - yd) + (z - zd) * (z - zd))

        if de > 1:
            reward_mid = w1 * de0 / de
        else:
            reward_mid = w1 * de0

        reward_1 = -15
        reward = reward_1 + reward_mid
        done = False

        # 原有终止条件
        if z < -386 or x < -180 or x > 180 or y < -180 or y > 180 or (
            x >= 47 and x <= 50 and y >= -82.89 and y <= -79.89 and z >= -345 and z <= -340
        ):
            done = True
            if z < -386:
                reward = reward - 500
            if x < -180 or x > 180 or y < -180 or y > 180:
                reward = reward - 1000
            if x >= 47 and x <= 50 and y >= -82.89 and y <= -79.89 and z >= -345 and z <= -340:
                reward = reward + 100000

        # episode_max_steps，训练过程已经写了相关逻辑
        # if self.step_count >= self.episode_max_steps:
        #    done = True

        return next_state, reward, done

    def reset(self):
        self.n0 = 0
        self.n1 = 0
        self.n2 = 0
        self.step_count = 0
        x, z, y = robot(self.n0, self.n1, self.n2)
        next_state = [self.n0, self.n1, self.n2, x, y, z]
        return next_state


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


def compute_advantage(gamma, lmbda, td_delta, dones):
    advantage = torch.zeros_like(td_delta)
    gae = 0.0
    for t in reversed(range(len(td_delta))):
        mask = 1.0 - dones[t]
        gae = td_delta[t] + gamma * lmbda * mask * gae
        advantage[t] = gae
    return advantage


def make_transition_dict():
    return {
        'states': [],
        'actions': [],
        'next_states': [],
        'rewards': [],
        'dones': [],
        'log_probs': []
    }


# actor网络改成更稳定写法
class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)        # 加入规范层
        self.fc2 = nn.Linear(hidden_dim, action_dim)

        # 更稳定的初始化
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2))
        nn.init.zeros_(self.fc1.bias)

        # 关键：actor输出层初始化得很小，避免一开始某个动作概率过大
        nn.init.orthogonal_(self.fc2.weight, gain=0.01)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = torch.tanh(self.ln1(self.fc1(x)))
        logits = self.fc2(x)

        # 防止logits过大导致动作分布直接塌缩
        logits = torch.clamp(logits, -10, 10)
        return logits


class ValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        value = self.fc2(x)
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
        entropy_coef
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

    def update(self, transition_dict):
        states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions'], dtype=torch.long).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)
        old_log_probs = torch.tensor(transition_dict['log_probs'], dtype=torch.float).view(-1, 1).to(self.device)

        with torch.no_grad():
            values = self.critic(states)
            next_values = self.critic(next_states)
            td_target = rewards + self.gamma * next_values * (1 - dones)
            td_delta = td_target - values
            advantage = compute_advantage(self.gamma, self.lmbda, td_delta, dones)
            returns = advantage + values
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        for _ in range(self.epochs):
            logits = self.actor(states)
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions.squeeze(-1)).view(-1, 1)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(self.critic(states), returns)
            loss = actor_loss + 0.5 * critic_loss - self.entropy_coef * entropy

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.actor_optimizer.step()
            self.critic_optimizer.step()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item()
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
plot_name_prefix = "3"
excel_file = "DELTAreturn_PPO.xlsx"
# rollout_episodes = 10        # 收集特定数量episode再更新
entropy_coef = 0.01        # 熵系数，越大越探索
rollout_steps = 2048        # 特定步数再更新


device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env = DeltaEnv(up, down, episode_max_steps=episode_max_steps)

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
    entropy_coef=entropy_coef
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

try:
    for i in range(10):
        with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):
                episode_steps = 0
                episode_return = 0
                action_list = []



                state = env.reset()
                done = False

                while not done:
                    episode_steps += 1

                    action, log_prob = agent.take_action(state)
                    next_state, reward, done = env.step(action)

                    # 训练期截断：不是环境真正成功/失败，只是防止随机策略走太久
                    timeout = episode_steps >= episode_max_steps
                    done = done or timeout

                    rollout_dict['states'].append(state)
                    rollout_dict['actions'].append(action)
                    rollout_dict['next_states'].append(next_state)
                    rollout_dict['rewards'].append(reward)
                    rollout_dict['dones'].append(done)
                    rollout_dict['log_probs'].append(log_prob)

                    state = next_state
                    action_list.append(action)
                    episode_return += reward
                    rollout_step_count += 1

                # # 收集特定数量episode再更新
                return_list.append(episode_return)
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
                        f"rollout_steps={rollout_step_count}, "
                        f"entropy={update_info['entropy']:.3f}, "
                        # f"max_prob={update_info['max_prob']:.3f}, "
                        # f"kl={update_info['kl']:.5f}, "
                        f"actor_loss={update_info['actor_loss']:.3f}, "
                        f"critic_loss={update_info['critic_loss']:.3f}"
                    )

                    rollout_dict = make_transition_dict()
                    # rollout_episode_count = 0
                    rollout_step_count = 0

                global_episode = int(num_episodes / 10) * i + i_episode

                if global_episode > int(num_episodes * 0.75):
                    return_list_op.append(episode_return)
                    act_len = len(action_list)
                    action_len_list.append(act_len)
                    if episode_return >= max(return_list_op):
                        action_list_op = action_list
                        episode_return_op = episode_return
                    if act_len <= min(action_len_list) and episode_return >= 90000:
                        return_list_op_act = action_list
                        episode_return_op_act = episode_return

                if (i_episode + 1) % 10 == 0:
                    pbar.set_postfix({
                        'episode': '%d' % (int(num_episodes / 10) * i + i_episode + 1),
                        'return': '%.3f' % np.mean(return_list[-10:]),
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

    end_time = time.time()
    execution_time = end_time - start_time
    print("代码执行时间：", execution_time, "秒")
    print("当前已完成 episode 数：", len(return_list))

    save_training_results(
        return_list=return_list,
        plot_name_prefix=plot_name_prefix,
        excel_file=excel_file
    )
