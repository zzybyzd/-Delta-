"""
ppo_main_28_hrl.py

在 ppo_main_27 的环境和奖励逻辑上加入两层 PPO：

    Manager（高层）每 manager_interval 个环境 step 选择一个局部方向；
    Worker（低层）每个环境 step 继续输出原来的 26 个关节离散动作。

这个文件刻意不修改 ppo_main_27.py，而是动态读取其中的类、函数和配置：

1. DeltaEnv、robot、PolicyNet、ValueNet 以及原 PPO 网络保持原样；
2. Manager 使用同一个 15 维状态，但动作数是 7；
3. Worker 仍使用 15 维状态，其中前 6 维的“目标误差”换成局部子目标误差；
4. ppo_main_27 的完整环境奖励作为 Manager 的外部奖励；
5. Worker 只接收局部子目标进展、公共安全项、风险引导项和失败惩罚。

默认不会在 import 时开始训练。运行：

    python ppo_main_28_hrl.py

也可以先检查配置而不连接机器人：

    python ppo_main_28_hrl.py --print-config

注意：真正训练仍然需要 ppo_main_27 使用的机器人 UDP 服务。
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import random
import time
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm


# -----------------------------------------------------------------------------
# 读取 ppo_main_27 中的定义和训练配置
# -----------------------------------------------------------------------------


THIS_FILE = Path(__file__).resolve()
DEFAULT_SOURCE_PATH = THIS_FILE.parent.parent / "ppo_main_27" / "ppo_main_27.py"


def _load_reference_module(source_path: Path) -> Tuple[types.ModuleType, Dict[str, Any]]:
    """只执行 ppo_main_27 的定义，不执行它文件末尾的 2000 轮训练。"""

    if not source_path.is_file():
        raise FileNotFoundError(
            f"找不到 ppo_main_27 源文件：{source_path}\n"
            "可以通过 --source 指定实际路径。"
        )

    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))

    # ppo_main_27 的 start_time 是正式训练入口的开始位置。
    # 只选取 import、class、def 和 start_time 之前的安全定义，避免 import 时训练。
    definition_nodes: List[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            definition_nodes.append(node)

    reference = types.ModuleType("ppo_main_27_definitions")
    reference.__file__ = str(source_path)
    module_ast = ast.Module(body=definition_nodes, type_ignores=[])
    compiled = compile(module_ast, filename=str(source_path), mode="exec")
    exec(compiled, reference.__dict__)

    # 这些配置是字面量字典，直接从源文件提取，可以让新文件自动跟随 27 版参数。
    wanted = {"reward_config", "target_config", "obstacle_config"}
    configs: Dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in wanted:
                try:
                    configs[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"无法从 {source_path} 读取 {target.id}，请检查该配置是否仍是字面量字典。"
                    ) from exc

    missing = wanted.difference(configs)
    if missing:
        raise KeyError(f"{source_path} 缺少配置：{sorted(missing)}")

    return reference, configs


# 在定义 VariableDiscountPPO 之前准备基类。这里只执行 ppo_main_27 的类/函数定义，
# 不会进入它文件末尾的正式训练循环。
reference, _ = _load_reference_module(DEFAULT_SOURCE_PATH)


# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------


@dataclass
class HRLConfig:
    """分层训练超参数。

    奖励系数不在这里重新定义，而是从 ppo_main_27 的 reward_config 和
    obstacle_config 读取。这样迁移时不会悄悄改掉已经验证过的安全奖励。
    """

    num_episodes: int = 2000
    episode_max_steps: int = 250
    hidden_dim: int = 1024
    state_dim: int = 15
    worker_action_dim: int = 26
    manager_action_dim: int = 7

    # 每个高层决策保持多少个环境 step。
    manager_interval: int = 12
    local_goal_distance: float = 30.0
    subgoal_success_radius: float = 5.0

    # 子目标奖励只是 Worker 的内部奖励，不能直接复用最终成功奖励 50。
    worker_subgoal_success: float = 5.0
    worker_progress_normalizer: str = "episode_initial"
    worker_include_risk_guidance: bool = True
    worker_recompute_risk_progress_relax: bool = True

    # PPO 参数沿用 ppo_main_27 的稳定设置。
    gamma: float = 0.95
    actor_lr: float = 1e-4
    critic_lr: float = 5e-4
    lmbda: float = 0.95
    epochs: int = 3
    eps: float = 0.2
    entropy_coef: float = 0.01
    adaptive_entropy: bool = True
    entropy_coef_min: float = 1e-4
    entropy_coef_max: float = 0.02
    target_entropy_ratio: float = 0.40
    entropy_adapt_lr: float = 0.02

    # 高层样本少，因此使用更小的更新批次；Worker 仍接近原 PPO。
    worker_rollout_steps: int = 2048
    manager_rollout_steps: int = 256

    seed: int = 0
    load_pretrained_worker: bool = True
    load_pretrained_manager_shared: bool = True
    save_model: bool = True

    source_path: str = str(DEFAULT_SOURCE_PATH)
    output_dir: str = str(THIS_FILE.parent)
    pretrained_checkpoint_path: Optional[str] = None

    reward_config: Dict[str, Any] = field(default_factory=dict)
    target_config: Dict[str, Any] = field(default_factory=dict)
    obstacle_config: Dict[str, Any] = field(default_factory=dict)


def build_default_config(source_path: Path) -> HRLConfig:
    """构造默认配置，并保留 ppo_main_27 的奖励和障碍物参数。"""

    _, source_configs = _load_reference_module(source_path)
    config = HRLConfig(
        source_path=str(source_path),
        reward_config=copy.deepcopy(source_configs["reward_config"]),
        target_config=copy.deepcopy(source_configs["target_config"]),
        obstacle_config=copy.deepcopy(source_configs["obstacle_config"]),
    )

    # 优先加载 27 的 checkpoint；如果 27 还没有输出，则回退到 27 实际使用的 26 checkpoint。
    candidates = [
        source_path.parent / "saved_models" / "27_checkpoint.pth",
        source_path.parent.parent / "ppo_main_26" / "saved_models" / "26_checkpoint.pth",
    ]
    for candidate in candidates:
        if candidate.is_file():
            config.pretrained_checkpoint_path = str(candidate)
            break
    return config


# -----------------------------------------------------------------------------
# 奖励迁移：公共安全项 + Worker 局部目标项 + Manager 完整外部项
# -----------------------------------------------------------------------------


class HierarchicalRewardAdapter:
    """把 ppo_main_27 的单层奖励拆成两个学习器各自需要的奖励。

    Manager：直接使用 env.step() 返回的完整奖励。这样最终目标进展、最终距离、
    最终成功奖励、碰撞和越界的原始尺度全部保留。

    Worker：不拿最终目标的进展奖励，改为局部子目标进展；同时保留障碍物近距离、
    TTC、联合风险、risk-guidance、碰撞和越界惩罚。最终成功奖励只给 Manager，
    避免每经过一个子目标就重复拿到 50 分。
    """

    def __init__(self, env: Any, config: HRLConfig):
        self.env = env
        self.config = config

    def _common_safety_reward(
        self,
        info: Dict[str, Any],
        worker_progress_reward: Optional[float] = None,
    ) -> float:
        """提取只与安全有关的已经验证过的 reward 分量。"""

        value = float(info.get("reward_obstacle_safety_penalty", 0.0))

        if self.config.worker_include_risk_guidance:
            guidance = float(info.get("reward_obstacle_guidance", 0.0))

            # 27 版的 risk-guidance 只改变其中的 progress-relax 项。
            # Worker 已经把“最终目标进展”换成“局部子目标进展”，因此只重算这一项，
            # approach、escape、clearance recovery 以及裁剪范围全部保持原样。
            if (
                worker_progress_reward is not None
                and self.config.worker_recompute_risk_progress_relax
                and float(info.get("risk_guidance_gate", 0.0)) > 0.0
            ):
                gate = float(info.get("risk_guidance_gate", 0.0))
                if worker_progress_reward > 0.0:
                    progress_relax = (
                        -float(self.env.reward_risk_progress_relax_coef)
                        * gate
                        * float(worker_progress_reward)
                    )
                else:
                    progress_relax = 0.0

                guidance_raw = (
                    float(info.get("reward_obstacle_approach", 0.0))
                    + float(info.get("reward_obstacle_escape", 0.0))
                    + float(info.get("reward_clearance_recovery", 0.0))
                    + progress_relax
                )
                guidance = float(
                    np.clip(
                        guidance_raw,
                        -float(self.env.reward_obstacle_guidance_clip_neg),
                        float(self.env.reward_obstacle_guidance_clip_pos),
                    )
                )

            value += guidance

        # 动态障碍物开启时使用这个键；关闭障碍物时 27 版的占位键叫另一名称。
        value += float(
            info.get(
                "reward_obstacle_collision",
                info.get("obstacle_collision_reward", 0.0),
            )
        )

        if info.get("out_of_workspace", False):
            value -= float(self.env.reward_fail)

        return float(value)

    def manager_reward(self, env_reward: float) -> float:
        """高层外部奖励：原样保留 ppo_main_27 的完整 reward。"""

        return float(env_reward)

    def worker_reward(
        self,
        info: Dict[str, Any],
        previous_subgoal_distance: float,
        current_subgoal_distance: float,
        initial_subgoal_distance: float,
        subgoal_reached: bool,
    ) -> Tuple[float, Dict[str, float]]:
        """计算一个环境 step 的 Worker 内部奖励。"""

        if self.config.worker_progress_normalizer == "episode_initial":
            normalizer = max(float(self.env.de0 or 1.0), 1e-6)
        elif self.config.worker_progress_normalizer == "subgoal_initial":
            normalizer = max(float(initial_subgoal_distance), 1e-6)
        else:
            raise ValueError(
                "worker_progress_normalizer 必须是 episode_initial 或 subgoal_initial"
            )

        progress = (
            float(previous_subgoal_distance) - float(current_subgoal_distance)
        ) / normalizer
        reward_progress = float(self.env.reward_progress_coef) * progress
        reward_distance = -float(self.env.reward_distance_coef) * (
            float(current_subgoal_distance) / normalizer
        )
        reward_step = -float(self.env.reward_step_penalty)
        reward_safety = self._common_safety_reward(
            info,
            worker_progress_reward=reward_progress,
        )
        reward_subgoal = (
            float(self.config.worker_subgoal_success) if subgoal_reached else 0.0
        )

        reward = reward_progress + reward_distance + reward_step + reward_safety + reward_subgoal
        components = {
            "worker_progress": float(reward_progress),
            "worker_distance": float(reward_distance),
            "worker_step": float(reward_step),
            "worker_safety": float(reward_safety),
            "worker_subgoal_success": float(reward_subgoal),
            "worker_total": float(reward),
        }
        return float(reward), components


# -----------------------------------------------------------------------------
# 子目标和 Worker 状态
# -----------------------------------------------------------------------------


class LocalSubgoalManager:
    """把 Manager 的 7 个离散动作转换成工作空间中的局部子目标。"""

    ACTION_NAMES = (
        "direct_to_final_goal",
        "positive_x",
        "negative_x",
        "positive_y",
        "negative_y",
        "positive_z",
        "negative_z",
    )

    def __init__(self, env: Any, local_goal_distance: float):
        self.env = env
        self.local_goal_distance = float(local_goal_distance)

    @staticmethod
    def _unit(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:
            return np.zeros(3, dtype=np.float32)
        return (vector / norm).astype(np.float32)

    def make(self, manager_action: int, current_ee: Iterable[float]) -> np.ndarray:
        current_ee = np.asarray(current_ee, dtype=np.float32)
        final_goal = np.array([self.env.xd, self.env.yd, self.env.zd], dtype=np.float32)

        if manager_action == 0:
            direction = self._unit(final_goal - current_ee)
            final_distance = float(np.linalg.norm(final_goal - current_ee))
            step_distance = min(self.local_goal_distance, final_distance)
        else:
            directions = {
                1: np.array([1.0, 0.0, 0.0], dtype=np.float32),
                2: np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                3: np.array([0.0, 1.0, 0.0], dtype=np.float32),
                4: np.array([0.0, -1.0, 0.0], dtype=np.float32),
                5: np.array([0.0, 0.0, 1.0], dtype=np.float32),
                6: np.array([0.0, 0.0, -1.0], dtype=np.float32),
            }
            direction = directions.get(
                int(manager_action),
                self._unit(final_goal - current_ee),
            )
            step_distance = self.local_goal_distance

        if float(np.linalg.norm(direction)) < 1e-8:
            # 已经在最终目标附近时，给 Worker 一个不变的局部目标。
            direction = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        subgoal = current_ee + step_distance * direction

        # 与 ppo_main_27 当前障碍物课程的工作空间一致。
        subgoal[0] = np.clip(subgoal[0], -180.0, 180.0)
        subgoal[1] = np.clip(subgoal[1], -180.0, 180.0)
        subgoal[2] = np.clip(subgoal[2], -345.0, -271.0)
        return subgoal.astype(np.float32)


def _current_ee_from_env(env: Any) -> np.ndarray:
    """读取 reset 后或上一步之后的末端位置，避免额外调用机器人 UDP。"""

    if getattr(env, "prev_ee_pos", None) is None:
        # 只有旧环境没有维护 prev_ee_pos 时才回退到 robot 查询。
        x, z, y = reference.robot(env.n0, env.n1, env.n2)
        return np.array([x, y, z], dtype=np.float32)
    return np.asarray(env.prev_ee_pos, dtype=np.float32).copy()


def build_worker_state(
    env: Any,
    subgoal: np.ndarray,
    ee_pos: Iterable[float],
    obstacle_features: Optional[Iterable[float]] = None,
) -> List[float]:
    """构造 Worker 的 15 维状态。

    前 6 维仍然保持 27 版格式：3 个关节归一化值 + 3 个目标相对位置。
    区别是这 3 个目标相对位置指向局部子目标；后 9 维障碍物特征完全复用 27 版。
    """

    ee_pos = np.asarray(ee_pos, dtype=np.float32)
    subgoal = np.asarray(subgoal, dtype=np.float32)

    if env.use_state_norm:
        base_state = [
            float(env._angle_to_norm(env.n0)),
            float(env._angle_to_norm(env.n1)),
            float(env._angle_to_norm(env.n2)),
        ]
        scale = max(float(env.de0 or 1.0), 1.0)
        local_error = np.clip((subgoal - ee_pos) / scale, -2.0, 2.0)
        base_state.extend(float(v) for v in local_error)
    else:
        base_state = [float(env.n0), float(env.n1), float(env.n2)]
        base_state.extend(float(v) for v in subgoal - ee_pos)

    if obstacle_features is None:
        if env.use_dynamic_obstacle and not env.mask_obstacle_features:
            features, _ = env._get_obstacle_features(ee_pos)
            obstacle_features = features
        else:
            obstacle_features = [0.0] * 9

    obstacle_features = list(obstacle_features)
    if len(obstacle_features) != 9:
        raise ValueError(f"Worker 障碍物状态应为 9 维，当前为 {len(obstacle_features)} 维")

    state = base_state + [float(v) for v in obstacle_features]
    if len(state) != 15:
        raise ValueError(f"Worker 状态应为 15 维，当前为 {len(state)} 维")
    return state


# -----------------------------------------------------------------------------
# 支持 SMDP 时间跨度的 PPO
# -----------------------------------------------------------------------------


def make_hrl_transition_dict() -> Dict[str, List[Any]]:
    """在原 PPO transition 的基础上增加每条样本自己的 discount。"""

    return {
        "states": [],
        "actions": [],
        "next_states": [],
        "rewards": [],
        "dones": [],
        "episode_ends": [],
        "log_probs": [],
        "discounts": [],
    }


def _variable_discount_gae(
    td_delta: torch.Tensor,
    discounts: torch.Tensor,
    episode_ends: torch.Tensor,
    lmbda: float,
) -> torch.Tensor:
    """按每条 transition 的时间跨度计算 GAE。"""

    advantage = torch.zeros_like(td_delta)
    gae = torch.zeros(1, 1, device=td_delta.device, dtype=td_delta.dtype)
    for t in reversed(range(td_delta.shape[0])):
        continuation = 1.0 - episode_ends[t]
        gae = td_delta[t] + discounts[t] * lmbda * continuation * gae
        advantage[t] = gae
    return advantage


class VariableDiscountPPO(reference.PPO):
    """复用 ppo_main_27 的 Actor/Critic，只把 gamma 改为逐样本 discount。"""

    def update(self, transition_dict: Dict[str, List[Any]]) -> Dict[str, float]:
        states = torch.tensor(np.asarray(transition_dict["states"]), dtype=torch.float32).to(self.device)
        actions = torch.tensor(transition_dict["actions"], dtype=torch.long).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict["rewards"], dtype=torch.float32).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.asarray(transition_dict["next_states"]), dtype=torch.float32).to(self.device)
        dones = torch.tensor(transition_dict["dones"], dtype=torch.float32).view(-1, 1).to(self.device)
        episode_ends = torch.tensor(transition_dict["episode_ends"], dtype=torch.float32).view(-1, 1).to(self.device)
        old_log_probs = torch.tensor(transition_dict["log_probs"], dtype=torch.float32).view(-1, 1).to(self.device)
        discounts = torch.tensor(
            transition_dict.get("discounts", [self.gamma] * len(states)),
            dtype=torch.float32,
        ).view(-1, 1).to(self.device)

        with torch.no_grad():
            values = self.critic(states)
            next_values = self.critic(next_states)
            td_target = rewards + discounts * next_values * (1.0 - dones)
            td_delta = td_target - values
            advantage = _variable_discount_gae(
                td_delta=td_delta,
                discounts=discounts,
                episode_ends=episode_ends,
                lmbda=self.lmbda,
            )
            returns = advantage + values
            if len(advantage) > 1:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            else:
                advantage = advantage - advantage.mean()

        entropy_coef_before = self.entropy_coef
        actor_loss_list: List[float] = []
        critic_loss_list: List[float] = []
        entropy_list: List[float] = []
        approx_kl_list: List[float] = []
        clip_fraction_list: List[float] = []

        for _ in range(self.epochs):
            logits = self.actor(states)
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions.squeeze(-1)).view(-1, 1)
            entropy = dist.entropy().mean()
            log_ratio = new_log_probs - old_log_probs
            ratio = torch.exp(log_ratio)

            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1.0 - self.eps, 1.0 + self.eps) * advantage
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(self.critic(states), returns)
            loss = actor_loss + 0.5 * critic_loss - entropy_coef_before * entropy

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.actor_optimizer.step()
            self.critic_optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = ((ratio - 1.0).abs() > self.eps).float().mean()

            actor_loss_list.append(float(actor_loss.item()))
            critic_loss_list.append(float(critic_loss.item()))
            entropy_list.append(float(entropy.item()))
            approx_kl_list.append(float(approx_kl.item()))
            clip_fraction_list.append(float(clip_fraction.item()))

        mean_entropy = float(np.mean(entropy_list))
        self.update_entropy_coef(mean_entropy)
        return {
            "actor_loss": float(np.mean(actor_loss_list)),
            "critic_loss": float(np.mean(critic_loss_list)),
            "entropy": mean_entropy,
            "approx_kl": float(np.mean(approx_kl_list)),
            "clip_fraction": float(np.mean(clip_fraction_list)),
            "entropy_coef_before": float(entropy_coef_before),
            "entropy_coef": float(self.entropy_coef),
            "target_entropy": float(self.target_entropy),
        }


# -----------------------------------------------------------------------------
# 训练器
# -----------------------------------------------------------------------------


def _compatible_load(module: torch.nn.Module, state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """只加载形状相同的层，Manager 的新 action_head 因动作数变化会自动跳过。"""

    own = module.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in own and tuple(own[key].shape) == tuple(value.shape)
    }
    module.load_state_dict(compatible, strict=False)
    return {
        "loaded": len(compatible),
        "total": len(own),
        "skipped": sorted(set(own).difference(compatible)),
    }


def _load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # 兼容旧版 PyTorch。
        return torch.load(path, map_location=device)


class HierarchicalTrainer:
    """Manager/Worker 两层 PPO 的最小可运行实现。"""

    def __init__(self, config: HRLConfig, reference_module: types.ModuleType):
        self.config = config
        self.reference = reference_module
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.env = self.reference.DeltaEnv(
            up=90,
            down=-10,
            episode_max_steps=config.episode_max_steps,
            use_state_norm=True,
            **copy.deepcopy(config.reward_config),
            **copy.deepcopy(config.target_config),
            **copy.deepcopy(config.obstacle_config),
        )

        common_kwargs = dict(
            state_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            actor_lr=config.actor_lr,
            critic_lr=config.critic_lr,
            lmbda=config.lmbda,
            epochs=config.epochs,
            eps=config.eps,
            gamma=config.gamma,
            device=self.device,
            entropy_coef=config.entropy_coef,
            adaptive_entropy=config.adaptive_entropy,
            entropy_coef_min=config.entropy_coef_min,
            entropy_coef_max=config.entropy_coef_max,
            target_entropy_ratio=config.target_entropy_ratio,
            entropy_adapt_lr=config.entropy_adapt_lr,
        )

        self.manager = VariableDiscountPPO(
            action_dim=config.manager_action_dim,
            **common_kwargs,
        )
        self.worker = VariableDiscountPPO(
            action_dim=config.worker_action_dim,
            **common_kwargs,
        )

        self.subgoal_manager = LocalSubgoalManager(
            env=self.env,
            local_goal_distance=config.local_goal_distance,
        )
        self.reward_adapter = HierarchicalRewardAdapter(self.env, config)

        self.manager_rollout = make_hrl_transition_dict()
        self.worker_rollout = make_hrl_transition_dict()
        self.manager_update_count = 0
        self.worker_update_count = 0
        self.update_log: List[Dict[str, Any]] = []

        if config.pretrained_checkpoint_path:
            self._load_pretrained(config.pretrained_checkpoint_path)

    def _load_pretrained(self, checkpoint_path: str) -> None:
        if not os.path.isfile(checkpoint_path):
            print(f"预训练 checkpoint 不存在，跳过加载：{checkpoint_path}")
            return

        checkpoint = _load_checkpoint(checkpoint_path, self.device)
        if self.config.load_pretrained_worker:
            worker_actor_result = _compatible_load(
                self.worker.actor,
                checkpoint["actor_state_dict"],
            )
            worker_critic_result = _compatible_load(
                self.worker.critic,
                checkpoint["critic_state_dict"],
            )
            print(
                "Worker 加载预训练参数："
                f"actor {worker_actor_result['loaded']}/{worker_actor_result['total']}，"
                f"critic {worker_critic_result['loaded']}/{worker_critic_result['total']}"
            )

        if self.config.load_pretrained_manager_shared:
            manager_actor_result = _compatible_load(
                self.manager.actor,
                checkpoint["actor_state_dict"],
            )
            manager_critic_result = _compatible_load(
                self.manager.critic,
                checkpoint["critic_state_dict"],
            )
            print(
                "Manager 加载共享层："
                f"actor {manager_actor_result['loaded']}/{manager_actor_result['total']}，"
                f"critic {manager_critic_result['loaded']}/{manager_critic_result['total']}；"
                "新的 7 动作 action_head 保持随机初始化"
            )

        # 这里故意不加载旧 optimizer。层级时间尺度和奖励目标已经改变。
        print(f"预训练来源：{checkpoint_path}")

    @staticmethod
    def _append_transition(
        rollout: Dict[str, List[Any]],
        state: List[float],
        action: int,
        next_state: List[float],
        reward: float,
        done: bool,
        episode_end: bool,
        log_prob: float,
        discount: float,
    ) -> None:
        rollout["states"].append(state)
        rollout["actions"].append(int(action))
        rollout["next_states"].append(next_state)
        rollout["rewards"].append(float(reward))
        rollout["dones"].append(bool(done))
        rollout["episode_ends"].append(bool(episode_end))
        rollout["log_probs"].append(float(log_prob))
        rollout["discounts"].append(float(discount))

    def _update_if_ready(self) -> None:
        if len(self.worker_rollout["states"]) >= self.config.worker_rollout_steps:
            info = self.worker.update(self.worker_rollout)
            self.worker_update_count += 1
            self.update_log.append({
                "agent": "worker",
                "update": self.worker_update_count,
                "samples": len(self.worker_rollout["states"]),
                **info,
            })
            self.worker_rollout = make_hrl_transition_dict()

        if len(self.manager_rollout["states"]) >= self.config.manager_rollout_steps:
            info = self.manager.update(self.manager_rollout)
            self.manager_update_count += 1
            self.update_log.append({
                "agent": "manager",
                "update": self.manager_update_count,
                "samples": len(self.manager_rollout["states"]),
                **info,
            })
            self.manager_rollout = make_hrl_transition_dict()

    def run_episode(self) -> Dict[str, Any]:
        """执行一轮环境，并同时收集 Manager/Worker 两种 transition。"""

        state = self.env.reset()
        current_ee = _current_ee_from_env(self.env)
        episode_return = 0.0  # 记录原始 env reward，便于和 27 对比
        episode_steps = 0
        manager_decisions = 0
        subgoal_reached_count = 0
        safe_success = False
        collision = False
        terminal_reason = "timeout"

        while episode_steps < self.config.episode_max_steps:
            manager_state = list(state)
            manager_action, manager_log_prob = self.manager.take_action(manager_state)
            subgoal = self.subgoal_manager.make(manager_action, current_ee)
            initial_subgoal_distance = max(
                float(np.linalg.norm(subgoal - current_ee)),
                1e-6,
            )
            previous_subgoal_distance = initial_subgoal_distance
            worker_state = build_worker_state(
                env=self.env,
                subgoal=subgoal,
                ee_pos=current_ee,
                obstacle_features=state[6:],
            )

            manager_reward = 0.0
            interval_steps = 0
            env_done = False
            timeout = False
            manager_next_state = manager_state

            while (
                interval_steps < self.config.manager_interval
                and episode_steps < self.config.episode_max_steps
            ):
                worker_action, worker_log_prob = self.worker.take_action(worker_state)
                next_state, env_reward, env_done, info = self.env.step(worker_action)

                episode_steps += 1
                interval_steps += 1
                episode_return += float(env_reward)

                next_ee = np.array(
                    [info["x"], info["y"], info["z"]],
                    dtype=np.float32,
                )
                current_subgoal_distance = float(np.linalg.norm(subgoal - next_ee))
                subgoal_reached = current_subgoal_distance <= self.config.subgoal_success_radius
                timeout = episode_steps >= self.config.episode_max_steps
                worker_boundary = bool(subgoal_reached or env_done or timeout or interval_steps >= self.config.manager_interval)

                worker_next_state = build_worker_state(
                    env=self.env,
                    subgoal=subgoal,
                    ee_pos=next_ee,
                    obstacle_features=info.get("obstacle_features", next_state[6:]),
                )
                worker_reward, reward_components = self.reward_adapter.worker_reward(
                    info=info,
                    previous_subgoal_distance=previous_subgoal_distance,
                    current_subgoal_distance=current_subgoal_distance,
                    initial_subgoal_distance=initial_subgoal_distance,
                    subgoal_reached=subgoal_reached,
                )

                # Worker 把一个子目标段视为自己的 terminal，避免 GAE 跨到下一个子目标。
                self._append_transition(
                    rollout=self.worker_rollout,
                    state=worker_state,
                    action=worker_action,
                    next_state=worker_next_state,
                    reward=worker_reward,
                    done=bool(env_done or worker_boundary),
                    episode_end=worker_boundary,
                    log_prob=worker_log_prob,
                    discount=self.config.gamma,
                )

                manager_reward += (self.config.gamma ** (interval_steps - 1)) * float(
                    self.reward_adapter.manager_reward(env_reward)
                )
                manager_next_state = list(next_state)

                if subgoal_reached:
                    subgoal_reached_count += 1
                if info.get("safe_success", False):
                    safe_success = True
                if info.get("obstacle_collision", False):
                    collision = True
                if env_done:
                    terminal_reason = info.get("terminal_reason", "env_done")

                state = list(next_state)
                worker_state = worker_next_state
                current_ee = next_ee
                previous_subgoal_distance = current_subgoal_distance

                self._update_if_ready()

                if env_done or timeout or subgoal_reached:
                    break

            # Manager 的时间跨度是 interval_steps，所以 TD 的折扣应为 gamma^tau。
            manager_boundary = bool(env_done or timeout)
            manager_done = bool(env_done)
            manager_discount = self.config.gamma ** max(interval_steps, 1)
            self._append_transition(
                rollout=self.manager_rollout,
                state=manager_state,
                action=manager_action,
                next_state=manager_next_state,
                reward=manager_reward,
                done=manager_done,
                episode_end=manager_boundary,
                log_prob=manager_log_prob,
                discount=manager_discount,
            )
            manager_decisions += 1
            self._update_if_ready()

            if env_done or timeout:
                break

        return {
            "return": float(episode_return),
            "steps": int(episode_steps),
            "manager_decisions": int(manager_decisions),
            "subgoal_reached": int(subgoal_reached_count),
            "safe_success": int(safe_success),
            "collision": int(collision),
            "terminal_reason": terminal_reason,
        }

    def update_remaining_rollouts(self) -> None:
        """训练结束时更新不足一个批次的剩余样本。"""

        if len(self.worker_rollout["states"]) >= 2:
            info = self.worker.update(self.worker_rollout)
            self.worker_update_count += 1
            self.update_log.append({
                "agent": "worker",
                "update": self.worker_update_count,
                "samples": len(self.worker_rollout["states"]),
                "reason": "final",
                **info,
            })
            self.worker_rollout = make_hrl_transition_dict()

        if len(self.manager_rollout["states"]) >= 2:
            info = self.manager.update(self.manager_rollout)
            self.manager_update_count += 1
            self.update_log.append({
                "agent": "manager",
                "update": self.manager_update_count,
                "samples": len(self.manager_rollout["states"]),
                "reason": "final",
                **info,
            })
            self.manager_rollout = make_hrl_transition_dict()

    def save(self, records: List[Dict[str, Any]]) -> Dict[str, str]:
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir = output_dir / "saved_models"
        model_dir.mkdir(parents=True, exist_ok=True)

        config_path = output_dir / "28_hrl_config.json"
        record_path = output_dir / "28_hrl_training_record.json"
        update_path = output_dir / "28_hrl_update_log.json"
        manager_path = model_dir / "28_manager_checkpoint.pth"
        worker_path = model_dir / "28_worker_checkpoint.pth"

        serializable_config = asdict(self.config)
        serializable_config["device"] = str(self.device)
        serializable_config["manager_action_names"] = list(LocalSubgoalManager.ACTION_NAMES)
        with config_path.open("w", encoding="utf-8") as file:
            json.dump(serializable_config, file, ensure_ascii=False, indent=2)

        with record_path.open("w", encoding="utf-8") as file:
            json.dump(records, file, ensure_ascii=False, indent=2)

        with update_path.open("w", encoding="utf-8") as file:
            json.dump(self.update_log, file, ensure_ascii=False, indent=2)

        if self.config.save_model:
            torch.save(
                {
                    "actor_state_dict": self.manager.actor.state_dict(),
                    "critic_state_dict": self.manager.critic.state_dict(),
                    "actor_optimizer_state_dict": self.manager.actor_optimizer.state_dict(),
                    "critic_optimizer_state_dict": self.manager.critic_optimizer.state_dict(),
                    "agent": "manager",
                    "config": serializable_config,
                },
                manager_path,
            )
            torch.save(
                {
                    "actor_state_dict": self.worker.actor.state_dict(),
                    "critic_state_dict": self.worker.critic.state_dict(),
                    "actor_optimizer_state_dict": self.worker.actor_optimizer.state_dict(),
                    "critic_optimizer_state_dict": self.worker.critic_optimizer.state_dict(),
                    "agent": "worker",
                    "config": serializable_config,
                },
                worker_path,
            )

        return {
            "config": str(config_path),
            "records": str(record_path),
            "updates": str(update_path),
            "manager_checkpoint": str(manager_path),
            "worker_checkpoint": str(worker_path),
        }


def run_training(config: HRLConfig) -> Dict[str, Any]:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    source_path = Path(config.source_path).resolve()
    reference_module, _ = _load_reference_module(source_path)
    trainer = HierarchicalTrainer(config, reference_module)

    records: List[Dict[str, Any]] = []
    start_time = time.time()

    try:
        with tqdm(total=config.num_episodes, desc="HRL training") as progress:
            for episode in range(1, config.num_episodes + 1):
                record = trainer.run_episode()
                record["episode"] = episode
                records.append(record)

                recent = records[-10:]
                recent_success = float(np.mean([item["safe_success"] for item in recent]))
                recent_collision = float(np.mean([item["collision"] for item in recent]))
                recent_return = float(np.mean([item["return"] for item in recent]))
                progress.set_postfix({
                    "return10": f"{recent_return:.2f}",
                    "success10": f"{recent_success:.2f}",
                    "collision10": f"{recent_collision:.2f}",
                    "terminal": record["terminal_reason"],
                })
                progress.update(1)
    except KeyboardInterrupt:
        print("检测到手动终止，保存当前 HRL 结果。")
    finally:
        trainer.update_remaining_rollouts()

    paths = trainer.save(records)
    success_rate = float(np.mean([item["safe_success"] for item in records])) if records else 0.0
    collision_rate = float(np.mean([item["collision"] for item in records])) if records else 0.0
    elapsed = time.time() - start_time

    result = {
        "episodes": len(records),
        "safe_success_rate": success_rate,
        "collision_rate": collision_rate,
        "manager_updates": trainer.manager_update_count,
        "worker_updates": trainer.worker_update_count,
        "elapsed_seconds": elapsed,
        "paths": paths,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ppo_main_27 的分层 PPO 迁移版本")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE_PATH), help="ppo_main_27.py 路径")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--interval", type=int, default=None, help="覆盖 Manager 决策间隔")
    parser.add_argument("--no-pretrained", action="store_true", help="不加载 26/27 的预训练参数")
    parser.add_argument("--print-config", action="store_true", help="只打印迁移后的奖励配置，不启动训练")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source_path = Path(args.source).resolve()
    config = build_default_config(source_path)

    if args.episodes is not None:
        config.num_episodes = max(1, int(args.episodes))
    if args.interval is not None:
        config.manager_interval = max(1, int(args.interval))
    if args.no_pretrained:
        config.load_pretrained_worker = False
        config.load_pretrained_manager_shared = False

    if args.print_config:
        print(json.dumps({
            "source_path": config.source_path,
            "manager": {
                "action_dim": config.manager_action_dim,
                "interval": config.manager_interval,
                "actions": list(LocalSubgoalManager.ACTION_NAMES),
            },
            "worker": {
                "state_dim": config.state_dim,
                "action_dim": config.worker_action_dim,
                "subgoal_success_bonus": config.worker_subgoal_success,
            },
            "reward_migration": {
                "manager": "完整 env reward（最终目标进展、最终成功、失败和安全项）",
                "worker": "局部子目标进展 + 公共安全项 + 风险引导 + 碰撞/越界",
                "safety_parameters_reused": True,
                "reward_config": config.reward_config,
                "obstacle_config": config.obstacle_config,
            },
        }, ensure_ascii=False, indent=2))
        return

    run_training(config)


if __name__ == "__main__":
    main()

