#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Delta 机器人 HRL 动态避障专利对照测试脚本（run_patent_ablation.py）

核心约束：
1. 不修改原有 hrl_main.py、hrl_main_f.py 及任何 .pth 模型文件；
2. 所有输出写入独立目录 ablation_patent/，绝不覆盖 test1/ 与 testcal/；
3. 评测协议与 test1 完全对齐：
   - 标准 5 级混合动态障碍物：easy 0.10 / medium 0.15 / hard 0.25 / cross 0.25 / guard 0.25
   - n_episodes = 500，seed = 20261120（第 ep 轮种子 seed + ep，校验 scenario_mismatch == 0）
   - high_mode = "sample"（扁平模型固定 fixed0），low_mode = "sample"

默认运行 1 组端到端专利对照实验：
- 实验组（全创新点）：hrl5_best（5_hrl_best.pth，风险引导奖励 + 双分支门控 + 分层子目标规划与五级课程联合训练）
- 对照组（无创新点基线）：flat21_base（21_checkpoint.pth，传统单分支 MLP 扁平 PPO）
"""

import argparse
import copy
import json
import math
import os
import pickle
import random
import socket
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Categorical
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import hrl_main


# =====================================================================
# 1. 模型定义与注册表
# =====================================================================

class LegacyFlatPolicyNet(nn.Module):
    """
    精确复刻 ppo_main_21.py / ppo_main_24.py 中的旧版单分支 MLP + LayerNorm Actor。
    层名与 shape：
        fc1: (1024, 15), ln1: (1024,), fc2: (26, 1024)
    前向：
        tanh(ln1(fc1(x))) -> fc2 -> clamp(-10, 10)
    """

    def __init__(self, state_dim: int = 15, hidden_dim: int = 1024, action_dim: int = 26):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.fc1 = nn.Linear(self.state_dim, self.hidden_dim)
        self.ln1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.ln1(self.fc1(x)))
        logits = self.fc2(x)
        return torch.clamp(logits, -10.0, 10.0)


class InferenceActorAgent:
    """
    轻量推理封装，与 hrl_main.PPO.take_action / predict_action 行为逐位等价，
    保持完全相同的张量类型与 Categorical 采样随机数消耗顺序。
    """

    def __init__(self, actor: nn.Module, device: torch.device):
        self.actor = actor.to(device)
        self.actor.eval()
        self.device = device

    def take_action(self, state) -> Tuple[int, float]:
        s = torch.tensor([state], dtype=torch.float, device=self.device)
        logits = self.actor(s)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def predict_action(self, state) -> int:
        s = torch.tensor([state], dtype=torch.float, device=self.device)
        logits = self.actor(s)
        action = torch.argmax(logits, dim=1)
        return action.item()


MODEL_REGISTRY = {
    "hrl5_best": {
        "name": "hrl5_best",
        "label": "本文完整方法（HRL + 双分支门控 + 风险引导）",
        "kind": "hrl",
        "ckpt_file": "5_hrl_best.pth",
        "config_file": "hrl5_config.json",
        "arch": "dual_branch_risk_gated_hrl",
        "description": "三项创新全启用：风险引导奖励 + 双分支风险门控网络 + 分层子目标规划与五级课程联合训练",
    },
    "flat21_base": {
        "name": "flat21_base",
        "label": "传统基线（单分支MLP扁平PPO）",
        "kind": "legacy_flat",
        "exp_id": "21",
        "arch": "legacy_mlp_1_hidden_layernorm",
        "description": "三项创新均未启用：单分支 MLP + LayerNorm，无风险引导奖励、无双分支门控、无分层规划",
    },
    "flat24_mlp": {
        "name": "flat24_mlp",
        "label": "单分支MLP + 风险引导奖励（ppo_main_24）",
        "kind": "legacy_flat",
        "exp_id": "24",
        "arch": "legacy_mlp_1_hidden_layernorm",
        "description": "仅启用风险引导奖励；单分支 MLP，无双分支门控与分层规划",
    },
    "flat26_dual": {
        "name": "flat26_dual",
        "label": "双分支风险门控扁平PPO（ppo_main_26）",
        "kind": "dual_flat",
        "exp_id": "26",
        "arch": "dual_branch_risk_gated_flat",
        "description": "启用风险引导奖励 + 双分支风险门控网络，无分层规划与五级课程联合训练",
    },
}

DEFAULT_MODELS = ["hrl5_best", "flat21_base"]
PLOT_COLORS = ["#1f5aa6", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e"]
PLOT_STYLES = ["-", "--", "-.", ":", "-", "--"]


# =====================================================================
# 2. 路径解析与 Step 1 模型盘点校验
# =====================================================================

def resolve_hrl_paths(ckpt_file: str, config_file: str) -> Tuple[Optional[str], Optional[str]]:
    ckpt_candidates = [
        os.path.join(SCRIPT_DIR, "saved_models", ckpt_file),
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", "saved_models", ckpt_file)),
    ]
    cfg_candidates = [
        os.path.join(SCRIPT_DIR, config_file),
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", config_file)),
    ]
    ckpt_path = next((p for p in ckpt_candidates if os.path.isfile(p)), None)
    cfg_path = next((p for p in cfg_candidates if os.path.isfile(p)), None)
    return ckpt_path, cfg_path


def resolve_flat_paths(exp_id: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    folder_name = f"ppo_main_{exp_id}"
    base_candidates = [
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", folder_name)),
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", folder_name)),
    ]
    for base in base_candidates:
        ckpt = os.path.join(base, "saved_models", f"{exp_id}_checkpoint.pth")
        cfg = os.path.join(base, f"{exp_id}_config.json")
        src = os.path.join(base, f"ppo_main_{exp_id}.py")
        if os.path.isfile(ckpt):
            return ckpt, (cfg if os.path.isfile(cfg) else None), (src if os.path.isfile(src) else None)
    return None, None, None


def extract_obs_contract(cfg: Optional[dict]) -> dict:
    """提取观测构造与归一化相关核心参数，用于核对不同历史模型的一致性。"""
    if not cfg:
        return {}
    obs = cfg.get("obstacle_config") or {}
    dims = cfg.get("dims") or {}
    return {
        "state_dim": cfg.get("state_dim", dims.get("low_obs_dim")),
        "action_dim": cfg.get("action_dim", dims.get("n_low_actions")),
        "use_state_norm": cfg.get("use_state_norm"),
        "up": cfg.get("up"),
        "down": cfg.get("down"),
        "obstacle_pos_scale": obs.get("obstacle_pos_scale"),
        "obstacle_vel_scale": obs.get("obstacle_vel_scale"),
        "ttc_max": obs.get("ttc_max"),
        "obstacle_radius": obs.get("obstacle_radius"),
        "ee_radius": obs.get("ee_radius"),
        "safety_margin": obs.get("safety_margin"),
        "use_risk_guidance_reward": bool(obs.get("use_risk_guidance_reward", False)),
    }


def inspect_and_verify_models(model_names: List[str], device: torch.device) -> Dict[str, dict]:
    """
    Step 1 盘点：检查目标 checkpoint 是否存在、打印 state_dict shape、
    核对观测构造与归一化参数一致性，并执行 strict=True 权重加载校验。
    """
    ref_contract = {
        "state_dim": hrl_main.LOW_OBS_DIM,
        "action_dim": hrl_main.N_LOW_ACTIONS,
        "use_state_norm": bool(hrl_main.use_state_norm),
        "up": hrl_main.up,
        "down": hrl_main.down,
        "obstacle_pos_scale": hrl_main.obstacle_config["obstacle_pos_scale"],
        "obstacle_vel_scale": hrl_main.obstacle_config["obstacle_vel_scale"],
        "ttc_max": hrl_main.obstacle_config["ttc_max"],
        "obstacle_radius": hrl_main.obstacle_config["obstacle_radius"],
        "ee_radius": hrl_main.obstacle_config["ee_radius"],
        "safety_margin": hrl_main.obstacle_config["safety_margin"],
    }

    print("=" * 78)
    print("Step 1：历史模型盘点、观测一致性核对与 strict=True 加载校验")
    print("=" * 78)
    print("评测环境观测基准配置：", json.dumps(ref_contract, ensure_ascii=False))

    inventory: Dict[str, dict] = {}
    for name in model_names:
        if name not in MODEL_REGISTRY:
            raise ValueError(f"未知模型代号：{name}，可选：{list(MODEL_REGISTRY.keys())}")
        spec = MODEL_REGISTRY[name]
        kind = spec["kind"]

        if kind == "hrl":
            ckpt_path, cfg_path = resolve_hrl_paths(spec["ckpt_file"], spec["config_file"])
            src_path = os.path.join(SCRIPT_DIR, "hrl_main.py")
        else:
            ckpt_path, cfg_path, src_path = resolve_flat_paths(spec["exp_id"])

        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"找不到模型 {name} 的 checkpoint 文件！")

        cfg = None
        if cfg_path and os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if cfg is None and isinstance(ckpt.get("run_config"), dict):
            cfg = ckpt["run_config"]

        contract = extract_obs_contract(cfg)
        obs_diffs = {}
        for k, ref_v in ref_contract.items():
            if k in contract and contract[k] is not None and contract[k] != ref_v:
                obs_diffs[k] = {"model": contract[k], "eval_env": ref_v}

        # strict=True 加载自检
        shapes = {}
        if kind == "hrl":
            rc = ckpt.get("run_config") or {}
            low_h = int((rc.get("low_ppo_config") or {}).get("hidden_dim", hrl_main.LOW_PPO_CONFIG["hidden_dim"]))
            high_h = int((rc.get("high_ppo_config") or {}).get("hidden_dim", hrl_main.HIGH_PPO_CONFIG["hidden_dim"]))
            low_net = hrl_main.PolicyNet(hrl_main.LOW_OBS_DIM, low_h, hrl_main.N_LOW_ACTIONS, base_dim=6)
            high_net = hrl_main.PolicyNet(
                hrl_main.HIGH_OBS_DIM, high_h, hrl_main.SubgoalSpace.N_OPTIONS, base_dim=hrl_main.HIGH_BASE_DIM
            )
            low_net.load_state_dict(ckpt["low_actor_state_dict"], strict=True)
            high_net.load_state_dict(ckpt["high_actor_state_dict"], strict=True)
            shapes["low_actor"] = {k: list(v.shape) for k, v in ckpt["low_actor_state_dict"].items()}
            shapes["high_actor"] = {k: list(v.shape) for k, v in ckpt["high_actor_state_dict"].items()}
            # 前向冒烟
            with torch.no_grad():
                out_lo = low_net(torch.zeros(1, hrl_main.LOW_OBS_DIM))
                out_hi = high_net(torch.zeros(1, hrl_main.HIGH_OBS_DIM))
            assert tuple(out_lo.shape) == (1, hrl_main.N_LOW_ACTIONS)
            assert tuple(out_hi.shape) == (1, hrl_main.SubgoalSpace.N_OPTIONS)
        elif kind == "legacy_flat":
            sd = ckpt["actor_state_dict"]
            hidden_dim = int(sd["fc1.weight"].shape[0])
            state_dim = int(sd["fc1.weight"].shape[1])
            action_dim = int(sd["fc2.weight"].shape[0])
            net = LegacyFlatPolicyNet(state_dim=state_dim, hidden_dim=hidden_dim, action_dim=action_dim)
            net.load_state_dict(sd, strict=True)
            shapes["actor"] = {k: list(v.shape) for k, v in sd.items()}
            with torch.no_grad():
                out = net(torch.zeros(1, state_dim))
            assert tuple(out.shape) == (1, action_dim)
        elif kind == "dual_flat":
            sd = ckpt["actor_state_dict"]
            hidden_dim = int(sd["fusion_fc1.weight"].shape[0])
            net = hrl_main.PolicyNet(hrl_main.LOW_OBS_DIM, hidden_dim, hrl_main.N_LOW_ACTIONS, base_dim=6)
            net.load_state_dict(sd, strict=True)
            shapes["actor"] = {k: list(v.shape) for k, v in sd.items()}
            with torch.no_grad():
                out = net(torch.zeros(1, hrl_main.LOW_OBS_DIM))
            assert tuple(out.shape) == (1, hrl_main.N_LOW_ACTIONS)
        else:
            raise ValueError(f"不支持的模型类型：{kind}")

        record = {
            "name": name,
            "label": spec["label"],
            "kind": kind,
            "arch": spec["arch"],
            "description": spec["description"],
            "ckpt_path": ckpt_path,
            "config_path": cfg_path,
            "source_path": src_path,
            "obs_contract": contract,
            "obs_diffs_vs_eval_env": obs_diffs,
            "strict_load_ok": True,
            "tensor_shapes": shapes,
            "device": str(device),
        }
        inventory[name] = record

        print(f"\n[{name}] {spec['label']}")
        print(f"  Checkpoint : {ckpt_path}")
        print(f"  Config     : {cfg_path}")
        print(f"  Source     : {src_path}")
        print(f"  结构匹配   : {spec['arch']} -> load_state_dict(strict=True) [PASS]")
        print(f"  风险引导奖 : {contract.get('use_risk_guidance_reward')}")
        if obs_diffs:
            print(f"  观测差异   : {obs_diffs}")
        else:
            print("  观测一致性 : state_dim=15 / use_state_norm=True / pos_scale=100 / vel_scale=10 / ttc_max=50 完全一致")
        for sub_name, sub_shapes in shapes.items():
            preview = ", ".join(f"{k}:{tuple(v)}" for k, v in list(sub_shapes.items())[:6])
            more = f" ... (共 {len(sub_shapes)} 个张量)" if len(sub_shapes) > 6 else ""
            print(f"  {sub_name} keys: {preview}{more}")

    print("\n" + "=" * 78)
    return inventory


# =====================================================================
# 3. 构建评测 Runner
# =====================================================================

def build_runner_for_model(
    model_name: str,
    inv_item: dict,
    env: hrl_main.DeltaEnv,
    device: torch.device,
) -> Tuple[hrl_main.HRLRunner, dict, str, str]:
    """
    根据模型类型构建 HRLRunner，返回 (runner, info, high_mode, low_mode)。
    """
    kind = inv_item["kind"]
    ckpt_path = inv_item["ckpt_path"]
    low_mode = "sample"

    if kind == "hrl":
        # 直接复用 hrl_main.build_test_runner，保证与 test1 中 hrl5_best 逐位一致
        spec = {"name": model_name, "type": "hrl", "file": ckpt_path}
        runner, info = hrl_main.build_test_runner(spec, ckpt_path, env, device)
        high_mode = "policy"
    elif kind == "dual_flat":
        spec = {"name": model_name, "type": "flat", "file": ckpt_path}
        runner, info = hrl_main.build_test_runner(spec, ckpt_path, env, device)
        high_mode = "fixed0"
    elif kind == "legacy_flat":
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["actor_state_dict"]
        hidden_dim = int(sd["fc1.weight"].shape[0])
        state_dim = int(sd["fc1.weight"].shape[1])
        action_dim = int(sd["fc2.weight"].shape[0])
        actor = LegacyFlatPolicyNet(state_dim=state_dim, hidden_dim=hidden_dim, action_dim=action_dim)
        actor.load_state_dict(sd, strict=True)
        low_agent = InferenceActorAgent(actor, device=device)

        hrl_cfg = copy.deepcopy(hrl_main.HRL_CONFIG)
        collision_radius = (
            float(env.ee_radius) + float(env.default_obstacle_radius) + float(env.safety_margin)
        )
        subgoal_space = hrl_main.SubgoalSpace(hrl_cfg, collision_radius=collision_radius)
        runner = hrl_main.HRLRunner(
            env=env,
            high_agent=None,
            low_agent=low_agent,
            subgoal_space=subgoal_space,
            hrl_cfg=hrl_cfg,
            episode_max_steps=hrl_main.episode_max_steps,
            high_gamma=hrl_main.HIGH_PPO_CONFIG["gamma"],
        )
        info = {
            "type": "legacy_flat",
            "path": ckpt_path,
            "note": inv_item["description"],
            "saved_at_episode": ckpt.get("total_episodes"),
            "hidden_dim": hidden_dim,
            "state_dim": state_dim,
            "action_dim": action_dim,
        }
        high_mode = "fixed0"
    else:
        raise ValueError(f"未知模型类型：{kind}")

    info["label"] = inv_item["label"]
    info["arch"] = inv_item["arch"]
    info["description"] = inv_item["description"]
    info["high_mode"] = high_mode
    info["low_mode"] = low_mode
    return runner, info, high_mode, low_mode


def probe_real_simulator(timeout_sec: float = 3.0) -> Tuple[float, float, float]:
    """在启动真实仿真测试前，快速探测本机 Delta UDP 仿真器（127.0.0.1:12502）是否在线。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout_sec)
    try:
        sock.bind(("127.0.0.1", 7788))
        sock.sendto(b"0,0,0", ("127.0.0.1", 12502))
        recv_data, _ = sock.recvfrom(1024)
        msg = recv_data.decode("utf-8")
        parts = msg.rsplit("|", 18)
        xyz = [float(v) for v in parts[9].rsplit(",", 2)]
        return xyz[0], xyz[1], xyz[2]
    except socket.timeout as e:
        raise RuntimeError(
            "连接本机 Delta UDP 仿真器（127.0.0.1:12502）超时！\n"
            "请先启动 Delta 机器人仿真器并监听 12502 端口，再运行 --mode real。"
        ) from e
    finally:
        sock.close()


# =====================================================================
# 4. 统计汇总、配对检验与典型回合筛选
# =====================================================================

def summarize_rows_extended(rows: List[dict]) -> dict:
    """在 hrl_main.summarize_test_rows 基础上，补充各难度的平均最小安全余量与风险中断统计。"""
    base = hrl_main.summarize_test_rows(rows)
    if not rows:
        return base

    base["total_risk_interrupts"] = int(sum(r.get("n_risk_interrupts", 0) for r in rows))
    base["risk_interrupt_episode_rate"] = float(
        np.mean([1.0 if r.get("n_risk_interrupts", 0) > 0 else 0.0 for r in rows])
    )
    for lvl, d in base["by_level"].items():
        sub = [r for r in rows if str(r["obstacle_curriculum_level"]) == lvl]
        clrs = [
            float(r["min_obstacle_clearance"])
            for r in sub
            if r["min_obstacle_clearance"] is not None and math.isfinite(float(r["min_obstacle_clearance"]))
        ]
        d["mean_min_clearance"] = float(np.mean(clrs)) if clrs else None
        d["mean_return"] = float(np.mean([r["return"] for r in sub])) if sub else None
    return base


def significance_tag(p: float) -> str:
    if p < 0.001:
        return "*** (p < 0.001)"
    if p < 0.01:
        return "** (p < 0.01)"
    if p < 0.05:
        return "* (p < 0.05)"
    return "n.s. (p >= 0.05)"


def select_typical_comparison_episodes(
    baseline_name: str,
    other_names: List[str],
    results: Dict[str, Dict[int, dict]],
    min_count: int = 5,
    max_count: int = 8,
) -> List[dict]:
    """
    选取至少 5 个（最多 8 个）hrl5_best 成功而对照组碰撞的典型 guard/cross 回合，
    优先选择 hrl5_best 实际触发绕行/退避且 guard 与 cross 分布均衡的回合。
    """
    if baseline_name not in results or not other_names:
        return []

    common_eps = sorted(set(results[baseline_name].keys()).intersection(*(results[n].keys() for n in other_names)))
    candidates = []
    for ep in common_eps:
        base_r = results[baseline_name][ep]
        if not bool(base_r["safe_success"]):
            continue
        other_coll = [n for n in other_names if bool(results[n][ep]["collision"])]
        other_fail = [n for n in other_names if not bool(results[n][ep]["safe_success"])]
        if not other_fail:
            continue
        lvl = str(base_r["obstacle_curriculum_level"])
        n_detour = int(sum(base_r.get(f"option_count_{i}", 0) for i in range(1, hrl_main.SubgoalSpace.N_OPTIONS)))
        n_intr = int(base_r.get("n_risk_interrupts", 0))
        base_clr = base_r.get("min_obstacle_clearance")
        base_clr_val = float(base_clr) if (base_clr is not None and math.isfinite(float(base_clr))) else -1e9
        candidates.append({
            "episode": ep,
            "seed": int(base_r["seed"]),
            "level": lvl,
            "is_guard_or_cross": lvl in ("guard", "cross"),
            "n_other_coll": len(other_coll),
            "other_coll_models": other_coll,
            "other_fail_models": other_fail,
            "baseline_detour_count": n_detour,
            "baseline_risk_interrupts": n_intr,
            "baseline_min_clearance": base_clr_val,
            "baseline_steps": int(base_r["steps"]),
        })

    # 排序优先级：guard/cross > 对照发生碰撞 > 基准触发绕行/退避 > 碰撞模型多 > 轮次号
    candidates.sort(
        key=lambda c: (
            0 if c["is_guard_or_cross"] else 1,
            0 if c["n_other_coll"] > 0 else 1,
            0 if c["baseline_detour_count"] > 0 else 1,
            -c["n_other_coll"],
            -c["baseline_detour_count"],
            -c["baseline_risk_interrupts"],
            c["episode"],
        )
    )

    # 尽量在 guard 和 cross 间均衡选取（各最多 4 个，总计最多 max_count 个）
    selected: List[dict] = []
    used_eps = set()
    guard_pool = [c for c in candidates if c["level"] == "guard" and c["n_other_coll"] > 0]
    cross_pool = [c for c in candidates if c["level"] == "cross" and c["n_other_coll"] > 0]

    for idx in range(max_count):
        if len(selected) >= max_count:
            break
        for pool in (guard_pool, cross_pool):
            if idx < len(pool) and len(selected) < max_count:
                if pool[idx]["episode"] not in used_eps:
                    selected.append(pool[idx])
                    used_eps.add(pool[idx]["episode"])

    # 若 guard + cross 碰撞回合不足 min_count，从剩余候选中补足
    if len(selected) < min_count:
        for c in candidates:
            if len(selected) >= min_count:
                break
            if c["episode"] not in used_eps:
                selected.append(c)
                used_eps.add(c["episode"])

    selected.sort(key=lambda c: c["episode"])
    return selected


# =====================================================================
# 5. 对照轨迹图（200 DPI）与原始 CSV 导出
# =====================================================================

def plot_comparison_episode(
    ep: int,
    seed: int,
    names: List[str],
    rows: Dict[str, dict],
    trajs: Dict[str, List[dict]],
    out_file: str,
    collision_radius: float,
    success_radius: float,
    dpi: int = 200,
):
    """绘制四联对比轨迹图（俯视 x-y、高度 z-t、安全余量 clearance-t、目标距离 dist-t）。"""
    ink, muted, grid = "#0b0b0b", "#777777", "#e0e0e0"
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.2))
    ax_top, ax_z = axes[0]
    ax_clr, ax_dist = axes[1]

    plotted = [n for n in names if n in trajs and trajs[n]]
    longest = max((trajs[n] for n in plotted), key=len)
    first_row = rows[plotted[0]]

    ob_t = [p["t"] for p in longest if p["obstacle_x"] is not None]
    ob_x = [p["obstacle_x"] for p in longest if p["obstacle_x"] is not None]
    ob_y = [p["obstacle_y"] for p in longest if p["obstacle_x"] is not None]
    ob_z = [p["obstacle_z"] for p in longest if p["obstacle_x"] is not None]
    if ob_x:
        ax_top.plot(ob_x, ob_y, linestyle=":", color=muted, linewidth=1.5, label="obstacle path")
        ax_top.add_patch(
            plt.Circle(
                (ob_x[0], ob_y[0]),
                collision_radius,
                fill=False,
                edgecolor=muted,
                linewidth=1.0,
                linestyle="-",
                label="obstacle at t=0 (collision zone)",
            )
        )
        ax_z.plot(ob_t, ob_z, linestyle=":", color=muted, linewidth=1.5)

    gx, gy, gz = first_row["target_x"], first_row["target_y"], first_row["target_z"]
    ax_top.plot([gx], [gy], marker="*", markersize=14, color=ink, linestyle="none", label="goal")
    ax_top.add_patch(plt.Circle((gx, gy), success_radius, fill=False, edgecolor=ink, linewidth=0.9))
    start = longest[0]
    ax_top.plot([start["ee_x"]], [start["ee_y"]], marker="o", markersize=8, color=ink, linestyle="none", label="start")
    ax_z.axhline(gz, color=ink, linewidth=0.8)
    ax_clr.axhline(0.0, color=ink, linewidth=0.9, linestyle="--")
    ax_dist.axhline(success_radius, color=ink, linewidth=0.8)

    for n in plotted:
        i = names.index(n)
        color = PLOT_COLORS[i % len(PLOT_COLORS)]
        style = PLOT_STYLES[i % len(PLOT_STYLES)]
        tr = trajs[n]
        t = [p["t"] for p in tr]
        label = f"{n}: {hrl_main._test_outcome_text(rows[n])}"

        ax_top.plot([p["ee_x"] for p in tr], [p["ee_y"] for p in tr], color=color, linestyle=style, linewidth=2.0, label=label)
        ax_z.plot(t, [p["ee_z"] for p in tr], color=color, linestyle=style, linewidth=2.0)
        ax_dist.plot(t, [p["dist_goal"] for p in tr], color=color, linestyle=style, linewidth=2.0)

        clr_pts = [
            (p["t"], p["clearance"])
            for p in tr
            if p["clearance"] is not None and math.isfinite(p["clearance"])
        ]
        if clr_pts:
            ax_clr.plot([a for a, _ in clr_pts], [b for _, b in clr_pts], color=color, linestyle=style, linewidth=2.0)
            det = [
                (p["t"], p["clearance"])
                for p in tr
                if p["option"] not in (None, 0)
                and p["clearance"] is not None
                and math.isfinite(p["clearance"])
            ]
            if det:
                ax_clr.plot([a for a, _ in det], [b for _, b in det], marker="o", markersize=4.5, linestyle="none", color=color)

        sg_seen = set()
        for p in tr:
            if p["option"] not in (None, 0) and p["subgoal_x"] is not None:
                key = (round(p["subgoal_x"], 3), round(p["subgoal_y"], 3), p["option"])
                if key not in sg_seen:
                    sg_seen.add(key)
                    ax_top.plot(
                        [p["subgoal_x"]],
                        [p["subgoal_y"]],
                        marker="D",
                        markersize=7,
                        markerfacecolor="none",
                        markeredgewidth=1.5,
                        color=color,
                        linestyle="none",
                    )

        hit = [p for p in tr if p["collision"]]
        if hit and hit[0]["obstacle_x"] is not None:
            h = hit[0]
            ax_top.add_patch(
                plt.Circle(
                    (h["obstacle_x"], h["obstacle_y"]),
                    collision_radius,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.5,
                    linestyle="--",
                )
            )
            ax_top.plot(
                [h["ee_x"]],
                [h["ee_y"]],
                marker="X",
                markersize=11,
                color=color,
                markeredgecolor="#ffffff",
                linestyle="none",
            )

    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_title("Top view (x-y)   diamond=detour subgoal, X+dashed circle=collision", fontsize=10)
    ax_top.set_xlabel("x (mm)")
    ax_top.set_ylabel("y (mm)")
    ax_z.set_title("Height z vs step (dotted=obstacle, thin line=goal z)", fontsize=10)
    ax_z.set_xlabel("step")
    ax_z.set_ylabel("z (mm)")
    ax_clr.set_title("Clearance to obstacle (<=0 collision; dots=detour/retreat)", fontsize=10)
    ax_clr.set_xlabel("step")
    ax_clr.set_ylabel("clearance (mm)")
    ax_dist.set_title("Distance to goal (thin line=success radius)", fontsize=10)
    ax_dist.set_xlabel("step")
    ax_dist.set_ylabel("distance (mm)")

    for ax in (ax_top, ax_z, ax_clr, ax_dist):
        ax.grid(True, color=grid, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#444444", labelsize=9)

    handles, labels = ax_top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        f"Patent Comparison - Episode {ep}   seed={seed}   level={first_row['obstacle_curriculum_level']}",
        fontsize=12,
    )
    n_legend_rows = (len(labels) + 1) // 2
    fig.tight_layout(rect=[0, 0.03 + 0.025 * n_legend_rows, 1, 0.96])
    fig.savefig(out_file, dpi=dpi)
    plt.close(fig)


# =====================================================================
# 6. 主评测流程
# =====================================================================

def run_ablation(args):
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_names:
        raise ValueError("--models 不能为空")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("指定了 --device cuda，但当前无可用 GPU")
        device = torch.device(args.device)

    # Step 1：盘点与 strict=True 校验
    inventory = inspect_and_verify_models(model_names, device=device)
    if args.inventory_only:
        print("已完成 --inventory-only 盘点与加载校验，退出。")
        return

    use_mock = args.mode == "mock"
    hrl_main.USE_MOCK_ROBOT = use_mock

    if not use_mock:
        print("正在探测本机 Delta UDP 仿真器（127.0.0.1:12502）...")
        x0, z0, y0 = probe_real_simulator(timeout_sec=3.0)
        print(f"真实仿真器连接正常：robot(0,0,0) -> (x={x0:.3f}, y={y0:.3f}, z={z0:.3f})")

    out_dir = os.path.abspath(args.out_dir)
    cache_dir = os.path.join(out_dir, "_cache")
    plot_dir = os.path.join(out_dir, "plots")
    traj_dir = os.path.join(out_dir, "trajectories")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    obs_cfg = copy.deepcopy(hrl_main.obstacle_config)
    level_probs = obs_cfg["obstacle_param_curriculum_config"]["level_probs"]
    n_episodes = int(args.episodes)
    seed0 = int(args.seed)
    episodes = list(range(1, n_episodes + 1))

    print("\n" + "=" * 78)
    print(f"开始专利对照测试 | 模式: {args.mode} | 轮数: {n_episodes} | 种子: {seed0}+ep | 设备: {device}")
    print(f"测试模型: {model_names}")
    print(f"难度分布: {level_probs}")
    print(f"输出目录: {out_dir}")
    print("=" * 78)

    results: Dict[str, Dict[int, dict]] = {n: {} for n in model_names}
    trajs: Dict[str, Dict[int, List[dict]]] = {n: {} for n in model_names}
    model_infos: Dict[str, dict] = {}
    interrupted = False
    t_start = time.time()

    try:
        for name in model_names:
            cache_file = os.path.join(
                cache_dir, f"{name}_ep{n_episodes}_seed{seed0}_{args.mode}.pkl"
            )
            if args.resume and os.path.isfile(cache_file):
                with open(cache_file, "rb") as f:
                    cached = pickle.load(f)
                if (
                    cached.get("n_episodes") == n_episodes
                    and cached.get("seed") == seed0
                    and cached.get("mode") == args.mode
                    and cached.get("level_probs") == level_probs
                ):
                    results[name] = cached["rows"]
                    trajs[name] = cached["trajs"]
                    model_infos[name] = cached["info"]
                    print(f"\n[{name}] 命中断点缓存，直接加载 {len(results[name])} 轮结果：{cache_file}")
                    continue

            env = hrl_main.make_env(obs_cfg)
            runner, info, high_mode, low_mode = build_runner_for_model(
                name, inventory[name], env, device
            )
            model_infos[name] = info

            print(f"\n[{name}] {info['label']}")
            print(f"  文件：{info['path']}")
            print(f"  高层：{high_mode} | 低层：{low_mode}")

            with torch.no_grad():
                with tqdm(total=len(episodes), desc=f"评测 {name}") as pbar:
                    for ep in episodes:
                        s = seed0 + ep
                        random.seed(s)
                        np.random.seed(s % (2 ** 32))
                        torch.manual_seed(s)

                        tracker, _, _ = runner.run_episode(
                            high_mode=high_mode,
                            low_mode=low_mode,
                            high_buf=None,
                            low_buf=None,
                            random_k=False,
                            record=True,
                        )
                        row = {"model": name, "model_label": info["label"], "seed": s}
                        row.update(tracker.to_row(ep))

                        # NaN / Inf 防护校验
                        for chk_k in ("return", "final_distance", "steps"):
                            val = row.get(chk_k)
                            if val is None or not math.isfinite(float(val)):
                                raise RuntimeError(f"[{name}] 第 {ep} 轮检测到非法数值 {chk_k}={val}")

                        results[name][ep] = row
                        trajs[name][ep] = tracker.trajectory

                        done_rows = results[name].values()
                        pbar.set_postfix({
                            "safe": f"{np.mean([r['safe_success'] for r in done_rows]):.3f}",
                            "coll": f"{np.mean([r['collision'] for r in done_rows]):.3f}",
                            "term": row["terminal_reason"],
                        })
                        pbar.update(1)

            info["max_abs_option0_obs_diff"] = float(runner.max_abs_option0_diff)
            with open(cache_file, "wb") as f:
                pickle.dump(
                    {
                        "n_episodes": n_episodes,
                        "seed": seed0,
                        "mode": args.mode,
                        "level_probs": level_probs,
                        "info": info,
                        "rows": results[name],
                        "trajs": trajs[name],
                    },
                    f,
                )
            print(f"  [{name}] 已保存断点缓存：{cache_file}")

    except KeyboardInterrupt:
        interrupted = True
        print("\n检测到用户中断，正在保存已完成模型的统计结果...")

    # =================================================================
    # 汇总与配对检验
    # =================================================================
    tested = [n for n in model_names if results[n]]
    summaries = {
        n: summarize_rows_extended([results[n][ep] for ep in sorted(results[n])])
        for n in tested
    }

    baseline = tested[0]
    paired_records = []
    paired_map = {}
    for other in tested[1:]:
        p = hrl_main.paired_compare(results[baseline], results[other])
        paired_map[f"{other}_vs_{baseline}"] = p
        paired_records.append({
            "对比模型(B)": other,
            "基准模型(A)": baseline,
            "共同轮数": p["n_common"],
            "都成功": p["both_success"],
            "仅基准成功": p["only_baseline_success"],
            "仅对比模型成功": p["only_this_success"],
            "都失败": p["both_fail"],
            "成功率差(B-A)": p["success_rate_diff"],
            "精确McNemar_p值": p["mcnemar_p"],
            "显著性": significance_tag(p["mcnemar_p"]),
            "场景不一致轮数": p["scenario_mismatch"],
        })

    # 若测了超过 2 个模型，补充相邻模型配对
    for i in range(1, len(tested) - 1):
        m_a, m_b = tested[i], tested[i + 1]
        p = hrl_main.paired_compare(results[m_a], results[m_b])
        paired_map[f"{m_b}_vs_{m_a}"] = p
        paired_records.append({
            "对比模型(B)": m_b,
            "基准模型(A)": m_a,
            "共同轮数": p["n_common"],
            "都成功": p["both_success"],
            "仅基准成功": p["only_baseline_success"],
            "仅对比模型成功": p["only_this_success"],
            "都失败": p["both_fail"],
            "成功率差(B-A)": p["success_rate_diff"],
            "精确McNemar_p值": p["mcnemar_p"],
            "显著性": significance_tag(p["mcnemar_p"]),
            "场景不一致轮数": p["scenario_mismatch"],
        })

    mismatch_total = int(sum(p["scenario_mismatch"] for p in paired_map.values()))
    if mismatch_total != 0:
        raise RuntimeError(f"逐轮场景校验失败：scenario_mismatch = {mismatch_total}（应严格为 0）！")

    # =================================================================
    # 典型对照回合筛选 + 绘图 + 原始 CSV 导出
    # =================================================================
    probe_env = hrl_main.make_env(obs_cfg)
    collision_radius = (
        float(probe_env.ee_radius)
        + float(probe_env.default_obstacle_radius)
        + float(probe_env.safety_margin)
    )
    success_radius = float(probe_env.success_radius)

    selected_eps = select_typical_comparison_episodes(
        baseline_name=baseline,
        other_names=tested[1:],
        results=results,
        min_count=5,
        max_count=8,
    )

    plot_files = []
    traj_files = []
    combined_traj_rows = []
    if selected_eps:
        os.makedirs(plot_dir, exist_ok=True)
        os.makedirs(traj_dir, exist_ok=True)
        for item in selected_eps:
            ep = item["episode"]
            lvl = item["level"]
            ep_seed = item["seed"]
            rows_ep = {n: results[n][ep] for n in tested if ep in results[n]}
            trajs_ep = {n: trajs[n][ep] for n in tested if ep in trajs[n]}

            out_png = os.path.join(plot_dir, f"ablation_ep{ep:04d}_{lvl}.png")
            plot_comparison_episode(
                ep=ep,
                seed=ep_seed,
                names=tested,
                rows=rows_ep,
                trajs=trajs_ep,
                out_file=out_png,
                collision_radius=collision_radius,
                success_radius=success_radius,
                dpi=200,
            )
            plot_files.append(out_png)

            ep_traj_rows = []
            for n in tested:
                r = rows_ep[n]
                for pt in trajs_ep[n]:
                    rec = {
                        "model": n,
                        "model_label": model_infos[n]["label"],
                        "episode": ep,
                        "seed": ep_seed,
                        "level": lvl,
                        "target_x": r["target_x"],
                        "target_y": r["target_y"],
                        "target_z": r["target_z"],
                        "collision_radius": collision_radius,
                        "success_radius": success_radius,
                        "terminal_reason": r["terminal_reason"],
                        "safe_success": r["safe_success"],
                    }
                    rec.update(pt)
                    ep_traj_rows.append(rec)
                    combined_traj_rows.append(rec)

            out_csv = os.path.join(traj_dir, f"ep{ep:04d}_{lvl}_trajectories.csv")
            pd.DataFrame(ep_traj_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
            traj_files.append(out_csv)

    combined_traj_path = None
    if combined_traj_rows:
        combined_traj_path = os.path.join(out_dir, "selected_trajectories.csv")
        pd.DataFrame(combined_traj_rows).to_csv(combined_traj_path, index=False, encoding="utf-8-sig")

    # =================================================================
    # 导出 Excel 与 JSON
    # =================================================================
    summary_table = []
    level_table = []
    for n in tested:
        sm = summaries[n]
        info = model_infos[n]
        summary_table.append({
            "模型": n,
            "配置说明": info["label"],
            "网络类型": info["arch"],
            "高层模式": info["high_mode"],
            "低层模式": info["low_mode"],
            "轮数": sm["n_episodes"],
            "安全成功轮数": sm["safe_success"],
            "安全成功率": sm["safe_success_rate"],
            "95%Wilson下限": sm["safe_success_ci95"][0],
            "95%Wilson上限": sm["safe_success_ci95"][1],
            "碰撞率": sm["collision_rate"],
            "超时率": sm["timeout_rate"],
            "越界率": sm["out_of_workspace_rate"],
            "成功轮平均步数": sm["mean_steps_success"],
            "平均回报": sm["mean_return"],
            "进入危险区回合占比": sm["danger_rate"],
            "平均最小安全余量(mm)": sm["mean_min_clearance"],
            "绕行/退避触发回合占比": sm["detour_or_retreat_episode_rate"],
            "直达选项占比": sm["mean_frac_option0"],
            "风险中断总次数": sm["total_risk_interrupts"],
            "模型文件": info["path"],
        })
        for lvl, d in sm["by_level"].items():
            level_table.append({
                "模型": n,
                "配置说明": info["label"],
                "障碍物级别": lvl,
                "轮数": d["n"],
                "安全成功率": d["safe_success_rate"],
                "95%Wilson下限": d["safe_success_ci95"][0],
                "95%Wilson上限": d["safe_success_ci95"][1],
                "碰撞率": d["collision_rate"],
                "超时率": d["timeout_rate"],
                "成功轮平均步数": d["mean_steps_success"],
                "平均最小安全余量(mm)": d["mean_min_clearance"],
            })

    episode_rows = [results[n][ep] for n in tested for ep in sorted(results[n])]

    excel_path = os.path.join(out_dir, "ablation_results.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        pd.DataFrame(summary_table).to_excel(writer, sheet_name="总表", index=False)
        pd.DataFrame(level_table).to_excel(writer, sheet_name="分级别", index=False)
        if paired_records:
            pd.DataFrame(paired_records).to_excel(writer, sheet_name="逐轮配对McNemar", index=False)
        pd.DataFrame(episode_rows).to_excel(writer, sheet_name="每轮明细", index=False)

    summary_path = os.path.join(out_dir, "ablation_summary.json")
    summary_payload = {
        "protocol": {
            "mode": args.mode,
            "use_mock_robot": use_mock,
            "n_episodes": n_episodes,
            "seed": seed0,
            "high_mode": "sample",
            "low_mode": "sample",
            "level_probs": level_probs,
            "device": str(device),
            "scenario_mismatch_total": mismatch_total,
            "collision_radius": collision_radius,
            "success_radius": success_radius,
        },
        "inventory": inventory,
        "baseline": baseline,
        "models": {
            n: {"info": model_infos.get(n), "summary": summaries.get(n)}
            for n in tested
        },
        "paired_mcnemar": paired_map,
        "selected_comparison_episodes": selected_eps,
        "interrupted": interrupted,
        "execution_time_sec": time.time() - t_start,
        "paths": {
            "out_dir": out_dir,
            "summary_json": summary_path,
            "results_xlsx": excel_path,
            "selected_trajectories_csv": combined_traj_path,
            "plot_files": plot_files,
            "trajectory_files": traj_files,
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(hrl_main._to_jsonable(summary_payload), f, ensure_ascii=False, indent=2)

    # =================================================================
    # 控制台打印最终汇总
    # =================================================================
    print("\n" + "=" * 78)
    print(f"专利对照评测完成（共 {n_episodes} 轮，scenario_mismatch == {mismatch_total}，耗时 {time.time() - t_start:.1f}s）")
    print("=" * 78)
    for row in summary_table:
        steps_s = "-" if row["成功轮平均步数"] is None else f"{row['成功轮平均步数']:.2f}"
        clr_s = "-" if row["平均最小安全余量(mm)"] is None else f"{row['平均最小安全余量(mm)']:.2f}"
        print(
            f"[{row['模型']}] 安全成功率={row['安全成功率']:.4f} "
            f"(95%CI [{row['95%Wilson下限']:.4f}, {row['95%Wilson上限']:.4f}]) | "
            f"碰撞率={row['碰撞率']:.4f} | 超时率={row['超时率']:.4f} | 越界率={row['越界率']:.4f} | "
            f"成功步数={steps_s} | 回报={row['平均回报']:.2f} | 最小余量={clr_s}mm | "
            f"绕行回合={row['绕行/退避触发回合占比']:.1%}"
        )

    print("\n分级别安全成功率（碰撞率）：")
    for n in tested:
        parts = [
            f"{lvl}: {d['safe_success_rate']:.3f} (coll={d['collision_rate']:.3f}, n={d['n']})"
            for lvl, d in summaries[n]["by_level"].items()
        ]
        print(f"  {n}: " + " | ".join(parts))

    if paired_records:
        print("\n逐轮配对精确 McNemar 检验：")
        for pr in paired_records:
            print(
                f"  {pr['对比模型(B)']} vs {pr['基准模型(A)']}: "
                f"都成功={pr['都成功']}, 仅基准成功={pr['仅基准成功']}, 仅对比成功={pr['仅对比模型成功']}, 都失败={pr['都失败']} | "
                f"差值={pr['成功率差(B-A)']:+.4f} | p={pr['精确McNemar_p值']:.3e} ({pr['显著性']}) | "
                f"mismatch={pr['场景不一致轮数']}"
            )

    print(f"\n典型对比回合（{len(selected_eps)} 个）：{[c['episode'] for c in selected_eps]}")
    print(f"JSON 汇总：{summary_path}")
    print(f"Excel 报表：{excel_path}")
    if combined_traj_path:
        print(f"轨迹 CSV ：{combined_traj_path}（及 {len(traj_files)} 个单回合 CSV）")
    if plot_files:
        print(f"对比轨迹图：{len(plot_files)} 张 -> {plot_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Delta 机器人 HRL 动态避障专利对照测试脚本")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="逗号分隔的模型列表，默认 hrl5_best,flat21_base（可选：hrl5_best,flat26_dual,flat24_mlp,flat21_base）",
    )
    parser.add_argument("--mode", choices=["mock", "real"], default="real", help="仿真模式：mock 或 real（真实UDP仿真器）")
    parser.add_argument("--episodes", type=int, default=500, help="评测轮数（默认 500）")
    parser.add_argument("--seed", type=int, default=20261120, help="基准随机种子（默认 20261120）")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(SCRIPT_DIR, "ablation_patent"),
        help="输出目录（默认同目录下 ablation_patent/）",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="推理设备")
    parser.add_argument("--resume", action="store_true", help="启用单模型断点缓存续跑")
    parser.add_argument("--inventory-only", action="store_true", help="仅运行 Step 1 模型盘点与 strict=True 加载校验")
    return parser.parse_args()


if __name__ == "__main__":
    run_ablation(parse_args())
