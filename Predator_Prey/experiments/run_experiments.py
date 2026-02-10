#!/usr/bin/env python3
"""
Experiments defined in analysis.txt.

Experiment A (assumption difference, no additional learning):
  - Use a single base/shared checkpoint (pretrained with c=0).
  - Run *two* evaluation policies that share the same network weights:
      uni:  select the top-weight cluster (single-subgoal assumption)
      multi: sample a cluster according to weights (distribution-keeping assumption)
  - The only difference is the subgoal selection rule.
  - We record episode returns and tail-risk metrics, and write scenarios to visualize later.

Experiment B (with learning, post additional-training):
  - Evaluate learned uni policies and learned multi policies, matched by HDBSCAN parameter h.
  - Record the same distribution metrics per h, and emit scenarios to visualize.

Outputs (per run):
  - episodes.csv         (per-episode returns + scenario identifiers)
  - summary.json         (aggregate metrics)
  - to_visualize.json    (scenario list for qualitative inspection)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import multiprocessing
import sys
import concurrent.futures as cf
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tsom.algorithms.goal_inference import GoalInferenceConfig, rollout_based_goal_inference, rollout_based_goal_inference_with_stats, GoalInferenceResult
from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import (
    OpponentPolicy,
    OpponentPolicyModel,
    PreyPolicy,
    PreyPolicyConditional,
    PreyPolicyUnconditional,
    select_action_and_log_prob,
)

# repo-local loader
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.opponent_loader import load_opponent_set


# -----------------------
# metrics
# -----------------------


def _format_float(x: float, decimals: int = 4) -> float:
    """
    Format float to specified decimal places for consistent output.
    Handles NaN and inf values.
    """
    if math.isnan(x) or math.isinf(x):
        return x
    return round(x, decimals)


def _quantile(x: np.ndarray, q: float) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, 100.0 * q))


def _cvar_lower(x: np.ndarray, alpha: float) -> float:
    """
    CVaR of the *lower tail* (worst outcomes).
    alpha=0.05 => mean of the worst 5% samples.
    """
    if x.size == 0:
        return float("nan")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0,1], got {alpha}")
    n = int(math.ceil(alpha * x.size))
    n = max(1, min(n, x.size))
    xs = np.sort(x)
    return float(xs[:n].mean())


def summarize_returns(returns: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(returns), dtype=np.float32)
    return {
        "num_samples": float(arr.size),
        "mean": _format_float(float(arr.mean()) if arr.size else float("nan")),
        "std": _format_float(float(arr.std()) if arr.size else float("nan")),
        "min": _format_float(float(arr.min()) if arr.size else float("nan")),
        "max": _format_float(float(arr.max()) if arr.size else float("nan")),
        "median": _format_float(_quantile(arr, 0.5)),
        "q10": _format_float(_quantile(arr, 0.10)),
        "q05": _format_float(_quantile(arr, 0.05)),
        "cvar10": _format_float(_cvar_lower(arr, 0.10)),
        "cvar05": _format_float(_cvar_lower(arr, 0.05)),
    }


# -----------------------
# scenario + rollout
# -----------------------


@dataclass(frozen=True)
class Scenario:
    scenario_id: int
    opponent_index: int
    env_seed: int
    self_seed: int


def make_scenarios(
    num_scenarios: int,
    num_opponents: int,
    scenario_seed: int,
    env_seed_base: int,
    self_seed_base: int,
) -> List[Scenario]:
    rng = np.random.RandomState(int(scenario_seed))
    out: List[Scenario] = []
    for sid in range(int(num_scenarios)):
        opp_idx = int(rng.randint(0, max(1, num_opponents)))
        env_seed = int(env_seed_base + rng.randint(0, 1_000_000))
        self_seed = int(self_seed_base + rng.randint(0, 1_000_000))
        out.append(
            Scenario(
                scenario_id=sid,
                opponent_index=opp_idx,
                env_seed=env_seed,
                self_seed=self_seed,
            )
        )
    return out


def _choose_c(
    mode: str,
    s: np.ndarray,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    prey_policy_rollout: PreyPolicy,
    cfg_goal: GoalInferenceConfig,
    device: torch.device,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Produce c_t using rollout-based goal inference.
    - uni: choose the top cluster (cfg_goal.multimodal=False)
    - multi: sample cluster from weights (cfg_goal.multimodal=True)
    
    Returns:
        c: goal vector [goal_dim]
        stats: dict with metrics for logging
    """
    result: GoalInferenceResult = rollout_based_goal_inference_with_stats(
        s_t=s,
        opp_model=opp_model,
        dynamics=dynamics,
        cfg=cfg_goal,
        device=device,
        prey_policy=prey_policy_rollout,
        epsilon=0.0,
    )
    goal_mixture = result.goal_mixture
    cluster_sizes = result.cluster_sizes
    cluster_stabilities = result.cluster_stabilities
    S_T = result.S_T
    cluster_ids = result.cluster_ids
    
    # Initialize stats dict
    stats: Dict[str, Any] = {}
    
    # J: number of clusters in goal_mixture
    J = len(goal_mixture)
    stats["J"] = J
    stats["J_ge_1"] = 1 if J >= 1 else 0
    stats["J_ge_2"] = 1 if J >= 2 else 0
    
    if not goal_mixture:
        c = np.zeros((prey_policy_rollout.goal_dim,), dtype=np.float32)
        stats["c_norm"] = 0.0
        stats["c_is_zero"] = 1
        stats["cluster_sizes_mean"] = 0.0
        stats["cluster_stabilities_mean"] = 0.0
        stats["cluster_sizes_rank1"] = 0.0
        stats["cluster_stabilities_rank1"] = 0.0
        stats["cluster_sizes_rank2"] = 0.0
        stats["cluster_stabilities_rank2"] = 0.0
        stats["concentration_rho"] = 0.0
        stats["selected_rank"] = -1
        stats["assigned_ratio"] = 0.0
        return c, stats
    
    # Cluster sizes and stabilities (aligned to goal_mixture order)
    if cluster_sizes:
        stats["cluster_sizes_mean"] = float(np.mean(cluster_sizes))
        stats["cluster_sizes_rank1"] = float(cluster_sizes[0]) if len(cluster_sizes) >= 1 else 0.0
        stats["cluster_sizes_rank2"] = float(cluster_sizes[1]) if len(cluster_sizes) >= 2 else 0.0
    else:
        stats["cluster_sizes_mean"] = 0.0
        stats["cluster_sizes_rank1"] = 0.0
        stats["cluster_sizes_rank2"] = 0.0
    
    # Stabilities: extract from HDBSCAN cluster_stabilities (aligned to goal_mixture order)
    # Note: cluster_stabilities is sorted by weight desc, and goal_mixture contains the first
    # K_goal_max (or 1 if unimodal) clusters, so they are aligned.
    if cluster_stabilities and len(cluster_stabilities) > 0:
        # goal_mixture corresponds to the first len(goal_mixture) clusters in cluster_stabilities
        n_selected = len(goal_mixture)
        selected_stabilities = cluster_stabilities[:n_selected]
        if len(selected_stabilities) > 0:
            stats["cluster_stabilities_mean"] = float(np.mean(selected_stabilities))
            stats["cluster_stabilities_rank1"] = float(selected_stabilities[0]) if len(selected_stabilities) >= 1 else 0.0
            stats["cluster_stabilities_rank2"] = float(selected_stabilities[1]) if len(selected_stabilities) >= 2 else 0.0
        else:
            stats["cluster_stabilities_mean"] = 0.0
            stats["cluster_stabilities_rank1"] = 0.0
            stats["cluster_stabilities_rank2"] = 0.0
    else:
        stats["cluster_stabilities_mean"] = 0.0
        stats["cluster_stabilities_rank1"] = 0.0
        stats["cluster_stabilities_rank2"] = 0.0
    
    # Weights from goal_mixture (for concentration calculation)
    weights = np.asarray([w for _mu, w in goal_mixture], dtype=np.float32)
    
    # Concentration: rho = w_1 / sum(w)
    w_sum = float(weights.sum())
    if w_sum > 0:
        stats["concentration_rho"] = float(weights[0] / w_sum) if len(weights) >= 1 else 0.0
        if len(weights) >= 2 and weights[1] > 0:
            stats["concentration_w1_w2_ratio"] = float(weights[0] / weights[1])
        else:
            stats["concentration_w1_w2_ratio"] = float("inf") if len(weights) >= 1 else 0.0
    else:
        stats["concentration_rho"] = 0.0
        stats["concentration_w1_w2_ratio"] = 0.0
    
    # Assigned ratio: fraction of rollout samples assigned to clusters (not noise)
    if S_T is not None and len(S_T) > 0:
        K = len(S_T)
        # Count non-noise samples: use cluster_counts if available
        if result.cluster_counts and len(result.cluster_counts) > 0:
            n_assigned = sum(result.cluster_counts)
        else:
            # Fallback: if no clusters, all samples are noise
            n_assigned = 0
        stats["assigned_ratio"] = float(n_assigned / K) if K > 0 else 0.0
    else:
        stats["assigned_ratio"] = 0.0
    
    if mode == "uni":
        c = goal_mixture[0][0].astype(np.float32)
        stats["selected_rank"] = 0
    else:
        # Multi: sample from weights
        if w_sum > 0:
            p = weights / w_sum
        else:
            p = np.ones_like(weights) / float(len(weights))
        j = int(rng.choice(len(goal_mixture), p=p))
        c = goal_mixture[j][0].astype(np.float32)
        stats["selected_rank"] = j
    
    # c norm and zero check
    c_norm = float(np.linalg.norm(c))
    stats["c_norm"] = c_norm
    stats["c_is_zero"] = 1 if c_norm < 1e-6 else 0
    
    return c, stats


def run_episode(
    *,
    env: OpenAIMPEPredatorPreyEnv,
    prey_policy: PreyPolicy,
    opp_policy: OpponentPolicy,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    mode: str,  # "uni" or "multi"
    scenario: Scenario,
    cfg_goal: GoalInferenceConfig,
    device: torch.device,
    progress_every_steps: int = 0,
    log_prefix: str = "",
) -> Tuple[float, float, int, Dict[str, Any]]:
    """
    Returns: (prey_return, opp_return, steps, episode_stats)
    """
    # deterministic-ish episode init for MPE (scenario.reset_world uses numpy RNG)
    np.random.seed(int(scenario.env_seed))
    torch.manual_seed(int(scenario.self_seed))
    rng = np.random.RandomState(int(scenario.self_seed))

    s = env.reset()
    done = False
    steps = 0
    ret_prey = 0.0
    ret_opp = 0.0

    if log_prefix:
        print(
            f"[{log_prefix}] start: opp_idx={scenario.opponent_index} env_seed={scenario.env_seed} self_seed={scenario.self_seed}",
            flush=True,
        )

    prey_policy.eval()
    opp_policy.eval()
    opp_model.eval()
    dynamics.eval()

    # Per-step stats accumulation
    step_stats: List[Dict[str, Any]] = []

    while not done and steps < int(env._max_steps):  # type: ignore[attr-defined]
        s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)

        c, c_stats = _choose_c(
            mode=mode,
            s=s,
            opp_model=opp_model,
            dynamics=dynamics,
            prey_policy_rollout=prey_policy,  # rollout uses π_roll := π(s,c=0) inside goal_inference module
            cfg_goal=cfg_goal,
            device=device,
            rng=rng,
        )
        step_stats.append(c_stats)
        c_tensor = torch.tensor(c, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            dist_p = prey_policy(s_tensor, c_tensor)
            a_self, _ = select_action_and_log_prob(dist_p)
        a_self_int = int(a_self.item())

        with torch.no_grad():
            dist_o = opp_policy(s_tensor)
            a_opp, _ = select_action_and_log_prob(dist_o)
        a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

        step_out = env.step(a_self_int, a_opp_vec)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            s_next, r_self, _a_opp_taken, done, info = step_out
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            s_next, r_self, done, info = step_out
        else:
            raise ValueError(f"Unexpected env.step output length: {len(step_out)}")

        r_opp = float(info.get("r_opp", -float(r_self))) if isinstance(info, dict) else -float(r_self)
        ret_prey += float(r_self)
        ret_opp += float(r_opp)
        s = np.asarray(s_next, dtype=np.float32)
        steps += 1

        if progress_every_steps and (steps % int(progress_every_steps) == 0):
            print(
                f"[{log_prefix}] step={steps} ret_prey={ret_prey:.3f} ret_opp={ret_opp:.3f}",
                flush=True,
            )

    # Aggregate episode-level stats
    if not step_stats:
        episode_stats: Dict[str, Any] = {}
    else:
        # Fraction of steps with J > 0, J >= 2
        n_steps = len(step_stats)
        frac_J_ge_1 = sum(s.get("J_ge_1", 0) for s in step_stats) / n_steps if n_steps > 0 else 0.0
        frac_J_ge_2 = sum(s.get("J_ge_2", 0) for s in step_stats) / n_steps if n_steps > 0 else 0.0
        frac_J_0 = 1.0 - frac_J_ge_1
        frac_J_1 = sum(1 for s in step_stats if s.get("J", 0) == 1) / n_steps if n_steps > 0 else 0.0
        
        # Mean cluster sizes (rank 1, 2, overall)
        mean_cluster_sizes_rank1 = np.mean([s.get("cluster_sizes_rank1", 0.0) for s in step_stats])
        mean_cluster_sizes_rank2 = np.mean([s.get("cluster_sizes_rank2", 0.0) for s in step_stats])
        mean_cluster_sizes_mean = np.mean([s.get("cluster_sizes_mean", 0.0) for s in step_stats])
        
        # Mean stabilities (rank 1, 2, overall)
        mean_cluster_stabilities_rank1 = np.mean([s.get("cluster_stabilities_rank1", 0.0) for s in step_stats])
        mean_cluster_stabilities_rank2 = np.mean([s.get("cluster_stabilities_rank2", 0.0) for s in step_stats])
        mean_cluster_stabilities_mean = np.mean([s.get("cluster_stabilities_mean", 0.0) for s in step_stats])
        
        # c norm stats
        mean_c_norm = np.mean([s.get("c_norm", 0.0) for s in step_stats])
        p95_c_norm = np.percentile([s.get("c_norm", 0.0) for s in step_stats], 95) if step_stats else 0.0
        frac_c_zero = sum(s.get("c_is_zero", 0) for s in step_stats) / n_steps if n_steps > 0 else 0.0
        
        # Concentration
        mean_concentration_rho = np.mean([s.get("concentration_rho", 0.0) for s in step_stats])
        p10_concentration_rho = np.percentile([s.get("concentration_rho", 0.0) for s in step_stats], 10) if step_stats else 0.0
        
        # Multi: fraction of steps where non-top cluster was selected
        if mode == "multi":
            frac_non_top_choice = sum(1 for s in step_stats if s.get("selected_rank", 0) != 0) / n_steps if n_steps > 0 else 0.0
        else:
            frac_non_top_choice = 0.0
        
        # Assigned ratio (mean)
        mean_assigned_ratio = np.mean([s.get("assigned_ratio", 0.0) for s in step_stats])
        
        episode_stats = {
            "frac_J_0": _format_float(float(frac_J_0)),
            "frac_J_1": _format_float(float(frac_J_1)),
            "frac_J_ge_1": _format_float(float(frac_J_ge_1)),
            "frac_J_ge_2": _format_float(float(frac_J_ge_2)),
            "mean_cluster_sizes_rank1": _format_float(float(mean_cluster_sizes_rank1)),
            "mean_cluster_sizes_rank2": _format_float(float(mean_cluster_sizes_rank2)),
            "mean_cluster_sizes_mean": _format_float(float(mean_cluster_sizes_mean)),
            "mean_cluster_stabilities_rank1": _format_float(float(mean_cluster_stabilities_rank1)),
            "mean_cluster_stabilities_rank2": _format_float(float(mean_cluster_stabilities_rank2)),
            "mean_cluster_stabilities_mean": _format_float(float(mean_cluster_stabilities_mean)),
            "mean_c_norm": _format_float(float(mean_c_norm)),
            "p95_c_norm": _format_float(float(p95_c_norm)),
            "frac_c_zero": _format_float(float(frac_c_zero)),
            "mean_concentration_rho": _format_float(float(mean_concentration_rho)),
            "p10_concentration_rho": _format_float(float(p10_concentration_rho)),
            "frac_non_top_choice": _format_float(float(frac_non_top_choice)),
            "mean_assigned_ratio": _format_float(float(mean_assigned_ratio)),
        }
    
    return float(ret_prey), float(ret_opp), int(steps), episode_stats


# -----------------------
# loading
# -----------------------


@dataclass
class LoadedForGoalInference:
    ckpt_path: Path
    state_dim: int
    prey_action_dim: int
    opp_action_dim: int
    n_predators: int
    prey_policy: PreyPolicy
    opp_model: OpponentPolicyModel
    dynamics: DynamicsModel
    conf: Dict[str, Any]


def load_tsom_for_goal_inference(ckpt_path: Path, device: torch.device) -> LoadedForGoalInference:
    ckpt = torch.load(ckpt_path, map_location=device)
    conf = ckpt.get("config", {})

    env_tmp = OpenAIMPEPredatorPreyEnv(max_steps=10)
    state_dim = int(conf.get("state_dim", env_tmp.n_state))
    prey_action_dim = int(conf.get("prey_action_dim", env_tmp.n_action_prey))
    opp_action_dim = int(conf.get("opp_action_dim", env_tmp.n_action_predator))
    n_predators = int(getattr(env_tmp, "n_predators", 1))

    prey_policy = PreyPolicy(state_dim=state_dim, action_dim=prey_action_dim, goal_dim=int(conf.get("goal_dim", state_dim))).to(device)
    prey_policy.load_state_dict(ckpt["prey_policy"])
    prey_policy.eval()

    opp_model = OpponentPolicyModel(state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators).to(device)
    opp_model.load_state_dict(ckpt["opp_model"])
    opp_model.eval()

    if "dynamics" not in ckpt:
        raise ValueError(f"Checkpoint missing dynamics (required for goal inference): {ckpt_path}")
    dynamics = DynamicsModel(
        state_dim=state_dim,
        self_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
    ).to(device)
    dynamics.load_state_dict(ckpt["dynamics"])
    dynamics.eval()

    return LoadedForGoalInference(
        ckpt_path=ckpt_path,
        state_dim=state_dim,
        prey_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
        prey_policy=prey_policy,
        opp_model=opp_model,
        dynamics=dynamics,
        conf=conf,
    )


def load_fixed_opponents(opponent_set_dir: str, set_type: str, device: torch.device, state_dim: int, opp_action_dim: int, n_predators: int) -> List[OpponentPolicy]:
    data = load_opponent_set(set_type=set_type, opponent_set_dir=opponent_set_dir, indices=None, device="cpu")
    opponents: List[OpponentPolicy] = []
    for od in data:
        opp = OpponentPolicy(state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators).to(device)
        opp.load_state_dict(od["state_dict"])
        opp.eval()
        opponents.append(opp)
    if not opponents:
        raise RuntimeError(f"No opponents loaded from {opponent_set_dir} (set_type={set_type})")
    return opponents


# -----------------------
# IO helpers
# -----------------------


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -----------------------
# Experiment A
# -----------------------


def run_experiment_A(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    ckpt_path = Path(args.ckpt_base).resolve()
    loaded = load_tsom_for_goal_inference(ckpt_path, device)

    opponents = load_fixed_opponents(
        opponent_set_dir=str(args.opponent_set_dir),
        set_type=str(args.opponent_set),
        device=device,
        state_dim=loaded.state_dim,
        opp_action_dim=loaded.opp_action_dim,
        n_predators=loaded.n_predators,
    )

    scenarios = make_scenarios(
        num_scenarios=int(args.num_scenarios),
        num_opponents=len(opponents),
        scenario_seed=int(args.scenario_seed),
        env_seed_base=int(args.env_seed_base),
        self_seed_base=int(args.self_seed_base),
    )

    cfg_base = GoalInferenceConfig(
        rollout_depth=int(args.rollout_depth),
        num_rollouts=int(args.num_rollouts),
        n_self_actions=int(loaded.prey_action_dim),
        n_opp_actions=int(loaded.opp_action_dim),
        multimodal=False,  # will be overridden per run
        K_goal_max=int(args.K_goal_max),
        min_cluster_size=int(args.hdbscan_h),
        min_samples=int(args.hdbscan_h),
    )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = OpenAIMPEPredatorPreyEnv(max_steps=int(args.max_steps))

    rows: List[Dict[str, Any]] = []
    returns_by_mode: Dict[str, List[float]] = {"uni": [], "multi": []}

    for idx_sc, sc in enumerate(scenarios, start=1):
        opp = opponents[int(sc.opponent_index)]
        for mode in ("uni", "multi"):
            cfg = GoalInferenceConfig(**{**cfg_base.__dict__, "multimodal": bool(mode == "multi")})
            log_prefix = f"ExpA h={int(args.hdbscan_h)} {mode} scenario={idx_sc}/{len(scenarios)} sid={int(sc.scenario_id)}"
            r_prey, r_opp, steps, episode_stats = run_episode(
                env=env,
                prey_policy=loaded.prey_policy,
                opp_policy=opp,
                opp_model=loaded.opp_model,
                dynamics=loaded.dynamics,
                mode=mode,
                scenario=sc,
                cfg_goal=cfg,
                device=device,
                progress_every_steps=int(getattr(args, "progress_every_steps", 0) or 0),
                log_prefix=log_prefix,
            )
            returns_by_mode[mode].append(float(r_prey))
            row = {
                "experiment": "A",
                "ckpt": str(ckpt_path),
                "mode": mode,
                "scenario_id": int(sc.scenario_id),
                "opponent_index": int(sc.opponent_index),
                "env_seed": int(sc.env_seed),
                "self_seed": int(sc.self_seed),
                "prey_return": _format_float(float(r_prey)),
                "opp_return": _format_float(float(r_opp)),
                "steps": int(steps),
            }
            row.update(episode_stats)
            rows.append(row)

    _write_csv(out_dir / "episodes.csv", rows)

    summary = {
        "experiment": "A",
        "ckpt_base": str(ckpt_path),
        "opponent_set_dir": str(args.opponent_set_dir),
        "opponent_set": str(args.opponent_set),
        "num_scenarios": int(args.num_scenarios),
        "goal_inference": {
            "rollout_depth": int(args.rollout_depth),
            "num_rollouts": int(args.num_rollouts),
            "K_goal_max": int(args.K_goal_max),
            "hdbscan_h": int(args.hdbscan_h),
        },
        "metrics": {m: summarize_returns(returns_by_mode[m]) for m in ("uni", "multi")},
    }
    _write_json(out_dir / "summary.json", summary)

    # pick worst uni scenarios for visualization
    uni_rows = [r for r in rows if r["mode"] == "uni"]
    uni_rows.sort(key=lambda r: float(r["prey_return"]))
    n_pick = int(max(1, min(int(args.num_visualize), len(uni_rows))))
    picks = uni_rows[:n_pick]
    # attach matching multi result for same scenario_id
    multi_by_sid = {int(r["scenario_id"]): r for r in rows if r["mode"] == "multi"}
    to_viz = []
    for r in picks:
        sid = int(r["scenario_id"])
        mrow = multi_by_sid.get(sid, None)
        to_viz.append(
            {
                "scenario_id": sid,
                "opponent_index": int(r["opponent_index"]),
                "env_seed": int(r["env_seed"]),
                "self_seed": int(r["self_seed"]),
                "uni": {"prey_return": _format_float(float(r["prey_return"])), "opp_return": _format_float(float(r["opp_return"]))},
                "multi": (
                    {"prey_return": _format_float(float(mrow["prey_return"])), "opp_return": _format_float(float(mrow["opp_return"]))}
                    if mrow is not None
                    else None
                ),
                "note": "Visualize this scenario for qualitative comparison (uni vs multi).",
            }
        )
    _write_json(out_dir / "to_visualize.json", {"recommendations": to_viz})

    print(f"[Experiment A] done. out_dir={out_dir}", flush=True)


# -----------------------
# Experiment B
# -----------------------


def _discover_ckpts_by_h(root: Path, prefix: str) -> Dict[int, Path]:
    """
    Find checkpoints like:
      checkpoints/main_training/uni_add_from_ep45000_5k_h{h}/ep*/models.pt
    (train_phase1_mp.py writes epXXXX/models.pt next to the provided --ckpt_dir base.)
    """
    out: Dict[int, Path] = {}
    for d in root.glob(f"{prefix}_add_from_ep45000_5k_h*"):
        try:
            h_str = d.name.split("_h")[-1]
            h = int(h_str)
        except Exception:
            continue
        # Prefer latest ep*/models.pt (train_phase1_mp.py convention).
        candidates = list(d.glob("ep*/models.pt"))
        if candidates:
            def _ep_num(p: Path) -> int:
                try:
                    return int(p.parent.name.replace("ep", ""))
                except Exception:
                    return -1
            candidates.sort(key=_ep_num)
            out[h] = candidates[-1]
            continue
        # Fallback: if some runs used --ckpt_dir .../latest, and a wrapper wrote models.pt there.
        ckpt = d / "latest" / "models.pt"
        if ckpt.is_file():
            out[h] = ckpt
    return out


def _run_experiment_B_one_h(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Worker for Experiment B (one h).
    We keep this at top-level so it is picklable for multiprocessing.
    """
    h = int(payload["h"])
    device = torch.device(str(payload["device"]))
    max_steps = int(payload["max_steps"])

    ckpt_uni = Path(payload["ckpt_uni"]).resolve()
    ckpt_multi = Path(payload["ckpt_multi"]).resolve()

    # Load one to get dims for opponent loader (sanity / matching).
    first_loaded = load_tsom_for_goal_inference(ckpt_uni, device)
    opponents = load_fixed_opponents(
        opponent_set_dir=str(payload["opponent_set_dir"]),
        set_type=str(payload["opponent_set"]),
        device=device,
        state_dim=int(first_loaded.state_dim),
        opp_action_dim=int(first_loaded.opp_action_dim),
        n_predators=int(first_loaded.n_predators),
    )

    # Load policies/models for both modes.
    loaded_uni = load_tsom_for_goal_inference(ckpt_uni, device)
    loaded_multi = load_tsom_for_goal_inference(ckpt_multi, device)
    if loaded_uni.state_dim != loaded_multi.state_dim or loaded_uni.opp_action_dim != loaded_multi.opp_action_dim:
        raise ValueError(f"Dim mismatch between uni and multi for h={h}")

    env = OpenAIMPEPredatorPreyEnv(max_steps=max_steps)

    rows: List[Dict[str, Any]] = []
    returns_h: Dict[str, List[float]] = {"uni": [], "multi": []}

    scenarios_tuples: List[Tuple[int, int, int, int]] = payload["scenarios"]
    progress_every_steps = int(payload.get("progress_every_steps", 0) or 0)

    for idx_sc, (scenario_id, opponent_index, env_seed, self_seed) in enumerate(scenarios_tuples, start=1):
        sc = Scenario(
            scenario_id=int(scenario_id),
            opponent_index=int(opponent_index),
            env_seed=int(env_seed),
            self_seed=int(self_seed),
        )
        opp = opponents[int(sc.opponent_index)]
        for mode, loaded in (("uni", loaded_uni), ("multi", loaded_multi)):
            cfg = GoalInferenceConfig(
                rollout_depth=int(payload["rollout_depth"]),
                num_rollouts=int(payload["num_rollouts"]),
                n_self_actions=int(loaded.prey_action_dim),
                n_opp_actions=int(loaded.opp_action_dim),
                multimodal=bool(mode == "multi"),
                K_goal_max=int(payload["K_goal_max"]),
                min_cluster_size=int(h),
                min_samples=int(h),
            )
            log_prefix = f"ExpB h={int(h)} {mode} scenario={idx_sc}/{len(scenarios_tuples)} sid={int(sc.scenario_id)}"
            r_prey, r_opp, steps, episode_stats = run_episode(
                env=env,
                prey_policy=loaded.prey_policy,
                opp_policy=opp,
                opp_model=loaded.opp_model,
                dynamics=loaded.dynamics,
                mode=mode,
                scenario=sc,
                cfg_goal=cfg,
                device=device,
                progress_every_steps=progress_every_steps,
                log_prefix=log_prefix,
            )
            returns_h[mode].append(float(r_prey))
            row = {
                "experiment": "B",
                "h": int(h),
                "ckpt": str(loaded.ckpt_path),
                "mode": mode,
                "scenario_id": int(sc.scenario_id),
                "opponent_index": int(sc.opponent_index),
                "env_seed": int(sc.env_seed),
                "self_seed": int(sc.self_seed),
                "prey_return": _format_float(float(r_prey)),
                "opp_return": _format_float(float(r_opp)),
                "steps": int(steps),
            }
            row.update(episode_stats)
            rows.append(row)

    return {
        "h": int(h),
        "rows": rows,
        "summary": {
            "h": int(h),
            "uni": summarize_returns(returns_h["uni"]),
            "multi": summarize_returns(returns_h["multi"]),
            "ckpt_uni": str(ckpt_uni),
            "ckpt_multi": str(ckpt_multi),
        },
    }


def run_experiment_B(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    root = Path(args.main_training_root).resolve()
    uni_by_h = _discover_ckpts_by_h(root, "uni")
    multi_by_h = _discover_ckpts_by_h(root, "multi")
    hs = sorted(set(uni_by_h.keys()) & set(multi_by_h.keys()))
    if args.h_values:
        wanted = set(int(x) for x in args.h_values)
        hs = [h for h in hs if h in wanted]
    if not hs:
        raise RuntimeError(f"No matching uni/multi checkpoints found under {root}")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    summary_by_h: List[Dict[str, Any]] = []

    # scenarios shared across all (h, mode) so comparisons are aligned
    # Use opponents from test set.
    # Load opponents once from any checkpoint config if present; otherwise use args.opponent_set_dir.
    # We'll use the checkpoint's config if it contains opponent_set_dir; else fallback.
    # For now, load using args.opponent_set_dir to keep it explicit.
    # (You can pass checkpoints/pretraining/fixed_opponents.)
    # We'll load opponents after we load the first checkpoint (need dims).
    first_loaded = load_tsom_for_goal_inference(uni_by_h[hs[0]], device)
    opponents = load_fixed_opponents(
        opponent_set_dir=str(args.opponent_set_dir),
        set_type=str(args.opponent_set),
        device=device,
        state_dim=first_loaded.state_dim,
        opp_action_dim=first_loaded.opp_action_dim,
        n_predators=first_loaded.n_predators,
    )

    scenarios = make_scenarios(
        num_scenarios=int(args.num_scenarios),
        num_opponents=len(opponents),
        scenario_seed=int(args.scenario_seed),
        env_seed_base=int(args.env_seed_base),
        self_seed_base=int(args.self_seed_base),
    )

    scenarios_tuples: List[Tuple[int, int, int, int]] = [
        (int(sc.scenario_id), int(sc.opponent_index), int(sc.env_seed), int(sc.self_seed)) for sc in scenarios
    ]

    jobs = int(getattr(args, "jobs", 1) or 1)
    if jobs <= 1 or len(hs) <= 1:
        env = OpenAIMPEPredatorPreyEnv(max_steps=int(args.max_steps))
        for h in hs:
            ckpt_uni = uni_by_h[h]
            ckpt_multi = multi_by_h[h]
            loaded_uni = load_tsom_for_goal_inference(ckpt_uni, device)
            loaded_multi = load_tsom_for_goal_inference(ckpt_multi, device)

            # Sanity: dims must match
            if loaded_uni.state_dim != loaded_multi.state_dim or loaded_uni.opp_action_dim != loaded_multi.opp_action_dim:
                raise ValueError(f"Dim mismatch between uni and multi for h={h}")

            returns_h: Dict[str, List[float]] = {"uni": [], "multi": []}

            for idx_sc, sc in enumerate(scenarios, start=1):
                opp = opponents[int(sc.opponent_index)]
                for mode, loaded in (("uni", loaded_uni), ("multi", loaded_multi)):
                    cfg = GoalInferenceConfig(
                        rollout_depth=int(args.rollout_depth),
                        num_rollouts=int(args.num_rollouts),
                        n_self_actions=int(loaded.prey_action_dim),
                        n_opp_actions=int(loaded.opp_action_dim),
                        multimodal=bool(mode == "multi"),
                        K_goal_max=int(args.K_goal_max),
                        min_cluster_size=int(h),
                        min_samples=int(h),
                    )
                    log_prefix = f"ExpB h={int(h)} {mode} scenario={idx_sc}/{len(scenarios)} sid={int(sc.scenario_id)}"
                    r_prey, r_opp, steps, episode_stats = run_episode(
                        env=env,
                        prey_policy=loaded.prey_policy,
                        opp_policy=opp,
                        opp_model=loaded.opp_model,
                        dynamics=loaded.dynamics,
                        mode=mode,
                        scenario=sc,
                        cfg_goal=cfg,
                        device=device,
                        progress_every_steps=int(getattr(args, "progress_every_steps", 0) or 0),
                        log_prefix=log_prefix,
                    )
                    returns_h[mode].append(float(r_prey))
                    row = {
                        "experiment": "B",
                        "h": int(h),
                        "ckpt": str(loaded.ckpt_path),
                        "mode": mode,
                        "scenario_id": int(sc.scenario_id),
                        "opponent_index": int(sc.opponent_index),
                        "env_seed": int(sc.env_seed),
                        "self_seed": int(sc.self_seed),
                        "prey_return": _format_float(float(r_prey)),
                        "opp_return": _format_float(float(r_opp)),
                        "steps": int(steps),
                    }
                    row.update(episode_stats)
                    rows.append(row)

            summary_by_h.append(
                {
                    "h": int(h),
                    "uni": summarize_returns(returns_h["uni"]),
                    "multi": summarize_returns(returns_h["multi"]),
                    "ckpt_uni": str(ckpt_uni),
                    "ckpt_multi": str(ckpt_multi),
                }
            )
    else:
        payloads = []
        for h in hs:
            payloads.append(
                {
                    "h": int(h),
                    "device": str(args.device),
                    "max_steps": int(args.max_steps),
                    "ckpt_uni": str(uni_by_h[h]),
                    "ckpt_multi": str(multi_by_h[h]),
                    "opponent_set_dir": str(args.opponent_set_dir),
                    "opponent_set": str(args.opponent_set),
                    "scenarios": scenarios_tuples,
                    "rollout_depth": int(args.rollout_depth),
                    "num_rollouts": int(args.num_rollouts),
                    "K_goal_max": int(args.K_goal_max),
                    "progress_every_steps": int(getattr(args, "progress_every_steps", 0) or 0),
                }
            )

        results: List[Dict[str, Any]] = []
        with cf.ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(_run_experiment_B_one_h, p) for p in payloads]
            for fut in cf.as_completed(futs):
                results.append(fut.result())

        results.sort(key=lambda d: int(d["h"]))
        for r in results:
            rows.extend(list(r["rows"]))
            summary_by_h.append(dict(r["summary"]))

    _write_csv(out_dir / "episodes.csv", rows)
    _write_json(
        out_dir / "summary.json",
        {
            "experiment": "B",
            "main_training_root": str(root),
            "opponent_set_dir": str(args.opponent_set_dir),
            "opponent_set": str(args.opponent_set),
            "num_scenarios": int(args.num_scenarios),
            "goal_inference": {
                "rollout_depth": int(args.rollout_depth),
                "num_rollouts": int(args.num_rollouts),
                "K_goal_max": int(args.K_goal_max),
                "h_values": hs,
            },
            "summary_by_h": summary_by_h,
        },
    )

    # Visualization recommendations:
    # pick (h, scenario) where uni is worst, and also include multi for the same scenario.
    to_viz = []
    for h in hs:
        uni_rows = [r for r in rows if r["experiment"] == "B" and int(r["h"]) == h and r["mode"] == "uni"]
        if not uni_rows:
            continue
        uni_rows.sort(key=lambda r: float(r["prey_return"]))
        pick = uni_rows[0]
        sid = int(pick["scenario_id"])
        multi_match = None
        for r in rows:
            if r["experiment"] == "B" and int(r["h"]) == h and r["mode"] == "multi" and int(r["scenario_id"]) == sid:
                multi_match = r
                break
        to_viz.append(
            {
                "h": int(h),
                "scenario_id": sid,
                "opponent_index": int(pick["opponent_index"]),
                "env_seed": int(pick["env_seed"]),
                "self_seed": int(pick["self_seed"]),
                "uni": {"prey_return": _format_float(float(pick["prey_return"])), "ckpt": str(uni_by_h[h])},
                "multi": (
                    {"prey_return": _format_float(float(multi_match["prey_return"])), "ckpt": str(multi_by_h[h])}
                    if multi_match is not None
                    else None
                ),
                "note": "Worst-case uni scenario for this h (compare vs multi).",
            }
        )

    # Always output at least 1 recommendation.
    to_viz_out = to_viz[: max(1, int(args.num_visualize))]
    _write_json(out_dir / "to_visualize.json", {"recommendations": to_viz_out})

    # Also split outputs by h for convenient visualization (A-style layout).
    # This is additive: it keeps the aggregated files in out_dir, and writes per-h folders:
    #   <out_dir>/B_h2/{episodes.csv,summary.json,to_visualize.json}, ...
    if bool(getattr(args, "split_outputs_by_h", True)):
        summary_by_h_map: Dict[int, Dict[str, Any]] = {int(x["h"]): x for x in summary_by_h}
        for h in hs:
            h_int = int(h)
            out_h = out_dir / f"B_h{h_int}"
            out_h.mkdir(parents=True, exist_ok=True)

            # episodes for this h (both uni + multi)
            rows_h = [r for r in rows if int(r.get("h", -1)) == h_int]
            _write_csv(out_h / "episodes.csv", rows_h)

            # summary for this h (single entry)
            sum_h = summary_by_h_map.get(h_int, {})
            _write_json(
                out_h / "summary.json",
                {
                    "experiment": "B",
                    "h": h_int,
                    "main_training_root": str(root),
                    "opponent_set_dir": str(args.opponent_set_dir),
                    "opponent_set": str(args.opponent_set),
                    "num_scenarios": int(args.num_scenarios),
                    "goal_inference": {
                        "rollout_depth": int(args.rollout_depth),
                        "num_rollouts": int(args.num_rollouts),
                        "K_goal_max": int(args.K_goal_max),
                        "h_values": [h_int],
                    },
                    "summary": dict(sum_h),
                },
            )

            # visualization recommendations for this h (usually 1)
            to_viz_h = [r for r in to_viz_out if int(r.get("h", -1)) == h_int]
            _write_json(out_h / "to_visualize.json", {"recommendations": to_viz_h})

    print(f"[Experiment B] done. out_dir={out_dir}", flush=True)


# -----------------------
# Experiment C
# -----------------------


def load_policy_for_experiment_c(ckpt_path: Path, mode: str, device: torch.device):
    """Load policy for Experiment C (base/uncond/cond)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    conf = ckpt.get("config", {})
    
    env_tmp = OpenAIMPEPredatorPreyEnv(max_steps=10)
    state_dim = int(conf.get("state_dim", env_tmp.n_state))
    prey_action_dim = int(conf.get("prey_action_dim", env_tmp.n_action_prey))
    opp_action_dim = int(conf.get("opp_action_dim", env_tmp.n_action_predator))
    n_predators = int(getattr(env_tmp, "n_predators", 1))
    
    if mode == "base":
        prey_policy = PreyPolicy(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            goal_dim=int(conf.get("goal_dim", state_dim)),
        ).to(device)
        prey_policy.load_state_dict(ckpt["prey_policy"])
        prey_policy.eval()
    elif mode == "uncond":
        prey_policy = PreyPolicyUnconditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
        ).to(device)
        prey_policy.load_state_dict(ckpt["prey_policy"])
        prey_policy.eval()
    elif mode == "cond":
        prey_policy = PreyPolicyConditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
        ).to(device)
        prey_policy.load_state_dict(ckpt["prey_policy"])
        prey_policy.eval()
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    return prey_policy, state_dim, prey_action_dim, opp_action_dim, n_predators


def run_episode_c(
    *,
    env: OpenAIMPEPredatorPreyEnv,
    prey_policy: torch.nn.Module,
    opp_policy: OpponentPolicy,
    mode: str,
    scenario: Scenario,
    device: torch.device,
    progress_every_steps: int = 0,
    log_prefix: str = "",
) -> Tuple[float, float, int]:
    """
    Run episode for Experiment C (no goal inference, no rollouts).
    Returns: (prey_return, opp_return, steps)
    """
    # deterministic-ish episode init for MPE (scenario.reset_world uses numpy RNG)
    np.random.seed(int(scenario.env_seed))
    torch.manual_seed(int(scenario.self_seed))
    
    s = env.reset()
    done = False
    steps = 0
    ret_prey = 0.0
    ret_opp = 0.0
    
    if log_prefix:
        print(
            f"[{log_prefix}] start: opp_idx={scenario.opponent_index} env_seed={scenario.env_seed} self_seed={scenario.self_seed}",
            flush=True,
        )
    
    prey_policy.eval()
    opp_policy.eval()
    
    while not done and steps < int(env._max_steps):  # type: ignore[attr-defined]
        s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
        
        with torch.no_grad():
            if mode in ("base", "base_45k", "base_50k"):
                # base: use c=0 (zero goal)
                c_tensor = torch.zeros((1, prey_policy.goal_dim), dtype=torch.float32, device=device)
                dist_p = prey_policy(s_tensor, c_tensor)
            elif mode == "uncond":
                # uncond: π(a|s)
                dist_p = prey_policy(s_tensor)
            elif mode == "cond":
                # cond: π(a|s, â^opp) - need to predict opponent action first
                dist_o = opp_policy(s_tensor)
                a_opp_pred, _ = select_action_and_log_prob(dist_o)
                # PreyPolicyConditional expects [B] or [B, n_predators] tensor of int indices
                dist_p = prey_policy(s_tensor, a_opp_pred)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            a_self, _ = select_action_and_log_prob(dist_p)
        a_self_int = int(a_self.item())
        
        with torch.no_grad():
            dist_o = opp_policy(s_tensor)
            a_opp, _ = select_action_and_log_prob(dist_o)
        a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]
        
        step_out = env.step(a_self_int, a_opp_vec)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            s_next, r_self, _a_opp_taken, done, info = step_out
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            s_next, r_self, done, info = step_out
        else:
            raise ValueError(f"Unexpected env.step output length: {len(step_out)}")
        
        r_opp = float(info.get("r_opp", -float(r_self))) if isinstance(info, dict) else -float(r_self)
        ret_prey += float(r_self)
        ret_opp += float(r_opp)
        s = np.asarray(s_next, dtype=np.float32)
        steps += 1
        
        if progress_every_steps and (steps % int(progress_every_steps) == 0):
            print(
                f"[{log_prefix}] step={steps} ret_prey={ret_prey:.3f} ret_opp={ret_opp:.3f}",
                flush=True,
            )
    
    return float(ret_prey), float(ret_opp), int(steps)


def run_experiment_C(args: argparse.Namespace) -> None:
    """
    Experiment C: Compare base_shared (45k and 50k), cond_50k, uncond_50k on the same scenarios.
    No goal inference or rollouts (faster than A/B).
    """
    device = torch.device(args.device)
    
    # Load checkpoints
    ckpt_base_45k = Path(args.ckpt_base_45k).resolve()
    ckpt_base_50k = Path(args.ckpt_base_50k).resolve()
    ckpt_uncond = Path(args.ckpt_uncond).resolve()
    ckpt_cond = Path(args.ckpt_cond).resolve()
    
    for ckpt in (ckpt_base_45k, ckpt_base_50k, ckpt_uncond, ckpt_cond):
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    
    # Load policies
    prey_base_45k, state_dim, prey_action_dim, opp_action_dim, n_predators = load_policy_for_experiment_c(
        ckpt_base_45k, "base", device
    )
    prey_base_50k, _, _, _, _ = load_policy_for_experiment_c(ckpt_base_50k, "base", device)
    prey_uncond, _, _, _, _ = load_policy_for_experiment_c(ckpt_uncond, "uncond", device)
    prey_cond, _, _, _, _ = load_policy_for_experiment_c(ckpt_cond, "cond", device)
    
    # Load opponents
    opponents = load_fixed_opponents(
        opponent_set_dir=str(args.opponent_set_dir),
        set_type=str(args.opponent_set),
        device=device,
        state_dim=state_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
    )
    
    # Generate scenarios
    scenarios = make_scenarios(
        num_scenarios=int(args.num_scenarios),
        num_opponents=len(opponents),
        scenario_seed=int(args.scenario_seed),
        env_seed_base=int(args.env_seed_base),
        self_seed_base=int(args.self_seed_base),
    )
    
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    env = OpenAIMPEPredatorPreyEnv(max_steps=int(args.max_steps))
    
    rows: List[Dict[str, Any]] = []
    returns_by_mode: Dict[str, List[float]] = {"base_45k": [], "base_50k": [], "uncond": [], "cond": []}
    
    for idx_sc, sc in enumerate(scenarios, start=1):
        opp = opponents[int(sc.opponent_index)]
        for mode in ("base_45k", "base_50k", "uncond", "cond"):
            if mode == "base_45k":
                prey_policy = prey_base_45k
            elif mode == "base_50k":
                prey_policy = prey_base_50k
            elif mode == "uncond":
                prey_policy = prey_uncond
            else:  # cond
                prey_policy = prey_cond
            
            log_prefix = f"ExpC {mode} scenario={idx_sc}/{len(scenarios)} sid={int(sc.scenario_id)}"
            r_prey, r_opp, steps = run_episode_c(
                env=env,
                prey_policy=prey_policy,
                opp_policy=opp,
                mode=mode,
                scenario=sc,
                device=device,
                progress_every_steps=int(getattr(args, "progress_every_steps", 0) or 0),
                log_prefix=log_prefix,
            )
            returns_by_mode[mode].append(float(r_prey))
            row = {
                "experiment": "C",
                "mode": mode,
                "scenario_id": int(sc.scenario_id),
                "opponent_index": int(sc.opponent_index),
                "env_seed": int(sc.env_seed),
                "self_seed": int(sc.self_seed),
                "prey_return": _format_float(float(r_prey)),
                "opp_return": _format_float(float(r_opp)),
                "steps": int(steps),
            }
            rows.append(row)
    
    _write_csv(out_dir / "episodes.csv", rows)
    
    summary = {
        "experiment": "C",
        "ckpt_base_45k": str(ckpt_base_45k),
        "ckpt_base_50k": str(ckpt_base_50k),
        "ckpt_uncond": str(ckpt_uncond),
        "ckpt_cond": str(ckpt_cond),
        "opponent_set_dir": str(args.opponent_set_dir),
        "opponent_set": str(args.opponent_set),
        "num_scenarios": int(args.num_scenarios),
        "metrics": {m: summarize_returns(returns_by_mode[m]) for m in ("base_45k", "base_50k", "uncond", "cond")},
    }
    _write_json(out_dir / "summary.json", summary)
    
    print(f"[Experiment C] done. out_dir={out_dir}", flush=True)


# -----------------------
# CLI
# -----------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run experiments A/B defined in analysis.txt")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("A", help="Experiment A: assumption difference (base ckpt, no learning)")
    pa.add_argument("--ckpt_base", type=str, required=True, help="Base/shared checkpoint (models.pt).")
    pa.add_argument("--device", type=str, default="cpu")
    pa.add_argument("--max_steps", type=int, default=200)
    pa.add_argument("--opponent_set_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "checkpoints" / "pretraining" / "fixed_opponents"))
    pa.add_argument("--opponent_set", type=str, choices=["training", "test"], default="test")
    pa.add_argument("--num_scenarios", type=int, default=200)
    pa.add_argument("--scenario_seed", type=int, default=0)
    pa.add_argument("--env_seed_base", type=int, default=0)
    pa.add_argument("--self_seed_base", type=int, default=0)
    # goal inference params
    pa.add_argument("--rollout_depth", type=int, default=5)
    pa.add_argument("--num_rollouts", type=int, default=32)
    pa.add_argument("--K_goal_max", type=int, default=5)
    pa.add_argument("--hdbscan_h", type=int, default=5)
    pa.add_argument("--num_visualize", type=int, default=10)
    pa.add_argument(
        "--progress_every_steps",
        type=int,
        default=50,
        help="Print progress every N env steps (0 disables). Useful because Experiment A can be slow on CPU.",
    )
    pa.add_argument("--output_dir", type=str, default=None)

    pb = sub.add_parser("B", help="Experiment B: learned uni/multi comparison across h")
    pb.add_argument("--device", type=str, default="cpu")
    pb.add_argument("--max_steps", type=int, default=200)
    pb.add_argument("--main_training_root", type=str, default=str(Path(__file__).resolve().parents[1] / "checkpoints" / "main_training"))
    pb.add_argument("--opponent_set_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "checkpoints" / "pretraining" / "fixed_opponents"))
    pb.add_argument("--opponent_set", type=str, choices=["training", "test"], default="test")
    pb.add_argument("--num_scenarios", type=int, default=200)
    pb.add_argument("--scenario_seed", type=int, default=0)
    pb.add_argument("--env_seed_base", type=int, default=0)
    pb.add_argument("--self_seed_base", type=int, default=0)
    pb.add_argument("--rollout_depth", type=int, default=5)
    pb.add_argument("--num_rollouts", type=int, default=32)
    pb.add_argument("--K_goal_max", type=int, default=5)
    pb.add_argument("--h_values", type=int, nargs="*", default=None, help="Optional list of h values to evaluate.")
    pb.add_argument("--num_visualize", type=int, default=10)
    pb.add_argument("--jobs", type=int, default=1, help="Parallelism for Experiment B (parallelize over h).")
    pb.add_argument(
        "--progress_every_steps",
        type=int,
        default=50,
        help="Print progress every N env steps (0 disables). Useful because Experiment B can be slow on CPU.",
    )
    pb.add_argument("--output_dir", type=str, default=None)

    pc = sub.add_parser("C", help="Experiment C: base (45k/50k)/uncond/cond comparison (no goal inference)")
    pc.add_argument("--ckpt_base_45k", type=str, required=True, help="Base/shared checkpoint at 45k episodes (models.pt).")
    pc.add_argument("--ckpt_base_50k", type=str, required=True, help="Base/shared checkpoint at 50k episodes (models.pt).")
    pc.add_argument("--ckpt_uncond", type=str, required=True, help="Unconditional checkpoint (models.pt).")
    pc.add_argument("--ckpt_cond", type=str, required=True, help="Conditional checkpoint (models.pt).")
    pc.add_argument("--device", type=str, default="cpu")
    pc.add_argument("--max_steps", type=int, default=200)
    pc.add_argument("--opponent_set_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "checkpoints" / "pretraining" / "fixed_opponents"))
    pc.add_argument("--opponent_set", type=str, choices=["training", "test"], default="test")
    pc.add_argument("--num_scenarios", type=int, default=1000)
    pc.add_argument("--scenario_seed", type=int, default=0)
    pc.add_argument("--env_seed_base", type=int, default=0)
    pc.add_argument("--self_seed_base", type=int, default=0)
    pc.add_argument(
        "--progress_every_steps",
        type=int,
        default=0,
        help="Print progress every N env steps (0 disables).",
    )
    pc.add_argument("--output_dir", type=str, default=None)

    args = p.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if getattr(args, "output_dir", None) is None:
        root = Path(__file__).resolve().parents[1] / "experiments_outputs"
        if args.cmd == "A":
            args.output_dir = str(root / f"expA_{stamp}")
        elif args.cmd == "B":
            args.output_dir = str(root / f"expB_{stamp}")
        elif args.cmd == "C":
            args.output_dir = str(root / f"expC_{stamp}")
    return args


def main() -> None:
    # Set multiprocessing start method to 'spawn' for CUDA compatibility
    # This is required when using ProcessPoolExecutor with CUDA
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        # Already set, ignore
        pass
    
    args = parse_args()
    if args.cmd == "A":
        run_experiment_A(args)
    elif args.cmd == "B":
        run_experiment_B(args)
    elif args.cmd == "C":
        run_experiment_C(args)
    else:
        raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()


