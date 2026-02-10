#!/usr/bin/env python3
"""
Rollout visualization (analysis phase, final).

For each policy (warmup/base, uni, multi):
  - run 1 episode (default 200 steps) in the real environment
  - at each step t, generate K rollout trajectories with depth d using:
        learned dynamics Γ_ζ and opponent model π_φ^{opp}
    and the prey rollout policy π_roll(a|s) := π_θ(a|s,c=0)
  - cluster terminal states with HDBSCAN (if available), and plot cluster means (μ) as points
  - after the episode completes, render 1 image per step t:
        - real trajectories for all agents from t..t+d
        - 8 representative rollout trajectories (all agents), overlaid with low alpha
        - cluster mean points (all agents) if clustering produced any clusters

Outputs:
  Predator_Prey/rollout_viz_outputs/<run_name>/<policy_name>/frame_XXXX.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsom.algorithms.goal_inference import GoalInferenceConfig, _cluster_terminal_states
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

# Common opponent loader (repo-local)
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set


@dataclass
class LoadedModels:
    mode: str
    state_dim: int
    prey_action_dim: int
    opp_action_dim: int
    n_predators: int
    prey_policy: torch.nn.Module
    opp_model: OpponentPolicyModel
    dynamics: Optional[DynamicsModel]
    ckpt_path: Path
    conf: Dict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rollout visualization (analysis phase, final). Writes 200 frames per policy."
    )
    p.add_argument("--ckpt_warmup", type=str, required=True, help="Warmup/base policy checkpoint (models.pt).")
    p.add_argument("--ckpt_uni", type=str, required=True, help="Unimodal policy checkpoint (models.pt).")
    p.add_argument("--ckpt_multi", type=str, required=True, help="Multimodal policy checkpoint (models.pt).")

    p.add_argument("--device", type=str, default="cuda", help="torch device (e.g., cuda or cpu)")
    p.add_argument("--seed", type=int, default=0, help="Random seed (used if scenario not specified).")

    # Action-selection mode override (useful for Experiment A where the same base checkpoint is used,
    # but the subgoal selection rule differs between "uni" and "multi").
    p.add_argument(
        "--warmup_mode",
        type=str,
        choices=["auto", "base", "uni", "multi", "reverse_uni", "reverse_multi"],
        default="auto",
        help="Override action-selection mode for warmup. auto uses checkpoint mode if available; else base.",
    )
    p.add_argument(
        "--uni_mode",
        type=str,
        choices=["auto", "base", "uni", "multi", "reverse_uni", "reverse_multi"],
        default="auto",
        help="Override action-selection mode for uni. auto uses checkpoint mode if available; else base.",
    )
    p.add_argument(
        "--multi_mode",
        type=str,
        choices=["auto", "base", "uni", "multi", "reverse_uni", "reverse_multi"],
        default="auto",
        help="Override action-selection mode for multi. auto uses checkpoint mode if available; else base.",
    )

    # Scenario specification (for Experiment visualization)
    p.add_argument(
        "--to_visualize_json",
        type=str,
        default=None,
        help="Path to to_visualize.json from Experiment A/B. If set, uses scenario_id from this file.",
    )
    p.add_argument(
        "--scenario_id",
        type=int,
        default=None,
        help="Scenario ID to visualize (from Experiment). Requires --env_seed and --self_seed.",
    )
    p.add_argument(
        "--env_seed",
        type=int,
        default=None,
        help="Environment seed for scenario (from Experiment). Used with --scenario_id.",
    )
    p.add_argument(
        "--self_seed",
        type=int,
        default=None,
        help="Self agent seed for scenario (from Experiment). Used with --scenario_id.",
    )

    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--rollout_depth", type=int, default=5)
    p.add_argument("--num_rollouts", type=int, default=32)
    p.add_argument("--representative_rollouts", type=int, default=8)
    p.add_argument("--K_goal_max", type=int, default=5)
    p.add_argument("--hdbscan_h", type=int, default=5, help="HDBSCAN parameter h (min_cluster_size=min_samples=h).")

    p.add_argument(
        "--opponent_set",
        type=str,
        choices=["training", "test"],
        default="test",
        help="Which fixed opponent set to sample from.",
    )
    p.add_argument(
        "--opponent_index",
        type=int,
        default=None,
        help="If set, use this fixed opponent index for all policies (else random by seed).",
    )

    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: Predator_Prey/rollout_viz_outputs/<timestamp>/)",
    )
    p.add_argument("--run_name", type=str, default=None, help="Optional name for this visualization run.")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--video_fps", type=int, default=20, help="FPS for the rendered video (mp4).")
    p.add_argument(
        "--no_video",
        action="store_true",
        help="If set, do not create mp4 videos (frames are still generated).",
    )
    return p.parse_args()


def _infer_mode(ckpt: dict, override: Optional[str] = None) -> str:
    if override is not None:
        return override
    m = ckpt.get("mode", None)
    if isinstance(m, str) and m in {"cond", "uni", "multi", "uncond"}:
        return m
    # train_base_model_shared.py checkpoints do not have "mode" by default.
    return "base"


def _load_models(ckpt_path: Path, device: torch.device) -> LoadedModels:
    ckpt = torch.load(ckpt_path, map_location=device)
    conf = ckpt.get("config", {})

    env_tmp = OpenAIMPEPredatorPreyEnv(max_steps=10)
    state_dim = int(conf.get("state_dim", env_tmp.n_state))
    prey_action_dim = int(conf.get("prey_action_dim", env_tmp.n_action_prey))
    opp_action_dim = int(conf.get("opp_action_dim", env_tmp.n_action_predator))
    n_predators = int(getattr(env_tmp, "n_predators", 1))

    mode = _infer_mode(ckpt, None)

    # Prey policy (mode-specific)
    if mode == "cond":
        prey_policy: torch.nn.Module = PreyPolicyConditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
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
    else:
        prey_policy = PreyPolicy(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            goal_dim=int(conf.get("goal_dim", state_dim)),
        ).to(device)
        prey_policy.load_state_dict(ckpt["prey_policy"])
        prey_policy.eval()

    opp_model = OpponentPolicyModel(
        state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
    ).to(device)
    opp_model.load_state_dict(ckpt["opp_model"])
    opp_model.eval()

    dynamics = None
    if "dynamics" in ckpt:
        dynamics = DynamicsModel(
            state_dim=state_dim,
            self_action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
        ).to(device)
        dynamics.load_state_dict(ckpt["dynamics"])
        dynamics.eval()

    return LoadedModels(
        mode=mode,
        state_dim=state_dim,
        prey_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
        prey_policy=prey_policy,
        opp_model=opp_model,
        dynamics=dynamics,
        ckpt_path=ckpt_path,
        conf=conf,
    )


def _load_fixed_opponents(
    conf: Dict, set_type: str, device: torch.device, state_dim: int, opp_action_dim: int, n_predators: int
) -> List[OpponentPolicy]:
    opponent_set_dir = conf.get("opponent_set_dir", "checkpoints/fixed_opponents")
    fixed_opponent_data = load_opponent_set(
        set_type=set_type,
        opponent_set_dir=opponent_set_dir,
        indices=None,
        device="cpu",
    )
    opponents: List[OpponentPolicy] = []
    for od in fixed_opponent_data:
        opp = OpponentPolicy(state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators).to(device)
        opp.load_state_dict(od["state_dict"])
        opp.eval()
        opponents.append(opp)
    if not opponents:
        raise RuntimeError(f"No opponents loaded from {opponent_set_dir} (set_type={set_type})")
    return opponents


def _positions_from_state(s: np.ndarray, n_predators: int) -> Dict[str, np.ndarray]:
    """
    Map the prey observation vector s to absolute positions for prey and predators.

    Layout from architecture.txt:
      vel(2), pos(2), landmark_rel(4), other_pos_rel(2*3)=6  => total 14
    """
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    prey_pos = s[2:4].copy()
    other_rel = s[8 : 8 + 2 * n_predators].copy()
    out: Dict[str, np.ndarray] = {"prey": prey_pos}
    for i in range(n_predators):
        rel = other_rel[2 * i : 2 * i + 2]
        out[f"pred{i}"] = prey_pos + rel
    return out


def _landmarks_from_state(s: np.ndarray) -> List[np.ndarray]:
    """
    Reconstruct landmark absolute positions from the prey observation vector.

    Layout from architecture.txt:
      vel(2), pos(2), landmark_rel(2*2)=4, other_pos_rel(2*3)=6

    Returns:
        [lm0_xy, lm1_xy] (each shape [2])
    """
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    prey_pos = s[2:4].copy()
    landmark_rel = s[4:8].copy()  # 2 landmarks * 2 dims
    lms: List[np.ndarray] = []
    for i in range(2):
        rel = landmark_rel[2 * i : 2 * i + 2]
        lms.append(prey_pos + rel)
    return lms


def _choose_representative_indices(K: int, n_rep: int) -> np.ndarray:
    n_rep = int(min(max(1, n_rep), K))
    if n_rep == K:
        return np.arange(K, dtype=np.int64)
    idx = np.linspace(0, K - 1, num=n_rep, dtype=np.int64)
    return np.unique(idx)


def _rollout_trajectories(
    s0: np.ndarray,
    prey_policy_rollout: PreyPolicy,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    cfg: GoalInferenceConfig,
    device: torch.device,
) -> np.ndarray:
    """
    Vectorized rollout in learned dynamics.
    Returns states [K, d+1, state_dim] including the initial state.
    """
    K = int(cfg.num_rollouts)
    d = int(cfg.rollout_depth)
    s = torch.tensor(s0, dtype=torch.float32, device=device).unsqueeze(0).repeat(K, 1)  # [K, S]
    c_zero = torch.zeros((K, prey_policy_rollout.goal_dim), dtype=torch.float32, device=device)

    traj = [s]
    for _ in range(d):
        with torch.no_grad():
            dist_self = prey_policy_rollout(s, c_zero)
            a_self_idx = dist_self.sample()  # [K]
        a_self_oh = torch.nn.functional.one_hot(a_self_idx.long(), num_classes=cfg.n_self_actions).float()

        with torch.no_grad():
            dist_opp = opp_model(s)
            if dist_opp.logits.dim() == 3:
                logits_flat = dist_opp.logits.reshape(-1, dist_opp.logits.shape[-1])
                a_opp_flat = torch.distributions.Categorical(logits=logits_flat).sample()
                a_opp_idx = a_opp_flat.reshape(dist_opp.logits.shape[0], dist_opp.logits.shape[1])  # [K,P]
            else:
                a_opp_idx = torch.distributions.Categorical(logits=dist_opp.logits).sample().unsqueeze(-1)  # [K,1]

        a_opp_oh = torch.nn.functional.one_hot(a_opp_idx.long(), num_classes=cfg.n_opp_actions).float()  # [K,P,A]
        with torch.no_grad():
            dyn_out = dynamics(s, a_self_oh, a_opp_oh)
            s = dyn_out.s_next_pred
        traj.append(s)

    traj_t = torch.stack(traj, dim=1)  # [K, d+1, S]
    return traj_t.detach().cpu().numpy()


def _cluster_from_terminal_states(
    S_T: np.ndarray, cfg: GoalInferenceConfig
) -> Tuple[List[Tuple[np.ndarray, float]], np.ndarray]:
    """
    Cluster terminal states and return:
      - goal_mixture: (mu, w) used for decision (truncation+uni/multi selection happens later)
      - cluster_mus_full: all cluster means (excluding noise), aligned to sorted-by-weight clusters
    """
    try:
        (
            goal_mixture,
            _cluster_sizes,
            _cluster_ids,
            _cluster_counts,
            _cluster_stabilities,
            _cluster_weights_raw,
            cluster_mus_full,
            _selected_mask,
            _condensed_tree,
        ) = _cluster_terminal_states(S_T, cfg)
        return goal_mixture, cluster_mus_full
    except ImportError:
        # hdbscan not installed: skip clustering
        return [], np.zeros((0, S_T.shape[1]), dtype=np.float32)


def _cluster_details_json(
    S_T: np.ndarray, cfg: GoalInferenceConfig
) -> Tuple[List[Tuple[np.ndarray, float]], np.ndarray, int, str]:
    """
    Cluster terminal states and return:
      - goal_mixture (mode-dependent selection; controlled by cfg.multimodal)
      - cluster_mus_full: all cluster means (excluding noise), shape [C, state_dim]
      - n_clusters_full: number of non-noise clusters
      - clusters_json: JSON string for all (non-noise) clusters, sorted by weight_raw desc.

    clusters_json entries include:
      {cluster_id, count, stability, weight_raw, selected}
    """
    try:
        (
            goal_mixture,
            _cluster_sizes_selected,
            full_cluster_ids,
            full_counts,
            full_stabilities,
            full_w_raw,
            cluster_mus_full,
            selected_mask,
            _condensed_tree,
        ) = _cluster_terminal_states(S_T, cfg)

        clusters_list = []
        for cid, cnt, stab, w_raw, sel in zip(
            full_cluster_ids, full_counts, full_stabilities, full_w_raw, selected_mask
        ):
            clusters_list.append(
                {
                    "cluster_id": int(cid),
                    "count": int(cnt),
                    "stability": float(stab),
                    "weight_raw": float(w_raw),
                    "selected": bool(sel),
                }
            )
        return goal_mixture, cluster_mus_full, int(len(full_cluster_ids)), json.dumps(
            clusters_list, ensure_ascii=False
        )
    except ImportError:
        return [], np.zeros((0, S_T.shape[1]), dtype=np.float32), 0, "[]"


def _select_c_for_action(mode: str, goal_mixture: List[Tuple[np.ndarray, float]], state_dim: int, rng: np.random.RandomState) -> np.ndarray:
    if mode == "base":
        return np.zeros((state_dim,), dtype=np.float32)
    if not goal_mixture:
        return np.zeros((state_dim,), dtype=np.float32)
    if mode == "uni":
        return goal_mixture[0][0].astype(np.float32)
    if mode == "reverse_uni":
        return goal_mixture[-1][0].astype(np.float32)
    if mode == "multi":
        weights = np.asarray([w for _mu, w in goal_mixture], dtype=np.float32)
        w_sum = float(weights.sum())
        if w_sum > 0:
            p = weights / w_sum
        else:
            p = np.ones_like(weights) / float(len(weights))
        j = int(rng.choice(len(goal_mixture), p=p))
        return goal_mixture[j][0].astype(np.float32)
    if mode == "reverse_multi":
        weights = np.asarray([w for _mu, w in goal_mixture], dtype=np.float32)
        w_sum = float(weights.sum())
        if w_sum > 0:
            p = weights / w_sum
        else:
            p = np.ones_like(weights) / float(len(weights))
        if len(goal_mixture) <= 1:
            return goal_mixture[0][0].astype(np.float32)
        q_raw = 1.0 - p
        q_sum = float(q_raw.sum())
        if q_sum > 0:
            q = q_raw / q_sum
        else:
            q = np.ones_like(q_raw) / float(len(q_raw))
        j = int(rng.choice(len(goal_mixture), p=q))
        return goal_mixture[j][0].astype(np.float32)
    # Fallback
    return np.zeros((state_dim,), dtype=np.float32)


def _resolve_mode_for_action(*, override: str, loaded_mode: str) -> str:
    """
    Decide which action-selection mode to use.
    - override != 'auto' => use override
    - override == 'auto' => use loaded_mode if it is a supported goal-selection mode; else 'base'
    """
    if str(override) != "auto":
        return str(override)
    return loaded_mode if loaded_mode in {"uni", "multi", "reverse_uni", "reverse_multi"} else "base"


def _act_prey(
    loaded: LoadedModels,
    s: np.ndarray,
    c: Optional[np.ndarray],
    device: torch.device,
    rng: np.random.RandomState,
) -> int:
    s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
    mode = loaded.mode
    with torch.no_grad():
        if mode == "cond":
            assert isinstance(loaded.prey_policy, PreyPolicyConditional)
            dist_hat = loaded.opp_model(s_tensor)
            a_opp_hat, _ = select_action_and_log_prob(dist_hat)
            dist = loaded.prey_policy(s_tensor, a_opp_hat)
            a_self, _ = select_action_and_log_prob(dist)
            return int(a_self.item())
        if mode == "uncond":
            assert isinstance(loaded.prey_policy, PreyPolicyUnconditional)
            dist = loaded.prey_policy(s_tensor)
            a_self, _ = select_action_and_log_prob(dist)
            return int(a_self.item())
        # base / uni / multi: PreyPolicy(s,c)
        assert isinstance(loaded.prey_policy, PreyPolicy)
        if c is None:
            c = np.zeros((loaded.state_dim,), dtype=np.float32)
        c_tensor = torch.tensor(c, dtype=torch.float32, device=device).unsqueeze(0)
        dist = loaded.prey_policy(s_tensor, c_tensor)
        a_self, _ = select_action_and_log_prob(dist)
        return int(a_self.item())


def _act_opp(opp_policy: OpponentPolicy, s: np.ndarray, device: torch.device) -> List[int]:
    s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        dist = opp_policy(s_tensor)
        a_opp, _ = select_action_and_log_prob(dist)
    return [int(x) for x in a_opp.view(-1).tolist()]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_episode_rewards_txt(
    out_path: Path,
    prey_rewards: Sequence[float],
    opp_rewards: Sequence[float],
    n_clusters_per_step: Optional[Sequence[int]] = None,
    clusters_json_per_step: Optional[Sequence[str]] = None,
) -> None:
    cum_prey = 0.0
    cum_opp = 0.0
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# episode rewards (per step)\n")
        if n_clusters_per_step is None or clusters_json_per_step is None:
            f.write("# columns: step, r_prey, r_opp, cum_prey, cum_opp\n")
        else:
            f.write(
                "# columns: step, r_prey, r_opp, cum_prey, cum_opp, n_clusters, clusters_json\n"
            )
        for t, (rp, ro) in enumerate(zip(prey_rewards, opp_rewards)):
            cum_prey += float(rp)
            cum_opp += float(ro)
            if n_clusters_per_step is None or clusters_json_per_step is None:
                f.write(
                    f"{t}\t{float(rp):.6f}\t{float(ro):.6f}\t{cum_prey:.6f}\t{cum_opp:.6f}\n"
                )
            else:
                nc = int(n_clusters_per_step[t]) if t < len(n_clusters_per_step) else 0
                cj = (
                    str(clusters_json_per_step[t])
                    if t < len(clusters_json_per_step)
                    else "[]"
                )
                f.write(
                    f"{t}\t{float(rp):.6f}\t{float(ro):.6f}\t{cum_prey:.6f}\t{cum_opp:.6f}\t{nc}\t{cj}\n"
                )
        f.write("\n")
        f.write(f"# total_prey_return\t{cum_prey:.6f}\n")
        f.write(f"# total_opp_return\t{cum_opp:.6f}\n")


def _make_video_ffmpeg(
    frames_dir: Path,
    out_mp4: Path,
    fps: int,
) -> None:
    """
    Create mp4 video from frame_0000.png ... using ffmpeg if available.
    If ffmpeg isn't found, write a helper shell script next to the target mp4.
    """
    _ensure_dir(out_mp4.parent)
    pattern = str(frames_dir / "frame_%04d.png")
    # H.264 (libx264) requires even width/height. Our matplotlib output size depends on dpi,
    # so we pad to the next even dimension to avoid failures like "width not divisible by 2".
    pad_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2"

    # Prefer system ffmpeg (apt) over conda ffmpeg, because conda builds may miss libx264.
    ffmpeg = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else shutil.which("ffmpeg")
    cmd = [
        ffmpeg or "ffmpeg",
        "-y",
        "-framerate",
        str(int(fps)),
        "-start_number",
        "0",
        "-i",
        pattern,
        "-vf",
        pad_filter,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]

    if ffmpeg is None:
        # Leave a reproducible command for the user/docker environment.
        sh_path = out_mp4.with_suffix(".sh")
        with open(sh_path, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env bash\nset -euo pipefail\n")
            f.write(" ".join(cmd) + "\n")
        try:
            os.chmod(sh_path, 0o755)
        except Exception:
            pass
        print(
            f"[RolloutViz] WARNING: ffmpeg not found. Wrote helper script: {sh_path}",
            flush=True,
        )
        return

    # Run ffmpeg. If it fails (often due to missing libx264), print stderr and retry with mpeg4.
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").strip()
        print(f"[RolloutViz] ffmpeg failed with libx264. stderr:\n{err}\n", flush=True)

        fallback = [
            ffmpeg or "ffmpeg",
            "-y",
            "-framerate",
            str(int(fps)),
            "-start_number",
            "0",
            "-i",
            pattern,
            "-vf",
            pad_filter,
            "-c:v",
            "mpeg4",
            "-q:v",
            "5",
            str(out_mp4),
        ]
        subprocess.run(fallback, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def _plot_frame(
    out_path: Path,
    policy_label: str,
    t: int,
    d: int,
    real_states: np.ndarray,
    rollout_pos_trajs: Sequence[Dict[str, np.ndarray]],
    cluster_pos_points: Sequence[Dict[str, np.ndarray]],
    landmark_positions: Sequence[np.ndarray],
    n_predators: int,
    dpi: int,
) -> None:
    # Colors
    prey_color = "#1f77b4"  # blue
    pred_colors = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    start_color = "#111111"  # common color for rollout start points (all agents)
    landmark_color = "#7f7f7f"

    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=dpi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_title(f"{policy_label} | t={t}..{t+d} | rollouts(rep)={len(rollout_pos_trajs)}")

    # --- static objects (landmarks) from episode start ---
    # MPE "simple_tag" has 2 landmarks; their positions are fixed within an episode.
    for i, lm in enumerate(landmark_positions):
        ax.scatter(
            float(lm[0]),
            float(lm[1]),
            s=60,
            marker="^",
            color=landmark_color,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
            label="landmark" if i == 0 else None,
        )

    # --- real trajectory segment (t..t+d) ---
    seg = real_states[t : t + d + 1]
    real_pos = [_positions_from_state(s, n_predators) for s in seg]

    # --- rollout start points (current state at step t), common color for all agents ---
    start_pos = real_pos[0]
    ax.scatter(
        float(start_pos["prey"][0]),
        float(start_pos["prey"][1]),
        s=55,
        marker="o",
        color=start_color,
        edgecolors="white",
        linewidths=0.8,
        zorder=4,
        label="rollout_start(t)",
    )
    for i in range(n_predators):
        key = f"pred{i}"
        ax.scatter(
            float(start_pos[key][0]),
            float(start_pos[key][1]),
            s=55,
            marker="o",
            color=start_color,
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
        )

    # Prey
    prey_xy = np.stack([p["prey"] for p in real_pos], axis=0)
    ax.plot(prey_xy[:, 0], prey_xy[:, 1], color=prey_color, lw=2.0, label="prey(real)")

    # Predators
    for i in range(n_predators):
        key = f"pred{i}"
        pred_xy = np.stack([p[key] for p in real_pos], axis=0)
        ax.plot(pred_xy[:, 0], pred_xy[:, 1], color=pred_colors[i % len(pred_colors)], lw=2.0, label=f"pred{i}(real)")

    # --- rollout trajectories (representative 8), low alpha ---
    for traj in rollout_pos_trajs:
        prey_xy_r = traj["prey"]
        ax.plot(prey_xy_r[:, 0], prey_xy_r[:, 1], color=prey_color, lw=1.0, alpha=0.20)
        for i in range(n_predators):
            key = f"pred{i}"
            xy = traj[key]
            ax.plot(
                xy[:, 0],
                xy[:, 1],
                color=pred_colors[i % len(pred_colors)],
                lw=1.0,
                alpha=0.20,
            )

    # --- cluster mean points (μ) ---
    # Plot per-cluster as points for each agent (small markers)
    for mu_pos in cluster_pos_points:
        ax.scatter(mu_pos["prey"][0], mu_pos["prey"][1], s=18, color=prey_color, alpha=0.9, marker="o")
        for i in range(n_predators):
            key = f"pred{i}"
            ax.scatter(
                mu_pos[key][0],
                mu_pos[key][1],
                s=18,
                color=pred_colors[i % len(pred_colors)],
                alpha=0.9,
                marker="x",
            )

    # Legend (avoid duplicates by using handles from real lines only)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        # Keep the legend short & stable:
        # - real trajectories (prey + predators)
        # - rollout start marker
        # - landmark marker
        keep = []
        keep_labels = []
        for h, lab in zip(handles, labels):
            if lab in {"prey(real)"} or lab.startswith("pred") or lab in {"rollout_start(t)", "landmark"}:
                if lab not in keep_labels:
                    keep.append(h)
                    keep_labels.append(lab)
        # Place legend outside the plot area (right side) to avoid covering trajectories.
        ax.legend(
            keep,
            keep_labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            fontsize=8,
        )

    # Make room on the right for the outside legend.
    fig.subplots_adjust(right=0.72)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _build_rollout_pos_trajs(rollout_states_selected: np.ndarray, n_predators: int) -> List[Dict[str, np.ndarray]]:
    """
    Convert selected rollout states [R, d+1, state_dim] into per-agent XY arrays.
    """
    out: List[Dict[str, np.ndarray]] = []
    for r in range(rollout_states_selected.shape[0]):
        seq = rollout_states_selected[r]
        pos_list = [_positions_from_state(s, n_predators) for s in seq]
        traj: Dict[str, np.ndarray] = {"prey": np.stack([p["prey"] for p in pos_list], axis=0)}
        for i in range(n_predators):
            key = f"pred{i}"
            traj[key] = np.stack([p[key] for p in pos_list], axis=0)
        out.append(traj)
    return out


def run_one_policy(
    label: str,
    loaded: LoadedModels,
    opponents: List[OpponentPolicy],
    args: argparse.Namespace,
    device: torch.device,
    out_dir_policy: Path,
    fixed_opp_index: Optional[int],
    scenario_info: Optional[Dict[str, int]] = None,
) -> None:
    # Use scenario seeds if provided, otherwise use random seed
    if scenario_info is not None:
        env_seed = int(scenario_info.get("env_seed", args.seed))
        self_seed = int(scenario_info.get("self_seed", args.seed))
        scenario_id = scenario_info.get("scenario_id", None)
        print(f"[{label}] Using scenario_id={scenario_id} env_seed={env_seed} self_seed={self_seed}", flush=True)
    else:
        env_seed = int(args.seed)
        self_seed = int(args.seed)
        scenario_id = None
    
    rng = np.random.RandomState(seed=self_seed)
    env = OpenAIMPEPredatorPreyEnv(max_steps=int(args.max_steps))

    if loaded.state_dim != env.n_state:
        raise ValueError(f"[{label}] State dim mismatch: env={env.n_state} vs ckpt={loaded.state_dim}")

    if loaded.dynamics is None:
        raise ValueError(
            f"[{label}] checkpoint does not include dynamics; cannot generate rollout trajectories for visualization."
        )

    if not isinstance(loaded.prey_policy, PreyPolicy):
        raise ValueError(
            f"[{label}] expected PreyPolicy (s,c). Got mode={loaded.mode!r} which uses {type(loaded.prey_policy)}."
        )

    # Decide opponent for the episode
    if fixed_opp_index is not None:
        opp_idx = int(fixed_opp_index)
    elif scenario_info is not None and "opponent_index" in scenario_info:
        opp_idx = int(scenario_info["opponent_index"])
    else:
        opp_idx = int(rng.randint(0, len(opponents)))
    opp_policy = opponents[opp_idx]

    # Goal inference config (for clustering + c selection in uni/multi)
    gi_cfg = GoalInferenceConfig(
        rollout_depth=int(args.rollout_depth),
        num_rollouts=int(args.num_rollouts),
        n_self_actions=int(loaded.prey_action_dim),
        n_opp_actions=int(loaded.opp_action_dim),
        # NOTE: This affects the returned goal_mixture:
        # - multimodal=False -> mixture may be truncated to 1 cluster (unimodal selection)
        # - multimodal=True  -> mixture keeps up to K_goal_max clusters
        # We set this per-policy inside the loop before clustering/selection.
        multimodal=False,
        K_goal_max=int(args.K_goal_max),
        min_cluster_size=int(args.hdbscan_h),
        min_samples=int(args.hdbscan_h),
    )

    # Set seeds for deterministic episode initialization
    np.random.seed(env_seed)
    torch.manual_seed(self_seed)
    
    # Episode collection
    states: List[np.ndarray] = []
    rollout_cache: List[List[Dict[str, np.ndarray]]] = []  # per t: list of rep rollout trajs (pos)
    cluster_cache: List[List[Dict[str, np.ndarray]]] = []  # per t: list of cluster mu points (pos)
    prey_rewards: List[float] = []
    opp_rewards: List[float] = []
    n_clusters_per_step: List[int] = []
    clusters_json_per_step: List[str] = []

    s = env.reset()
    states.append(np.asarray(s, dtype=np.float32))
    # Landmarks are randomized at episode start; reconstruct and keep fixed for all frames.
    landmark_positions = _landmarks_from_state(states[0])

    # Run episode (collect rollouts/clusters per t)
    for t in range(int(args.max_steps)):
        # Decide which c-selection policy is active for this checkpoint.
        # warmup/base: always use c=0, uni: use top cluster, multi: sample from cluster mixture.
        if label == "warmup":
            mode_for_action = _resolve_mode_for_action(
                override=str(getattr(args, "warmup_mode", "auto")),
                loaded_mode=str(loaded.mode),
            )
        elif label == "uni":
            mode_for_action = _resolve_mode_for_action(
                override=str(getattr(args, "uni_mode", "auto")),
                loaded_mode=str(loaded.mode),
            )
        elif label == "multi":
            mode_for_action = _resolve_mode_for_action(
                override=str(getattr(args, "multi_mode", "auto")),
                loaded_mode=str(loaded.mode),
            )
        else:
            mode_for_action = _resolve_mode_for_action(override="auto", loaded_mode=str(loaded.mode))
        gi_cfg.multimodal = bool(mode_for_action in {"multi", "reverse_uni", "reverse_multi"})

        # Rollouts for goal inference visualization (always use c=0 rollout policy)
        K = int(args.num_rollouts)
        rep_idx = _choose_representative_indices(K, int(args.representative_rollouts))

        rollout_states = _rollout_trajectories(
            s0=s,
            prey_policy_rollout=loaded.prey_policy,
            opp_model=loaded.opp_model,
            dynamics=loaded.dynamics,
            cfg=gi_cfg,
            device=device,
        )
        rollout_states_selected = rollout_states[rep_idx]  # [R, d+1, S]
        rollout_cache.append(_build_rollout_pos_trajs(rollout_states_selected, loaded.n_predators))

        # Cluster means from terminal states
        S_T = rollout_states[:, -1, :]  # [K, S]
        goal_mixture, cluster_mus, n_clusters, clusters_json = _cluster_details_json(
            S_T, gi_cfg
        )
        n_clusters_per_step.append(int(n_clusters))
        clusters_json_per_step.append(str(clusters_json))
        # Convert cluster mu to per-agent positions (one dict per cluster)
        cluster_pos_list: List[Dict[str, np.ndarray]] = []
        for mu in cluster_mus:
            cluster_pos_list.append(_positions_from_state(mu, loaded.n_predators))
        cluster_cache.append(cluster_pos_list)

        c = _select_c_for_action(mode_for_action, goal_mixture, loaded.state_dim, rng)
        a_self = _act_prey(loaded, s, c, device, rng)
        a_opp_vec = _act_opp(opp_policy, s, device)

        step_out = env.step(a_self, a_opp_vec)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            s_next, r_self, _a_opp_taken, done, info = step_out
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            s_next, r_self, done, info = step_out
        else:
            raise ValueError(f"Unexpected env.step output length: {len(step_out)}")

        # Reward logs (episode-level)
        prey_rewards.append(float(r_self))
        if isinstance(info, dict) and "r_opp" in info:
            opp_rewards.append(float(info["r_opp"]))
        else:
            opp_rewards.append(-float(r_self))

        s = np.asarray(s_next, dtype=np.float32)
        states.append(s)
        if bool(done):
            break

    states_arr = np.asarray(states, dtype=np.float32)  # [T+1, S]
    T = states_arr.shape[0] - 1
    print(f"[RolloutViz] {label}: episode_len={T} | opp_index={opp_idx} | ckpt={loaded.ckpt_path}", flush=True)

    # Render per-step frames using true future segment (needs whole trajectory)
    _ensure_dir(out_dir_policy)
    png_dir = out_dir_policy / "png"
    _ensure_dir(png_dir)

    # Save reward log for this episode
    _write_episode_rewards_txt(
        out_path=out_dir_policy / "episode_rewards.txt",
        prey_rewards=prey_rewards,
        opp_rewards=opp_rewards,
        n_clusters_per_step=n_clusters_per_step,
        clusters_json_per_step=clusters_json_per_step,
    )

    for t in range(T):
        out_path = png_dir / f"frame_{t:04d}.png"
        # Real segment length: min(d, remaining)
        d_eff = int(min(int(args.rollout_depth), T - t))
        _plot_frame(
            out_path=out_path,
            policy_label=f"{label} (opp={opp_idx})",
            t=t,
            d=d_eff,
            real_states=states_arr,
            rollout_pos_trajs=rollout_cache[t],
            cluster_pos_points=cluster_cache[t],
            landmark_positions=landmark_positions,
            n_predators=loaded.n_predators,
            dpi=int(args.dpi),
        )

    # Create mp4 video from frames
    if not bool(args.no_video):
        out_mp4 = out_dir_policy / "episode.mp4"
        _make_video_ffmpeg(frames_dir=png_dir, out_mp4=out_mp4, fps=int(args.video_fps))


def main() -> None:
    args = parse_args()

    # Load scenario information from to_visualize.json or individual arguments
    scenarios_to_viz: List[Dict[str, int]] = []
    if args.to_visualize_json is not None:
        to_viz_path = Path(args.to_visualize_json)
        if not to_viz_path.is_file():
            raise FileNotFoundError(f"to_visualize.json not found: {to_viz_path}")
        with open(to_viz_path, "r", encoding="utf-8") as f:
            to_viz_data = json.load(f)
        recommendations = to_viz_data.get("recommendations", [])
        if not recommendations:
            raise ValueError(f"No recommendations found in {to_viz_path}")
        # Load all recommendations (each scenario will be saved separately)
        for rec in recommendations:
            scenarios_to_viz.append({
                "scenario_id": int(rec.get("scenario_id", -1)),
                "opponent_index": int(rec.get("opponent_index", -1)),
                "env_seed": int(rec.get("env_seed", args.seed)),
                "self_seed": int(rec.get("self_seed", args.seed)),
            })
        print(f"[RolloutViz] Loaded {len(scenarios_to_viz)} scenarios from {to_viz_path}", flush=True)
    elif args.scenario_id is not None:
        if args.env_seed is None or args.self_seed is None:
            raise ValueError("--env_seed and --self_seed are required when --scenario_id is specified")
        scenarios_to_viz.append({
            "scenario_id": int(args.scenario_id),
            "env_seed": int(args.env_seed),
            "self_seed": int(args.self_seed),
            "opponent_index": int(args.opponent_index) if args.opponent_index is not None else None,
        })
        print(f"[RolloutViz] Using scenario_id={scenarios_to_viz[0]['scenario_id']} env_seed={scenarios_to_viz[0]['env_seed']} self_seed={scenarios_to_viz[0]['self_seed']}", flush=True)
    else:
        # Use random seed as before (single scenario)
        if args.seed is not None and args.seed >= 0:
            np.random.seed(int(args.seed))
            torch.manual_seed(int(args.seed))
        scenarios_to_viz.append(None)  # None means use random seed

    device = torch.device(args.device)

    ckpt_warmup = Path(args.ckpt_warmup)
    ckpt_uni = Path(args.ckpt_uni)
    ckpt_multi = Path(args.ckpt_multi)
    for p in (ckpt_warmup, ckpt_uni, ckpt_multi):
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    run_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    hdbscan_h = int(args.hdbscan_h)
    run_name = args.run_name or f"rollout_viz_h{hdbscan_h}_{run_stamp}"
    if args.output_dir is None:
        base_out = Path(__file__).parent / "rollout_viz_outputs" / run_name
    else:
        base_out = Path(args.output_dir)
        if base_out.name != run_name:
            base_out = base_out / run_name

    _ensure_dir(base_out)
    
    # Save metadata including hdbscan_h
    metadata = {
        "hdbscan_h": hdbscan_h,
        "rollout_depth": int(args.rollout_depth),
        "num_rollouts": int(args.num_rollouts),
        "K_goal_max": int(args.K_goal_max),
        "ckpt_warmup": str(ckpt_warmup),
        "ckpt_uni": str(ckpt_uni),
        "ckpt_multi": str(ckpt_multi),
        "opponent_set": str(args.opponent_set),
        "device": str(args.device),
        "max_steps": int(args.max_steps),
    }
    if args.to_visualize_json is not None:
        metadata["to_visualize_json"] = str(args.to_visualize_json)
    if args.scenario_id is not None:
        metadata["scenario_id"] = int(args.scenario_id)
        metadata["env_seed"] = int(args.env_seed)
        metadata["self_seed"] = int(args.self_seed)
    
    metadata_path = base_out / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"[RolloutViz] Saved metadata to {metadata_path}", flush=True)

    # Load models (same for all scenarios)
    warmup = _load_models(ckpt_warmup, device)
    uni = _load_models(ckpt_uni, device)
    multi = _load_models(ckpt_multi, device)

    # Load opponents (use warmup conf as canonical)
    opponents = _load_fixed_opponents(
        conf=warmup.conf,
        set_type=str(args.opponent_set),
        device=device,
        state_dim=warmup.state_dim,
        opp_action_dim=warmup.opp_action_dim,
        n_predators=warmup.n_predators,
    )

    fixed_opp_index = args.opponent_index

    # Visualize each scenario separately
    for idx_scenario, scenario_info in enumerate(scenarios_to_viz):
        if scenario_info is None:
            # Random seed case: use single output directory
            scenario_out = base_out
            scenario_label = ""
        else:
            # Named scenario: create subdirectory per scenario
            scenario_id = scenario_info["scenario_id"]
            scenario_out = base_out / f"scenario_{scenario_id}"
            scenario_label = f" scenario_id={scenario_id}"
            print(f"[RolloutViz] Visualizing scenario {idx_scenario + 1}/{len(scenarios_to_viz)}: scenario_id={scenario_id}", flush=True)
        
        _ensure_dir(scenario_out)

        run_one_policy(
            label="warmup",
            loaded=warmup,
            opponents=opponents,
            args=args,
            device=device,
            out_dir_policy=scenario_out / "warmup",
            fixed_opp_index=fixed_opp_index,
            scenario_info=scenario_info,
        )
        run_one_policy(
            label="uni",
            loaded=uni,
            opponents=opponents,
            args=args,
            device=device,
            out_dir_policy=scenario_out / "uni",
            fixed_opp_index=fixed_opp_index,
            scenario_info=scenario_info,
        )
        run_one_policy(
            label="multi",
            loaded=multi,
            opponents=opponents,
            args=args,
            device=device,
            out_dir_policy=scenario_out / "multi",
            fixed_opp_index=fixed_opp_index,
            scenario_info=scenario_info,
        )

    print(f"[RolloutViz] done. outputs: {base_out}{scenario_label}", flush=True)


if __name__ == "__main__":
    main()


