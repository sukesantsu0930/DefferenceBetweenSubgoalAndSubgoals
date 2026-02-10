#!/usr/bin/env python3
"""
Visualize *real trajectories only* for:
  - Prey: simple PPO policy π(a|s) saved under checkpoints/pretraining/simple_ppo_prey
  - Predators: fixed_opponents saved under checkpoints/pretraining/fixed_opponents

This is intentionally lightweight (no TSOM rollouts / clustering).

Outputs:
  Predator_Prey/pretraining_viz_outputs/<run_name>/png/frame_XXXX.png
  Predator_Prey/pretraining_viz_outputs/<run_name>/episode_rewards.txt
  Predator_Prey/pretraining_viz_outputs/<run_name>/episode.mp4 (unless --no_video)
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

# Headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.policy import (
    OpponentPolicy,
    PreyPolicyUnconditional,
    select_action_and_log_prob,
)

# repo-local loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _format_ckpt_suggestions(
    requested: Path, search_roots: Sequence[Path], limit: int = 25
) -> str:
    """
    Build a helpful error message when a checkpoint path is missing.
    Searches for *.pt under a few common roots and prints candidate paths.
    """
    candidates: List[Path] = []
    for root in search_roots:
        try:
            if root.is_dir():
                candidates.extend(root.rglob("*.pt"))
        except Exception:
            # best-effort only
            pass

    # Prefer "models.pt" if present; then shorter paths; then lexicographic
    def _key(p: Path) -> tuple:
        name_score = 0 if p.name == "models.pt" else 1
        return (name_score, len(str(p)), str(p))

    candidates = sorted(set(candidates), key=_key)

    lines: List[str] = [f"Prey checkpoint not found: {requested}"]
    lines.append("")
    lines.append("Searched for '*.pt' under:")
    for r in search_roots:
        lines.append(f"  - {r}")

    if candidates:
        lines.append("")
        lines.append("Found candidate checkpoint files (pick one and pass it to --prey_ckpt):")
        for p in candidates[: int(limit)]:
            lines.append(f"  - {p}")
        if len(candidates) > int(limit):
            lines.append(f"  ... and {len(candidates) - int(limit)} more")
    else:
        lines.append("")
        lines.append(
            "No '*.pt' files found under the search roots. "
            "Make sure checkpoints are present/mounted, then rerun."
        )

    return "\n".join(lines)


def _make_video_ffmpeg(frames_dir: Path, out_mp4: Path, fps: int) -> None:
    _ensure_dir(out_mp4.parent)
    pattern = str(frames_dir / "frame_%04d.png")
    pad_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2"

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
        sh_path = out_mp4.with_suffix(".sh")
        with open(sh_path, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env bash\nset -euo pipefail\n")
            f.write(" ".join(cmd) + "\n")
        try:
            os.chmod(sh_path, 0o755)
        except Exception:
            pass
        print(f"[PretrainViz] WARNING: ffmpeg not found. Wrote helper script: {sh_path}", flush=True)
        return

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").strip()
        print(f"[PretrainViz] ffmpeg failed with libx264. stderr:\n{err}\n", flush=True)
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


def _positions_from_state(s: np.ndarray, n_predators: int) -> Dict[str, np.ndarray]:
    """
    Map prey observation vector s to absolute positions for prey and predators.

    Layout (simple_tag prey observation):
      vel(2), pos(2), landmark_rel(4), other_pos_rel(2*n_predators)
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
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    prey_pos = s[2:4].copy()
    landmark_rel = s[4:8].copy()  # 2 landmarks * 2 dims
    lms: List[np.ndarray] = []
    for i in range(2):
        rel = landmark_rel[2 * i : 2 * i + 2]
        lms.append(prey_pos + rel)
    return lms


def _write_episode_rewards_txt(out_path: Path, prey_rewards: Sequence[float], opp_rewards: Sequence[float]) -> None:
    cum_prey = 0.0
    cum_opp = 0.0
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# episode rewards (per step)\n")
        f.write("# columns: step, r_prey, r_opp, cum_prey, cum_opp\n")
        for t, (rp, ro) in enumerate(zip(prey_rewards, opp_rewards)):
            cum_prey += float(rp)
            cum_opp += float(ro)
            f.write(f"{t}\t{float(rp):.6f}\t{float(ro):.6f}\t{cum_prey:.6f}\t{cum_opp:.6f}\n")
        f.write("\n")
        f.write(f"# total_prey_return\t{cum_prey:.6f}\n")
        f.write(f"# total_opp_return\t{cum_opp:.6f}\n")


def _plot_frame(
    out_path: Path,
    t: int,
    states: np.ndarray,
    landmark_positions: Sequence[np.ndarray],
    n_predators: int,
    dpi: int,
    trail_length: int,
) -> None:
    prey_color = "#1f77b4"  # blue
    pred_colors = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    landmark_color = "#7f7f7f"

    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=dpi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # landmarks (static)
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

    # trajectory segment ending at step t (inclusive)
    # To reduce clutter near episode end, optionally draw only the last N steps.
    # trail_length <= 0 means "draw full history".
    if int(trail_length) <= 0:
        start = 0
    else:
        start = max(0, int(t) + 1 - int(trail_length))
    seg = states[start : t + 1]
    pos_list = [_positions_from_state(s, n_predators) for s in seg]

    prey_xy = np.stack([p["prey"] for p in pos_list], axis=0)
    ax.plot(prey_xy[:, 0], prey_xy[:, 1], color=prey_color, lw=2.0, label="prey")
    ax.scatter(prey_xy[-1, 0], prey_xy[-1, 1], color=prey_color, s=40, marker="o", zorder=4)

    for i in range(n_predators):
        key = f"pred{i}"
        pred_xy = np.stack([p[key] for p in pos_list], axis=0)
        ax.plot(
            pred_xy[:, 0],
            pred_xy[:, 1],
            color=pred_colors[i % len(pred_colors)],
            lw=2.0,
            label=f"pred{i}",
        )
        ax.scatter(
            pred_xy[-1, 0],
            pred_xy[-1, 1],
            color=pred_colors[i % len(pred_colors)],
            s=40,
            marker="x",
            zorder=4,
        )

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize real trajectories for PPO prey vs fixed opponents (no rollouts)."
    )
    p.add_argument(
        "--prey_ckpt",
        type=str,
        default="auto",
        help=(
            "Path to a PPO prey checkpoint (.pt). "
            "If 'auto', pick a candidate under checkpoints/pretraining/ automatically."
        ),
    )
    p.add_argument(
        "--opponent_set_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "checkpoints" / "pretraining" / "fixed_opponents"),
        help="Directory containing fixed opponent set (training/validation/test subdirs).",
    )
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
        help="If set, use this fixed opponent index for the episode (else random by seed).",
    )
    p.add_argument("--device", type=str, default="cuda", help="torch device (e.g., cuda or cpu)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--video_fps", type=int, default=20)
    p.add_argument("--no_video", action="store_true")
    p.add_argument(
        "--trail_length",
        type=int,
        default=50,
        help="How many last steps of the trajectory to draw in each frame (<=0 draws full history).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: Predator_Prey/pretraining_viz_outputs/<timestamp>/)",
    )
    p.add_argument("--run_name", type=str, default=None, help="Optional name for this run.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device(args.device)

    env = OpenAIMPEPredatorPreyEnv(max_steps=int(args.max_steps))
    state_dim = env.n_state
    prey_action_dim = env.n_action_prey
    opp_action_dim = env.n_action_predator
    n_predators = env.n_predators

    # --- Load prey policy (PPO π(a|s)) ---
    prey_ckpt_arg = str(args.prey_ckpt)
    if prey_ckpt_arg.lower() == "auto":
        search_roots = [
            Path.cwd() / "checkpoints" / "pretraining" / "simple_ppo_prey",
            Path.cwd() / "checkpoints" / "pretraining",
            Path(__file__).resolve().parent / "checkpoints" / "pretraining" / "simple_ppo_prey",
            Path(__file__).resolve().parent / "checkpoints" / "pretraining",
        ]
        candidates: List[Path] = []
        for r in search_roots:
            try:
                if r.is_dir():
                    candidates.extend(r.rglob("*.pt"))
            except Exception:
                pass

        def _cand_key(p: Path) -> tuple:
            # Prefer models.pt, then newest, then shorter path
            name_score = 0 if p.name == "models.pt" else 1
            try:
                mtime = -p.stat().st_mtime
            except Exception:
                mtime = 0.0
            return (name_score, mtime, len(str(p)), str(p))

        candidates = sorted(set(candidates), key=_cand_key)
        if not candidates:
            expected = Path.cwd() / "checkpoints" / "pretraining" / "simple_ppo_prey"
            raise FileNotFoundError(_format_ckpt_suggestions(expected, search_roots))
        prey_ckpt_path = candidates[0]
        print(f"[PretrainViz] auto-selected prey checkpoint: {prey_ckpt_path}", flush=True)
    else:
        prey_ckpt_path = Path(prey_ckpt_arg)
    if not prey_ckpt_path.is_file():
        search_roots = [
            Path.cwd() / "checkpoints",
            Path(__file__).resolve().parent / "checkpoints",
            prey_ckpt_path.parent if prey_ckpt_path.parent != Path("") else Path.cwd(),
        ]
        raise FileNotFoundError(_format_ckpt_suggestions(prey_ckpt_path, search_roots))
    prey_ckpt = torch.load(prey_ckpt_path, map_location="cpu")
    prey_sd = prey_ckpt["state_dict"] if isinstance(prey_ckpt, dict) and "state_dict" in prey_ckpt else prey_ckpt

    prey_policy = PreyPolicyUnconditional(state_dim=state_dim, action_dim=prey_action_dim).to(device)
    prey_policy.load_state_dict(prey_sd)
    prey_policy.eval()

    # --- Load opponents ---
    fixed_opponent_data = load_opponent_set(
        set_type=str(args.opponent_set),
        opponent_set_dir=str(args.opponent_set_dir),
        indices=None,
        device="cpu",
    )
    if not fixed_opponent_data:
        raise RuntimeError(
            f"No opponents loaded from {args.opponent_set_dir} (set_type={args.opponent_set})"
        )
    opponents: List[OpponentPolicy] = []
    for od in fixed_opponent_data:
        opp = OpponentPolicy(state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators).to(device)
        opp.load_state_dict(od["state_dict"])
        opp.eval()
        opponents.append(opp)

    rng = np.random.RandomState(int(args.seed))
    if args.opponent_index is not None:
        opp_idx = int(args.opponent_index)
        if opp_idx < 0 or opp_idx >= len(opponents):
            raise ValueError(f"--opponent_index out of range: {opp_idx} (num_opponents={len(opponents)})")
    else:
        opp_idx = int(rng.randint(0, len(opponents)))
    opp_policy = opponents[opp_idx]

    # --- Output dirs ---
    run_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"pretrain_viz_{run_stamp}"
    if args.output_dir is None:
        base_out = Path(__file__).parent / "pretraining_viz_outputs" / run_name
    else:
        base_out = Path(args.output_dir)
        if base_out.name != run_name:
            base_out = base_out / run_name
    png_dir = base_out / "png"
    _ensure_dir(png_dir)

    # --- Rollout episode (real env only) ---
    states: List[np.ndarray] = []
    prey_rewards: List[float] = []
    opp_rewards: List[float] = []

    s = env.reset()
    states.append(np.asarray(s, dtype=np.float32))
    landmark_positions = _landmarks_from_state(states[0])

    done = False
    for t in range(int(args.max_steps)):
        s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            dist_p = prey_policy(s_tensor)
            a_prey, _ = select_action_and_log_prob(dist_p)
        a_prey_int = int(a_prey.item())

        a_opp_vec: List[int]
        with torch.no_grad():
            dist_o = opp_policy(s_tensor)
            a_opp, _ = select_action_and_log_prob(dist_o)
            a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

        step_out = env.step(a_prey_int, a_opp_vec)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            s_next, r_self, _a_opp_taken, done, info = step_out
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            s_next, r_self, done, info = step_out
        else:
            raise ValueError(f"Unexpected env.step output length: {len(step_out)}")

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

    # --- Write rewards + frames ---
    _write_episode_rewards_txt(base_out / "episode_rewards.txt", prey_rewards, opp_rewards)
    for t in range(T + 1):
        out_path = png_dir / f"frame_{t:04d}.png"
        _plot_frame(
            out_path=out_path,
            t=t,
            states=states_arr,
            landmark_positions=landmark_positions,
            n_predators=n_predators,
            dpi=int(args.dpi),
            trail_length=int(args.trail_length),
        )

    if not bool(args.no_video):
        _make_video_ffmpeg(frames_dir=png_dir, out_mp4=base_out / "episode.mp4", fps=int(args.video_fps))

    print(f"[PretrainViz] done. outputs: {base_out}", flush=True)


if __name__ == "__main__":
    main()


