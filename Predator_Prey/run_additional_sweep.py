#!/usr/bin/env python3
"""
Launcher: run the HDBSCAN sweep for additional training (5k episodes).

This script runs Predator_Prey/train_phase1_mp.py multiple times with:
  - --base_model_ckpt <fixed base checkpoint>
  - --warmup_episodes 0  (use GoalInference from the beginning of the 5k run)
  - --opponent_set_dir <fixed opponents dir>
  - HDBSCAN params:
      h (=min_cluster_size=min_samples) ∈ {2,3,4,5,6,7,8,9,10}

Logs:
  - Each run writes its own stdout/stderr to base_dir/run.log
  - train_phase1_mp.py will also write hparams.txt, learning_curve.csv/png, cluster_stats.csv, checkpoints.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run HDBSCAN sweep for additional training."
    )
    p.add_argument(
        "--mode",
        required=True,
        choices=["uni", "multi", "reverse_uni", "reverse_multi"],
        help="Training mode for additional runs.",
    )
    p.add_argument(
        "--base_model_ckpt",
        required=True,
        help=(
            "Path to fixed base checkpoint. Can be either:\n"
            "  - a file: .../ep45000/models.pt\n"
            "  - a directory containing ep*/models.pt (we auto-pick the latest)\n"
        ),
    )
    p.add_argument(
        "--base_episode",
        type=int,
        default=None,
        help=(
            "Optional: select a specific base checkpoint episode when --base_model_ckpt is a directory. "
            "Example: --base_episode 45000 (for 45k warmup), 40000, 35000."
        ),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--opponent_set_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent
            / "checkpoints"
            / "pretraining"
            / "fixed_opponents"
        ),
        help="Directory containing fixed opponent set (training/validation/test subdirs).",
    )
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--episodes_per_worker", type=int, default=4)
    p.add_argument("--max_steps_per_episode", type=int, default=200)
    p.add_argument("--buffer_capacity", type=int, default=5000)
    p.add_argument("--env_model_batch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rollout_depth", type=int, default=5)
    p.add_argument("--num_rollouts", type=int, default=32)
    p.add_argument("--K_goal_max", type=int, default=5)
    p.add_argument(
        "--total_episodes",
        type=int,
        default=5000,
        help="Target episodes per run (default 5000).",
    )
    p.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root directory for sweep outputs. Default: Predator_Prey/checkpoints/main_training/<mode>_sweep18",
    )
    p.add_argument(
        "--python",
        type=str,
        default="python3",
        help="Python executable to use.",
    )
    p.add_argument(
        "--save_goal_clusters",
        action="store_true",
        help=(
            "If set, pass --save_goal_clusters to train_phase1_mp.py so uni/multi runs "
            "save per-step cluster summaries (size/stability/mean and condensed tree if available)."
        ),
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing.",
    )
    return p.parse_args()


def sweep_grid() -> List[Tuple[int, int]]:
    # Policy: min_samples = min_cluster_size = h
    hs = list(range(2, 11))  # 2..10
    return [(h, h) for h in hs]


def _resolve_base_ckpt(p: Path) -> Path:
    """
    Accept either:
      - models.pt file
      - directory containing ep*/models.pt
    Return resolved models.pt path (latest ep).
    """
    p = p.expanduser().resolve()
    if p.is_file():
        return p
    if not p.exists():
        raise FileNotFoundError(f"base_model_ckpt not found: {p}")
    if not p.is_dir():
        raise FileNotFoundError(f"base_model_ckpt is not a file/dir: {p}")

    # If directory directly contains models.pt, prefer it.
    direct = p / "models.pt"
    if direct.is_file():
        return direct

    candidates = list(p.glob("ep*/models.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"base_model_ckpt dir does not contain ep*/models.pt: {p}"
        )

    def _ep_num(path: Path) -> int:
        # path .../epNNNN/models.pt
        try:
            return int(path.parent.name.replace("ep", ""))
        except Exception:
            return -1

    candidates.sort(key=_ep_num)
    return candidates[-1]


def _resolve_base_ckpt_with_episode(p: Path, episode: int) -> Path:
    """
    If p is a directory, try p/ep{episode}/models.pt first; otherwise fall back to _resolve_base_ckpt.
    If p is a file, just return it.
    """
    p = p.expanduser().resolve()
    if p.is_file():
        return p
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"base_model_ckpt not found: {p}")
    cand = p / f"ep{int(episode)}" / "models.pt"
    if cand.is_file():
        return cand
    # fallback: nearest/available via default resolver
    return _resolve_base_ckpt(p)


def main() -> None:
    args = parse_args()
    here = Path(__file__).resolve().parent
    train_py = here / "train_phase1_mp.py"
    if args.base_episode is not None:
        base_ckpt = _resolve_base_ckpt_with_episode(
            Path(args.base_model_ckpt), int(args.base_episode)
        )
        base_tag = f"from_ep{int(args.base_episode)}"
    else:
        base_ckpt = _resolve_base_ckpt(Path(args.base_model_ckpt))
        base_tag = "from_latest"

    denom = int(args.num_workers) * int(args.episodes_per_worker)
    if denom <= 0:
        raise ValueError("num_workers * episodes_per_worker must be > 0")
    # Ensure we meet/exceed target episodes.
    num_iterations = (int(args.total_episodes) + denom - 1) // denom

    if args.output_root is None:
        output_root = (
            here
            / "checkpoints"
            / "main_training"
            / f"{args.mode}_sweep_h2_10_{base_tag}"
        )
    else:
        output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    grid = sweep_grid()
    print(
        f"[launcher] mode={args.mode} | runs={len(grid)} | iterations={num_iterations} | denom={denom}"
    )
    print(f"[launcher] base_ckpt={base_ckpt}")
    print(f"[launcher] output_root={output_root}")

    for run_idx, (mpts, mcs) in enumerate(grid, start=1):
        tag = f"h{mpts}"
        run_dir = output_root / tag
        ckpt_dir = run_dir / "latest"
        run_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            args.python,
            str(train_py),
            "--mode",
            args.mode,
            "--device",
            args.device,
            "--opponent_set_dir",
            str(args.opponent_set_dir),
            "--num_workers",
            str(args.num_workers),
            "--episodes_per_worker",
            str(args.episodes_per_worker),
            "--num_iterations",
            str(num_iterations),
            "--max_steps_per_episode",
            str(args.max_steps_per_episode),
            "--buffer_capacity",
            str(args.buffer_capacity),
            "--env_model_batch_size",
            str(args.env_model_batch_size),
            "--batch_size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--base_model_ckpt",
            str(base_ckpt),
            "--warmup_episodes",
            "0",
            "--hdbscan_h",
            str(mpts),
            "--ckpt_dir",
            str(ckpt_dir),
            "--log_every_episodes",
            str(denom),
        ]
        if args.save_goal_clusters:
            cmd.append("--save_goal_clusters")

        # Note: train_phase1_mp.py currently uses fixed rollout_depth/num_rollouts unless edited.
        # We still pass these via args only if train_phase1_mp.py supports them in the future.
        # (Keeping the launcher stable.)

        log_path = run_dir / "run.log"
        print(f"\n[launcher] ({run_idx}/{len(grid)}) {tag}")
        print("[launcher] cmd:", " ".join(cmd))
        print(f"[launcher] log: {log_path}")

        if args.dry_run:
            continue

        # Stream logs to BOTH console and run.log (so the user doesn't feel "stuck").
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("[launcher] " + " ".join(cmd) + "\n\n")
            f.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                # Write to log file
                f.write(line)
                f.flush()
                # Also show in console
                print(line, end="", flush=True)

            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)

    print("\n[launcher] sweep completed.")


if __name__ == "__main__":
    main()
