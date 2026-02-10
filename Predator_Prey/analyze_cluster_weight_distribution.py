#!/usr/bin/env python3
"""
Cluster weight distribution validation (IMPORTANT).

Goal:
  Using the 45,000-episode warmup agent (trained with c=0),
  run environment rollouts and, at each step, run HDBSCAN on terminal states S_T.

Final adopted cluster weight definition:
  w_n = stability(c_n)

We compute normalized distributions:
  p(n) = w_n / sum_k w_k
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import hdbscan
except ImportError:  # pragma: no cover
    hdbscan = None

from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import OpponentPolicy, OpponentPolicyModel, PreyPolicy, select_action_and_log_prob

# Common opponent loader (same as training scripts)
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate cluster weight distributions p(n) for A/B.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to warmup checkpoint (models.pt).")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to write CSV summaries.")
    p.add_argument("--num_episodes", type=int, default=50)
    p.add_argument("--max_steps_per_episode", type=int, default=200)
    p.add_argument("--rollout_depth", type=int, default=5)
    p.add_argument("--num_rollouts", type=int, default=32)
    p.add_argument("--K_goal_max", type=int, default=5)
    p.add_argument(
        "--hdbscan_h",
        type=int,
        default=5,
        help="HDBSCAN policy parameter h. Enforce min_cluster_size=min_samples=h.",
    )
    p.add_argument(
        "--step_stride",
        type=int,
        default=1,
        help="Analyze every N-th environment step to reduce cost (default 1 = every step).",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _rollout_terminal_states(
    s_t: np.ndarray,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    prey_policy: PreyPolicy,
    rollout_depth: int,
    num_rollouts: int,
    n_self_actions: int,
    n_opp_actions: int,
    device: torch.device,
) -> np.ndarray:
    """
    Vectorized rollouts for TSOM: produce terminal states S_T for clustering.
    Uses prey policy with c=0 during rollouts (consistent with warmup agent).
    """
    K = int(num_rollouts)
    s = torch.tensor(s_t, dtype=torch.float32, device=device).unsqueeze(0).repeat(K, 1)  # [K,D]
    c_zero = torch.zeros((K, prey_policy.goal_dim), dtype=torch.float32, device=device)

    for _ in range(int(rollout_depth)):
        with torch.no_grad():
            dist_self = prey_policy(s, c_zero)
            a_self_idx = dist_self.sample()  # [K]
        a_self_oh = torch.nn.functional.one_hot(a_self_idx.long(), num_classes=int(n_self_actions)).float()

        with torch.no_grad():
            dist_opp = opp_model(s)
            if dist_opp.logits.dim() == 3:
                logits_flat = dist_opp.logits.reshape(-1, dist_opp.logits.shape[-1])  # [K*P,A]
                a_opp_flat = torch.distributions.Categorical(logits=logits_flat).sample()
                a_opp_idx = a_opp_flat.reshape(dist_opp.logits.shape[0], dist_opp.logits.shape[1])  # [K,P]
            else:
                a_opp_idx = torch.distributions.Categorical(logits=dist_opp.logits).sample().unsqueeze(-1)  # [K,1]
        a_opp_oh = torch.nn.functional.one_hot(a_opp_idx.long(), num_classes=int(n_opp_actions)).float()

        with torch.no_grad():
            dyn_out = dynamics(s, a_self_oh, a_opp_oh)
            s = dyn_out.s_next_pred

    return s.detach().cpu().numpy()


def _cluster_step(
    S_T: np.ndarray,
    h: int,
    K_goal_max: int,
) -> List[Tuple[int, int, float]]:
    """
    Returns selected clusters sorted by raw weight ranking key (we'll compute A/B later):
      [(size, stability, cluster_id)] but encoded as (cluster_id, size, stability).
    Note: This returns ALL clusters (no truncation). Truncation is applied after weights.
    """
    if hdbscan is None:
        raise ImportError("hdbscan is required for this analysis script.")
    if S_T.shape[0] < h:
        return []

    clusterer = hdbscan.HDBSCAN(min_cluster_size=int(h), min_samples=int(h))
    labels = clusterer.fit_predict(S_T)
    valid = labels >= 0
    if not np.any(valid):
        return []

    unique, counts = np.unique(labels[valid], return_counts=True)
    persistence_arr = getattr(clusterer, "cluster_persistence_", None)
    if persistence_arr is not None and len(persistence_arr) > 0:
        persistence_by_id = {int(i): float(persistence_arr[i]) for i in range(len(persistence_arr))}
    else:
        persistence_by_id = {}

    out: List[Tuple[int, int, float]] = []
    for cid, cnt in zip(unique, counts):
        cid_int = int(cid)
        stability = float(persistence_by_id.get(cid_int, 1.0))
        out.append((cid_int, int(cnt), stability))

    return out


def _normalize(ws: List[float]) -> List[float]:
    s = float(sum(ws))
    if s <= 0:
        return [1.0 / len(ws)] * len(ws) if ws else []
    return [float(w) / s for w in ws]


def _spearman(xs: np.ndarray, ys: np.ndarray) -> float:
    # Simple spearman via rank transform (ties handled by average rank).
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        # tie correction
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        for v in np.where(counts > 1)[0]:
            idxs = np.where(inv == v)[0]
            ranks[idxs] = float(ranks[idxs].mean())
        return ranks

    if xs.size < 2:
        return float("nan")
    rx = _rank(xs)
    ry = _rank(ys)
    rxm = rx - rx.mean()
    rym = ry - ry.mean()
    denom = float(np.sqrt((rxm**2).sum() * (rym**2).sum()))
    if denom <= 0:
        return float("nan")
    return float((rxm * rym).sum() / denom)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    if args.seed is not None and args.seed >= 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    rng = np.random.RandomState(seed=args.seed)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device)
    conf: Dict[str, object] = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    env = OpenAIMPEPredatorPreyEnv(max_steps=int(args.max_steps_per_episode))
    state_dim = int(conf.get("state_dim", env.n_state))
    prey_action_dim = int(conf.get("prey_action_dim", env.n_action_prey))
    opp_action_dim = int(conf.get("opp_action_dim", env.n_action_predator))
    n_predators = int(getattr(env, "n_predators", 1))

    opponent_set_dir = conf.get("opponent_set_dir", "checkpoints/fixed_opponents")
    fixed_opponent_data = load_opponent_set(
        set_type="training",
        opponent_set_dir=str(opponent_set_dir),
        indices=None,
        device="cpu",
    )
    if not fixed_opponent_data:
        raise RuntimeError(f"No opponents loaded from {opponent_set_dir}")
    opponents: List[OpponentPolicy] = []
    for od in fixed_opponent_data:
        opp = OpponentPolicy(state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators)
        opp.load_state_dict(od["state_dict"])
        opp.to(device)
        opp.eval()
        opponents.append(opp)

    prey_policy = PreyPolicy(state_dim=state_dim, action_dim=prey_action_dim, goal_dim=int(conf.get("goal_dim", state_dim))).to(device)
    prey_policy.load_state_dict(ckpt["prey_policy"])
    prey_policy.eval()

    opp_model = OpponentPolicyModel(state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators).to(device)
    opp_model.load_state_dict(ckpt["opp_model"])
    opp_model.eval()

    if "dynamics" not in ckpt:
        raise ValueError("This analysis requires a checkpoint with dynamics (warmup/base agent).")
    dynamics = DynamicsModel(
        state_dim=state_dim,
        self_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
    ).to(device)
    dynamics.load_state_dict(ckpt["dynamics"])
    dynamics.eval()

    rows: List[Dict[str, object]] = []
    step_rows: List[Dict[str, object]] = []

    print(
        f"[Analyze p(n)] ckpt={ckpt_path} | episodes={args.num_episodes} | "
        f"h={args.hdbscan_h} | K={args.num_rollouts} | depth={args.rollout_depth} | K_goal_max={args.K_goal_max}",
        flush=True,
    )

    for ep in range(int(args.num_episodes)):
        s = env.reset()
        done = False
        opp_i = int(rng.randint(0, len(opponents)))
        opp_policy = opponents[opp_i]

        steps = 0
        while (not done) and steps < int(args.max_steps_per_episode):
            s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)

            # Warmup behavior: act with c=0
            c_zero = torch.zeros((1, prey_policy.goal_dim), dtype=torch.float32, device=device)
            with torch.no_grad():
                dist = prey_policy(s_tensor, c_zero)
                a_self, _ = select_action_and_log_prob(dist)
            a_self_int = int(a_self.item())

            # Opponent action from fixed policy
            with torch.no_grad():
                dist_opp = opp_policy(s_tensor)
                a_opp, _ = select_action_and_log_prob(dist_opp)
            a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

            # Analysis on stride
            if steps % int(args.step_stride) == 0:
                S_T = _rollout_terminal_states(
                    s_t=s,
                    opp_model=opp_model,
                    dynamics=dynamics,
                    prey_policy=prey_policy,
                    rollout_depth=int(args.rollout_depth),
                    num_rollouts=int(args.num_rollouts),
                    n_self_actions=prey_action_dim,
                    n_opp_actions=opp_action_dim,
                    device=device,
                )
                clusters = _cluster_step(S_T, h=int(args.hdbscan_h), K_goal_max=int(args.K_goal_max))

                # Final definition: rank by stability and normalize.
                if clusters:
                    clusters_A = sorted(clusters, key=lambda t: float(t[2]), reverse=True)[: int(args.K_goal_max)]
                    wA = [float(stab) for (_cid, _sz, stab) in clusters_A]
                    pA = _normalize(wA)

                    max_size_A = max([sz for (_cid, sz, _stab) in clusters_A])
                    p_mass_on_max_size_A = float(
                        sum(p for p, (_cid, sz, _stab) in zip(pA, clusters_A) if sz == max_size_A)
                    )
                else:
                    clusters_A, pA, wA = [], [], []
                    max_size_A = 0
                    p_mass_on_max_size_A = 0.0

                step_rows.append(
                    {
                        "episode": ep + 1,
                        "step": steps,
                        "opponent_index": opp_i,
                        "num_clusters_raw": len(clusters),
                        "num_clusters": len(clusters_A),
                        "max_size": int(max_size_A),
                        "p_mass_on_max_size": float(p_mass_on_max_size_A),
                    }
                )

                for rank, ((_cid, sz, stab), p) in enumerate(zip(clusters_A, pA), start=1):
                    rows.append(
                        {
                            "episode": ep + 1,
                            "step": steps,
                            "opponent_index": opp_i,
                            "rank": rank,
                            "cluster_id": int(_cid),
                            "size": int(sz),
                            "stability": float(stab),
                            "w": float(stab),
                            "p": float(p),
                        }
                    )

            step_out = env.step(a_self_int, a_opp_vec)
            if isinstance(step_out, tuple) and len(step_out) == 5:
                s_next, _r_self, _a_opp_obs, done, _info = step_out
            elif isinstance(step_out, tuple) and len(step_out) == 4:
                s_next, _r_self, done, _info = step_out
            else:
                raise ValueError(f"Unexpected env.step output length: {len(step_out)}")

            s = s_next
            steps += 1

        if (ep + 1) % 10 == 0 or (ep + 1) == int(args.num_episodes):
            print(f"[Analyze p(n)] progress: {ep+1}/{args.num_episodes} episodes", flush=True)

    # Write CSVs
    clusters_csv = out_dir / "cluster_p_distribution.csv"
    steps_csv = out_dir / "step_summary.csv"

    if rows:
        with open(clusters_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "episode",
                    "step",
                    "opponent_index",
                    "rank",
                    "cluster_id",
                    "size",
                    "stability",
                    "w",
                    "p",
                ],
            )
            w.writeheader()
            for r in rows:
                w.writerow(r)

    if step_rows:
        with open(steps_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "episode",
                    "step",
                    "opponent_index",
                    "num_clusters_raw",
                    "num_clusters",
                    "max_size",
                    "p_mass_on_max_size",
                ],
            )
            w.writeheader()
            for r in step_rows:
                w.writerow(r)

    # Print quick diagnostics
    sizes = np.asarray([float(r["size"]) for r in rows], dtype=np.float64) if rows else np.array([])
    ps = np.asarray([float(r["p"]) for r in rows], dtype=np.float64) if rows else np.array([])
    rho = _spearman(sizes, ps) if sizes.size else float("nan")
    pmax = (
        np.asarray([float(r["p_mass_on_max_size"]) for r in step_rows], dtype=np.float64)
        if step_rows
        else np.array([])
    )

    print(f"[Analyze p(n)] wrote: {clusters_csv}", flush=True)
    print(f"[Analyze p(n)] wrote: {steps_csv}", flush=True)
    print(f"[Analyze p(n)] Spearman(size, p) = {rho:.3f}", flush=True)
    if pmax.size:
        print(
            f"[Analyze p(n)] mass on max-size cluster (per step) "
            f"mean={pmax.mean():.3f} p95={np.percentile(pmax,95):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()


