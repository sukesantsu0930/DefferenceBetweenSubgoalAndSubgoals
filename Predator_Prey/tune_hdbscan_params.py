"""
HDBSCANパラメータ模索スクリプト
学習済み共通ベースモデルを使用して、1エピソードロールアウトしながら
各ステップでクラスタの位置の表示をしながら、HDBSCANのパラメータを調整
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import tsom.algorithms.goal_inference as gi_mod
from tsom.algorithms.goal_inference import GoalInferenceConfig
from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import (
    OpponentPolicy,
    OpponentPolicyModel,
    PreyPolicy,
    select_action_and_log_prob,
)

# Common opponent loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HDBSCANパラメータ模索スクリプト（学習済み共通ベースモデルを使用）"
    )
    parser.add_argument(
        "--base_model_ckpt",
        type=str,
        required=True,
        help="Path to base model checkpoint (models.pt)",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--max_steps_per_episode",
        type=int,
        default=200,
        help="Episode horizon",
    )
    parser.add_argument(
        "--rollout_depth",
        type=int,
        default=5,
        help="Rollout depth for goal inference",
    )
    parser.add_argument(
        "--num_rollouts",
        type=int,
        default=32,
        help="Number of rollouts for goal inference",
    )
    parser.add_argument(
        "--hdbscan_min_cluster_size",
        type=int,
        default=5,
        help="HDBSCAN min_cluster_size parameter",
    )
    parser.add_argument(
        "--hdbscan_min_samples",
        type=int,
        default=2,
        help="DEPRECATED: ignored (min_samples is forced to equal min_cluster_size).",
    )
    parser.add_argument(
        "--hdbscan_h",
        type=int,
        default=None,
        help="HDBSCAN policy parameter h. Enforce min_cluster_size=min_samples=h.",
    )
    parser.add_argument(
        "--K_goal_max",
        type=int,
        default=5,
        help="Maximum number of goal clusters",
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="Use multimodal mode (use all clusters)",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _extract_world_positions_from_state(s: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Extract approximate world positions from prey observation (simple_tag).

    In MPE simple_tag, the good agent observation is:
        [vel(2), pos(2), landmark_rel(2*2), other_pos_rel(2*3)]
    where other_pos_rel are positions of the 3 adversaries relative to the prey.
    """
    s = np.asarray(s, dtype=np.float32).reshape(-1)
    if s.shape[0] == 14:
        prey_pos = s[2:4]
        # 3 predators relative positions
        p0_rel = s[8:10]
        p1_rel = s[10:12]
        p2_rel = s[12:14]
        predators = np.stack(
            [prey_pos + p0_rel, prey_pos + p1_rel, prey_pos + p2_rel], axis=0
        )
        return {"prey": prey_pos, "predators": predators}

    # Fallback: unknown observation format; best-effort interpret first two dims as prey pos
    prey_pos = s[:2] if s.shape[0] >= 2 else np.zeros((2,), dtype=np.float32)
    return {"prey": prey_pos, "predators": np.zeros((0, 2), dtype=np.float32)}


def _one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(indices.long(), num_classes=num_classes).float()


def _rollout_terminal_states(
    s_t: np.ndarray,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    cfg: GoalInferenceConfig,
    device: torch.device,
    prey_policy: Optional[PreyPolicy] = None,
    epsilon: float = 0.0,
) -> np.ndarray:
    """
    Vectorized rollouts over K trajectories to produce terminal states S_T for clustering.
    (We do clustering outside so we can print cluster sizes without clustering twice.)
    """
    K = cfg.num_rollouts
    s = (
        torch.tensor(s_t, dtype=torch.float32, device=device).unsqueeze(0).repeat(K, 1)
    )  # [K, state_dim]

    if prey_policy is not None:
        c_zero = torch.zeros(
            (K, prey_policy.goal_dim), dtype=torch.float32, device=device
        )
    else:
        c_zero = None

    for _ in range(cfg.rollout_depth):
        # Self action
        if prey_policy is not None:
            with torch.no_grad():
                dist_self = prey_policy(s, c_zero)
                if epsilon > 0.0:
                    a_policy = dist_self.sample()
                    random_actions = torch.randint(
                        0, cfg.n_self_actions, (K,), device=device
                    )
                    bernoulli = torch.rand(K, device=device) < epsilon
                    a_self_idx = torch.where(bernoulli, random_actions, a_policy)
                else:
                    a_self_idx = dist_self.sample()
        else:
            a_self_idx = torch.randint(0, cfg.n_self_actions, (K,), device=device)
        a_self_oh = _one_hot(a_self_idx, cfg.n_self_actions)  # [K, A_self]

        # Opp action
        with torch.no_grad():
            dist_opp = opp_model(s)
            if dist_opp.logits.dim() == 3:
                logits_flat = dist_opp.logits.reshape(
                    -1, dist_opp.logits.shape[-1]
                )  # [K*P, A]
                a_opp_flat = torch.distributions.Categorical(
                    logits=logits_flat
                ).sample()
                a_opp_idx = a_opp_flat.reshape(
                    dist_opp.logits.shape[0], dist_opp.logits.shape[1]
                )  # [K, P]
            else:
                a_opp_idx = (
                    torch.distributions.Categorical(logits=dist_opp.logits)
                    .sample()
                    .unsqueeze(-1)
                )  # [K,1]
        a_opp_oh = _one_hot(a_opp_idx, cfg.n_opp_actions)  # [K, P, A_opp]

        with torch.no_grad():
            dyn_out = dynamics(s, a_self_oh, a_opp_oh)
            s = dyn_out.s_next_pred

    return s.detach().cpu().numpy()


def _cluster_sizes_and_weights(
    S_T: np.ndarray,
    cfg: GoalInferenceConfig,
) -> Tuple[List[Tuple[np.ndarray, float]], List[int], bool]:
    """
    Cluster terminal states and build goal mixture.
    Returns: (goal_mixture, sizes, is_fallback)
    - goal_mixture is sorted by weight desc and w_j is normalized
    - sizes aligns with goal_mixture
    - is_fallback=True means "no clusters -> zero goal" behavior
    """
    if gi_mod.hdbscan is None:
        raise ImportError("hdbscan is required for HDBSCAN tuning.")

    K = int(S_T.shape[0])
    state_dim = int(S_T.shape[1])
    if K < cfg.min_cluster_size:
        return [(np.zeros(state_dim, dtype=np.float32), 1.0)], [K], True

    # Policy: min_samples = min_cluster_size
    clusterer = gi_mod.hdbscan.HDBSCAN(
        min_cluster_size=int(cfg.min_cluster_size),
        min_samples=int(cfg.min_cluster_size),
    )
    labels = clusterer.fit_predict(S_T)
    valid = labels >= 0
    if not np.any(valid):
        return [(np.zeros(state_dim, dtype=np.float32), 1.0)], [K], True

    unique, counts = np.unique(labels[valid], return_counts=True)
    persistence_arr = getattr(clusterer, "cluster_persistence_", None)
    if persistence_arr is not None and len(persistence_arr) > 0:
        persistence_by_id = {
            int(i): float(persistence_arr[i]) for i in range(len(persistence_arr))
        }
    else:
        persistence_by_id = {}

    cluster_info = []
    for cid, cnt in zip(unique, counts):
        cid_int = int(cid)
        stability = persistence_by_id.get(cid_int, 1.0)
        w_raw = float(stability)
        cluster_info.append((cid_int, int(cnt), float(w_raw)))

    cluster_info.sort(key=lambda x: x[2], reverse=True)
    if len(cluster_info) > cfg.K_goal_max:
        cluster_info = cluster_info[: cfg.K_goal_max]
    if not cfg.multimodal:
        cluster_info = cluster_info[:1]

    total_w = float(sum(w for _cid, _cnt, w in cluster_info))
    if total_w <= 0:
        weights = [1.0 / len(cluster_info)] * len(cluster_info)
    else:
        weights = [w / total_w for _cid, _cnt, w in cluster_info]

    goal_mixture: List[Tuple[np.ndarray, float]] = []
    sizes: List[int] = []
    for (cid, cnt, _w_raw), w_norm in zip(cluster_info, weights):
        mu = np.asarray(S_T[labels == cid].mean(axis=0), dtype=np.float32)
        goal_mixture.append((mu, float(w_norm)))
        sizes.append(int(cnt))

    return goal_mixture, sizes, False


def main() -> None:
    args = parse_args()
    # Make per-step output readable: suppress noisy library warnings that spam stdout/stderr.
    # (We silence all FutureWarnings here because sklearn/hdbscan can emit them every step,
    # and this script is meant for compact per-step diagnostics.)
    warnings.simplefilter("ignore", FutureWarning)
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=r".*code base is no longer maintained.*",
    )
    device = torch.device(args.device)

    if args.seed is not None and args.seed >= 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # Load base model checkpoint
    ckpt_path = Path(args.base_model_ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Base model checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    conf = ckpt["config"]

    state_dim = conf["state_dim"]
    prey_action_dim = conf["prey_action_dim"]
    opp_action_dim = conf["opp_action_dim"]
    opponent_set_dir = conf.get("opponent_set_dir", "checkpoints/fixed_opponents")

    # Environment
    env = OpenAIMPEPredatorPreyEnv(max_steps=args.max_steps_per_episode)
    assert (
        env.n_state == state_dim
    ), f"State dim mismatch: env.n_state={env.n_state}, ckpt.state_dim={state_dim}"
    # IMPORTANT: infer n_predators from env to avoid config mismatch (older checkpoints may not store it)
    n_predators = env.n_predators

    # Recreate models and load weights
    prey_policy = PreyPolicy(
        state_dim=state_dim,
        action_dim=prey_action_dim,
        goal_dim=state_dim,
    )
    prey_policy.load_state_dict(ckpt["prey_policy"])

    opp_model = OpponentPolicyModel(
        state_dim=state_dim,
        action_dim=opp_action_dim,
        n_predators=n_predators,
    )
    opp_model.load_state_dict(ckpt["opp_model"])

    dynamics = DynamicsModel(
        state_dim=state_dim,
        self_action_dim=prey_action_dim,
        opp_action_dim=opp_action_dim,
        n_predators=n_predators,
    )
    dynamics.load_state_dict(ckpt["dynamics"])

    # Load fixed opponents
    print(f"[Tune HDBSCAN] Loading fixed opponents from {opponent_set_dir}...")
    fixed_opponent_data = load_opponent_set(
        set_type="training",
        opponent_set_dir=opponent_set_dir,
        indices=None,
        device="cpu",
    )

    opponents: List[OpponentPolicy] = []
    for opp_data in fixed_opponent_data:
        opp_policy = OpponentPolicy(
            state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
        )
        opp_policy.load_state_dict(opp_data["state_dict"])
        opponents.append(opp_policy)

    print(f"[Tune HDBSCAN] Loaded {len(opponents)} fixed opponents.")

    prey_policy.to(device)
    opp_model.to(device)
    dynamics.to(device)
    for opp in opponents:
        opp.to(device)

    # Goal inference config
    if args.hdbscan_h is not None:
        h = int(args.hdbscan_h)
    else:
        h = int(args.hdbscan_min_cluster_size)
    cfg_goal = GoalInferenceConfig(
        rollout_depth=args.rollout_depth,
        num_rollouts=args.num_rollouts,
        n_self_actions=prey_action_dim,
        n_opp_actions=opp_action_dim,
        multimodal=args.multimodal,
        K_goal_max=args.K_goal_max,
        min_cluster_size=h,
        min_samples=h,
    )

    # Run exactly one episode; print minimal per-step info
    print(
        f"\n[Tune HDBSCAN] 1-episode run | "
        f"h={h} (min_cluster_size=min_samples) | "
        f"depth={args.rollout_depth}, num_rollouts={args.num_rollouts}, "
        f"K_goal_max={args.K_goal_max}, multimodal={args.multimodal}",
        flush=True,
    )

    s = env.reset()
    done = False
    step = 0

    # Sample a random opponent
    opp_idx = np.random.randint(0, len(opponents))
    opp_policy = opponents[opp_idx]

    print(f"[Tune HDBSCAN] Using opponent {opp_idx}", flush=True)
    ep_ret_prey = 0.0
    ep_ret_opp = 0.0

    while not done and step < args.max_steps_per_episode:
        s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)

        # Rollout terminal states and cluster once (so we can print sizes)
        S_T = _rollout_terminal_states(
            s, opp_model, dynamics, cfg_goal, device, prey_policy
        )
        goal_mixture, sizes, is_fallback = _cluster_sizes_and_weights(S_T, cfg_goal)

        if is_fallback:
            print(f"step={step:03d} clusters=0 sizes=[] FALLBACK", flush=True)
            c = np.zeros(state_dim, dtype=np.float32)
        else:
            sizes_str = "[" + ",".join(str(x) for x in sizes) + "]"
            print(
                f"step={step:03d} clusters={len(goal_mixture)} sizes={sizes_str}",
                flush=True,
            )
            if args.multimodal:
                weights = np.array([w for _mu, w in goal_mixture], dtype=np.float32)
                w_sum = float(weights.sum())
                p = (
                    (weights / w_sum)
                    if w_sum > 0
                    else (np.ones_like(weights) / len(weights))
                )
                idx = int(np.random.choice(len(goal_mixture), p=p))
                c = goal_mixture[idx][0]
            else:
                c = goal_mixture[0][0]

        c_tensor = torch.tensor(c, dtype=torch.float32, device=device).unsqueeze(0)
        prey_dist = prey_policy(s_tensor, c_tensor)
        a_self, logp_self = select_action_and_log_prob(prey_dist)
        a_self_int = int(a_self.item())

        # Opponent action
        opp_dist = opp_policy(s_tensor)
        a_opp, logp_opp = select_action_and_log_prob(opp_dist)
        a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

        # Environment step
        step_out = env.step(a_self_int, a_opp_vec)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            s_next, r_self, a_opp_observed, done, info = step_out
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            s_next, r_self, done, info = step_out
        else:
            raise ValueError(f"Unexpected env.step output length: {len(step_out)}")

        if isinstance(info, dict) and "r_opp" in info:
            r_opp = float(info["r_opp"])
        else:
            r_opp = -float(r_self)

        ep_ret_prey += float(r_self)
        ep_ret_opp += float(r_opp)

        s = s_next
        step += 1

    print(f"[Tune HDBSCAN] Episode finished after {step} steps", flush=True)
    print(
        f"[Tune HDBSCAN] Total return prey={ep_ret_prey:.3f} opp={ep_ret_opp:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
