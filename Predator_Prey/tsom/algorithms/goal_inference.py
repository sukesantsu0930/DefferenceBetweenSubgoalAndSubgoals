import warnings
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch

try:
    import hdbscan
except ImportError:  # pragma: no cover - optional at framework stage
    hdbscan = None

from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import OpponentPolicyModel, PreyPolicy


@dataclass
class GoalInferenceConfig:
    rollout_depth: int
    num_rollouts: int
    n_self_actions: int
    n_opp_actions: int
    multimodal: bool = (
        False  # True: use all clusters (multimodal), False: use only cluster with max weight (unimodal)
    )
    # HDBSCAN clustering hyperparameters
    min_cluster_size: int = 2  # Minimum cluster size for HDBSCAN
    min_samples: int = 2  # Minimum samples for HDBSCAN
    K_goal_max: int = (
        5  # Maximum number of goal clusters (architecture.txt Algorithm 1)
    )


def _one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(indices.long(), num_classes=num_classes).float()


class GoalInferenceResult(NamedTuple):
    goal_mixture: List[Tuple[np.ndarray, float]]
    S_T: np.ndarray
    # Cluster sizes aligned to goal_mixture order (ranked by weight desc, truncated to K_goal_max,
    # and possibly truncated to 1 if unimodal).
    cluster_sizes: List[int]


def _cluster_terminal_states(
    S_T_arr: np.ndarray,
    cfg: GoalInferenceConfig,
) -> Tuple[List[Tuple[np.ndarray, float]], List[int]]:
    """
    Cluster terminal states with HDBSCAN and return:
      - goal_mixture: (mu_j, w_j) sorted by weight desc and normalized
      - cluster_sizes: size(count) per selected cluster, aligned with goal_mixture order

    Note: If no cluster is found, returns a single zero-mode with size 0.
    """
    if hdbscan is None:
        raise ImportError("hdbscan is required for rollout_based_goal_inference.")

    K = int(S_T_arr.shape[0])
    state_dim = int(S_T_arr.shape[1])

    if K < cfg.min_cluster_size:
        zero_mode = (np.zeros(state_dim, dtype=np.float32), 1.0)
        return [zero_mode], [0]

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=cfg.min_cluster_size,
        min_samples=cfg.min_samples,
    )
    labels = clusterer.fit_predict(S_T_arr)
    valid_mask = labels >= 0
    if not np.any(valid_mask):
        zero_mode = (np.zeros(state_dim, dtype=np.float32), 1.0)
        return [zero_mode], [0]

    unique, counts = np.unique(labels[valid_mask], return_counts=True)

    persistence_arr = getattr(clusterer, "cluster_persistence_", None)
    if persistence_arr is not None and len(persistence_arr) > 0:
        persistence_by_id = {
            int(i): float(persistence_arr[i]) for i in range(len(persistence_arr))
        }
    else:
        persistence_by_id = {}

    # cluster_info: (cluster_id, count, stability, raw_weight)
    cluster_info = []
    for cid, count in zip(unique, counts):
        cid_int = int(cid)
        stability = persistence_by_id.get(cid_int, 1.0)
        # Weight definition (architecture.txt):
        #   w_c ∝ s_c · log(1 + n_c)
        # where:
        #   s_c = HDBSCAN stability (cluster_persistence_)
        #   n_c = cluster size (count)
        w_raw = float(stability) * float(np.log1p(float(count)))
        cluster_info.append((cid_int, int(count), float(stability), float(w_raw)))

    cluster_info.sort(key=lambda x: x[3], reverse=True)

    if len(cluster_info) > cfg.K_goal_max:
        cluster_info = cluster_info[: cfg.K_goal_max]

    if not cfg.multimodal:
        cluster_info = cluster_info[:1]

    goal_mixture: List[Tuple[np.ndarray, float]] = []
    cluster_sizes: List[int] = []
    total_weight = 0.0

    for cluster_id, count, _stability, w_raw in cluster_info:
        pts = S_T_arr[labels == cluster_id]
        mu_j = pts.mean(axis=0)
        goal_mixture.append((mu_j.astype(np.float32), float(w_raw)))
        cluster_sizes.append(int(count))
        total_weight += float(w_raw)

    if total_weight > 0:
        goal_mixture = [(mu, w / total_weight) for (mu, w) in goal_mixture]
    else:
        goal_mixture = [
            (mu, 1.0 / max(1, len(goal_mixture))) for (mu, _w) in goal_mixture
        ]

    return goal_mixture, cluster_sizes


def rollout_based_goal_inference(
    s_t: np.ndarray,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    cfg: GoalInferenceConfig,
    device: torch.device,
    prey_policy: Optional[PreyPolicy] = None,
    epsilon: float = 0.0,  # ε-greedy rate (0.0 = pure policy, >0.0 = ε-greedy)
) -> Tuple[List[Tuple[np.ndarray, float]], np.ndarray]:
    """
    TSOM target-state inference (rollout-based) returning multimodal distribution.

    We:
        - rollout K trajectories using the learned dynamics Γ_ζ and opponent model π_φ^{opp}
        - cluster terminal states directly in state space with HDBSCAN
        - return mixture distribution {(μ_j, w_j)}_{j=1..M} where μ_j is mean state and w_j is weight

    Returns:
        goal_mixture: List of (μ_j, w_j) tuples, where μ_j is [state_dim] and w_j is float weight
        S_T: final states used for clustering, shape [K, state_dim]
    """
    # Vectorized rollout over K = cfg.num_rollouts trajectories on GPU.
    # Initial state is broadcasted to shape [K, state_dim].
    K = cfg.num_rollouts
    s = torch.tensor(s_t, dtype=torch.float32, device=device).unsqueeze(
        0
    )  # [1, state_dim]
    s = s.repeat(K, 1)  # [K, state_dim]

    # Precompute neutral goal embedding (c=0) if prey_policy is provided.
    if prey_policy is not None:
        goal_dim = prey_policy.goal_dim
        c_zero = torch.zeros((K, goal_dim), dtype=torch.float32, device=device)
    else:
        c_zero = None

    for _ in range(cfg.rollout_depth):
        # --- Prey actions for all K trajectories at once ---
        if prey_policy is not None:
            with torch.no_grad():
                # Use prey policy π_θ(a | s, c=0) directly
                dist_self = prey_policy(s, c_zero)
                if epsilon > 0.0:
                    # ε-greedy mix with uniform random over action space (for future flexibility)
                    a_policy = dist_self.sample()  # [K]
                    random_actions = torch.randint(
                        0, cfg.n_self_actions, (K,), device=device
                    )
                    bernoulli = torch.rand(K, device=device) < epsilon
                    a_self_idx = torch.where(bernoulli, random_actions, a_policy)
                else:
                    # Pure policy (epsilon = 0): use policy directly
                    a_self_idx = dist_self.sample()  # [K]
        else:
            # Fallback: pure random actions (original behavior)
            a_self_idx = torch.randint(0, cfg.n_self_actions, (K,), device=device)

        a_self_oh = _one_hot(a_self_idx, cfg.n_self_actions)  # [K, n_self_actions]

        # Opponent actions from π_φ^{opp} for all K states
        # opp_model returns logits [K, P, A] where P = n_predators
        with torch.no_grad():
            dist_opp = opp_model(
                s
            )  # logits shape: [K, P, A] or [K, A] if n_predators=1
            if dist_opp.logits.dim() == 3:
                # [K, P, A] -> sample per predator independently
                logits_flat = dist_opp.logits.reshape(
                    -1, dist_opp.logits.shape[-1]
                )  # [K*P, A]
                a_opp_flat = torch.distributions.Categorical(
                    logits=logits_flat
                ).sample()  # [K*P]
                a_opp_idx = a_opp_flat.reshape(
                    dist_opp.logits.shape[0], dist_opp.logits.shape[1]
                )  # [K, P]
                n_predators = dist_opp.logits.shape[1]
            else:
                # [K, A] -> single predator case
                a_opp_idx = torch.distributions.Categorical(
                    logits=dist_opp.logits
                ).sample()  # [K]
                a_opp_idx = a_opp_idx.unsqueeze(-1)  # [K, 1]
                n_predators = 1
        # Convert to one-hot [K, P, A]
        a_opp_oh = _one_hot(a_opp_idx, cfg.n_opp_actions)  # [K, P, A] or [K, 1, A]
        if a_opp_oh.dim() == 3 and a_opp_oh.shape[1] == 1 and n_predators > 1:
            # Broadcast single predator to all predators
            a_opp_oh = a_opp_oh.expand(-1, n_predators, -1)  # [K, P, A]

        # One rollout step in learned dynamics for all K trajectories
        with torch.no_grad():
            dyn_out = dynamics(s, a_self_oh, a_opp_oh)
            s = dyn_out.s_next_pred  # [K, state_dim]

    S_T_arr = s.detach().cpu().numpy()  # [K, state_dim]
    goal_mixture, _cluster_sizes = _cluster_terminal_states(S_T_arr, cfg)
    return goal_mixture, S_T_arr


def rollout_based_goal_inference_with_stats(
    s_t: np.ndarray,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    cfg: GoalInferenceConfig,
    device: torch.device,
    prey_policy: Optional[PreyPolicy] = None,
    epsilon: float = 0.0,
) -> GoalInferenceResult:
    """
    Same as rollout_based_goal_inference, but also returns cluster_sizes aligned to the returned mixture.
    This is used for per-episode logging of rank-wise cluster sizes without re-clustering.
    """
    K = cfg.num_rollouts
    s = torch.tensor(s_t, dtype=torch.float32, device=device).unsqueeze(0).repeat(K, 1)

    if prey_policy is not None:
        c_zero = torch.zeros(
            (K, prey_policy.goal_dim), dtype=torch.float32, device=device
        )
    else:
        c_zero = None

    for _ in range(cfg.rollout_depth):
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

        a_self_oh = _one_hot(a_self_idx, cfg.n_self_actions)

        with torch.no_grad():
            dist_opp = opp_model(s)
            if dist_opp.logits.dim() == 3:
                logits_flat = dist_opp.logits.reshape(-1, dist_opp.logits.shape[-1])
                a_opp_flat = torch.distributions.Categorical(
                    logits=logits_flat
                ).sample()
                a_opp_idx = a_opp_flat.reshape(
                    dist_opp.logits.shape[0], dist_opp.logits.shape[1]
                )
                n_predators = dist_opp.logits.shape[1]
            else:
                a_opp_idx = (
                    torch.distributions.Categorical(logits=dist_opp.logits)
                    .sample()
                    .unsqueeze(-1)
                )
                n_predators = 1

        a_opp_oh = _one_hot(a_opp_idx, cfg.n_opp_actions)
        if a_opp_oh.dim() == 3 and a_opp_oh.shape[1] == 1 and n_predators > 1:
            a_opp_oh = a_opp_oh.expand(-1, n_predators, -1)

        with torch.no_grad():
            dyn_out = dynamics(s, a_self_oh, a_opp_oh)
            s = dyn_out.s_next_pred

    S_T_arr = s.detach().cpu().numpy()
    goal_mixture, cluster_sizes = _cluster_terminal_states(S_T_arr, cfg)
    return GoalInferenceResult(
        goal_mixture=goal_mixture, S_T=S_T_arr, cluster_sizes=cluster_sizes
    )
