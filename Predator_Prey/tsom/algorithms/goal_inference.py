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
    min_samples: int = 2  # DEPRECATED: forced to min_cluster_size (kept for backward compatibility)
    K_goal_max: int = (
        5  # Maximum number of goal clusters (architecture.txt Algorithm 1)
    )


def _one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(indices.long(), num_classes=num_classes).float()


class GoalInferenceResult(NamedTuple):
    # Mixture used by the policy (after sorting/truncation and unimodal/multimodal selection).
    goal_mixture: List[Tuple[np.ndarray, float]]
    # All terminal states used for clustering, shape [K, state_dim]
    S_T: np.ndarray
    # Cluster sizes aligned to goal_mixture order (ranked by weight desc, truncated to K_goal_max,
    # and possibly truncated to 1 if unimodal).
    cluster_sizes: List[int]
    # --- Full clustering details for analysis / logging (no per-point dumps required) ---
    # Cluster ids (only non-noise clusters), sorted by raw weight (stability) desc.
    cluster_ids: List[int]
    # Cluster sizes aligned to cluster_ids (counts excluding noise).
    cluster_counts: List[int]
    # HDBSCAN cluster persistence (stability) aligned to cluster_ids.
    cluster_stabilities: List[float]
    # Raw weights used for ranking (currently equals stability), aligned to cluster_ids.
    cluster_weights_raw: List[float]
    # Cluster mean vectors μ, aligned to cluster_ids, shape [C, state_dim]
    cluster_mus: np.ndarray
    # Mask aligned to cluster_ids indicating whether this cluster is selected in goal_mixture
    # after truncation/unimodal selection.
    selected_mask: List[bool]
    # Optional: HDBSCAN condensed tree edges for nested/hierarchical structure analysis.
    # Each row is (parent, child, lambda_val, child_size).
    condensed_tree: List[Tuple[int, int, float, int]]


def _cluster_terminal_states(
    S_T_arr: np.ndarray,
    cfg: GoalInferenceConfig,
) -> Tuple[
    List[Tuple[np.ndarray, float]],
    List[int],
    List[int],
    List[int],
    List[float],
    List[float],
    np.ndarray,
    List[bool],
    List[Tuple[int, int, float, int]],
]:
    """
    Cluster terminal states with HDBSCAN and return:
      - goal_mixture: (mu_j, w_j) sorted by weight desc and normalized
      - cluster_sizes: size(count) per selected cluster, aligned with goal_mixture order

    Note: If no cluster is found, returns a single zero-mode with size 0 and
    empty clustering details (labels=-1).
    """
    if hdbscan is None:
        raise ImportError("hdbscan is required for rollout_based_goal_inference.")

    K = int(S_T_arr.shape[0])
    state_dim = int(S_T_arr.shape[1])

    if K < cfg.min_cluster_size:
        zero_mode = (np.zeros(state_dim, dtype=np.float32), 1.0)
        return (
            [zero_mode],
            [0],
            [],
            [],
            [],
            [],
            np.zeros((0, state_dim), dtype=np.float32),
            [],
            [],
        )

    # Policy: "density resolution" == "min cluster size"
    # Enforce min_samples = min_cluster_size (ignore cfg.min_samples).
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=int(cfg.min_cluster_size),
        min_samples=int(cfg.min_cluster_size),
    )
    labels = clusterer.fit_predict(S_T_arr)
    valid_mask = labels >= 0
    if not np.any(valid_mask):
        zero_mode = (np.zeros(state_dim, dtype=np.float32), 1.0)
        return (
            [zero_mode],
            [0],
            [],
            [],
            [],
            [],
            np.zeros((0, state_dim), dtype=np.float32),
            [],
            [],
        )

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
        # Final adopted definition:
        #   w_c = stability(c)
        w_raw = float(stability)
        cluster_info.append((cid_int, int(count), float(stability), float(w_raw)))

    cluster_info.sort(key=lambda x: x[3], reverse=True)

    # Full cluster details (before truncation/unimodal selection)
    full_cluster_ids: List[int] = []
    full_counts: List[int] = []
    full_stabilities: List[float] = []
    full_w_raw: List[float] = []
    full_mus: List[np.ndarray] = []
    for cluster_id, count, stability, w_raw in cluster_info:
        pts = S_T_arr[labels == cluster_id]
        mu = pts.mean(axis=0).astype(np.float32)
        full_cluster_ids.append(int(cluster_id))
        full_counts.append(int(count))
        full_stabilities.append(float(stability))
        full_w_raw.append(float(w_raw))
        full_mus.append(mu)

    # Selection policy (truncation + uni/multi)
    selected_info = list(cluster_info)
    if len(cluster_info) > cfg.K_goal_max:
        selected_info = selected_info[: cfg.K_goal_max]

    if not cfg.multimodal:
        selected_info = selected_info[:1]

    goal_mixture: List[Tuple[np.ndarray, float]] = []
    cluster_sizes: List[int] = []
    total_weight = 0.0

    selected_ids = set(int(x[0]) for x in selected_info)
    selected_mask = [cid in selected_ids for cid in full_cluster_ids]

    # Condensed tree edges for nested cluster analysis (if available)
    condensed_tree_rows: List[Tuple[int, int, float, int]] = []
    condensed = getattr(clusterer, "condensed_tree_", None)
    raw_tree = getattr(condensed, "_raw_tree", None)
    if raw_tree is not None:
        # raw_tree is a structured numpy array with fields: parent, child, lambda_val, child_size
        try:
            for row in raw_tree:
                condensed_tree_rows.append(
                    (
                        int(row["parent"]),
                        int(row["child"]),
                        float(row["lambda_val"]),
                        int(row["child_size"]),
                    )
                )
        except Exception:
            # Be defensive: if hdbscan internals differ, keep empty list.
            condensed_tree_rows = []

    for cluster_id, count, _stability, w_raw in selected_info:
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

    return (
        goal_mixture,
        cluster_sizes,
        full_cluster_ids,
        full_counts,
        full_stabilities,
        full_w_raw,
        np.asarray(full_mus, dtype=np.float32),
        selected_mask,
        condensed_tree_rows,
    )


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
    (
        goal_mixture,
        _cluster_sizes,
        _cluster_ids,
        _cluster_counts,
        _cluster_stabilities,
        _cluster_weights_raw,
        _cluster_mus,
        _selected_mask,
        _condensed_tree,
    ) = _cluster_terminal_states(S_T_arr, cfg)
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
    (
        goal_mixture,
        cluster_sizes,
        cluster_ids,
        cluster_counts,
        cluster_stabilities,
        cluster_weights_raw,
        cluster_mus,
        selected_mask,
        condensed_tree,
    ) = _cluster_terminal_states(S_T_arr, cfg)
    return GoalInferenceResult(
        goal_mixture=goal_mixture,
        S_T=S_T_arr,
        cluster_sizes=cluster_sizes,
        cluster_ids=cluster_ids,
        cluster_counts=cluster_counts,
        cluster_stabilities=cluster_stabilities,
        cluster_weights_raw=cluster_weights_raw,
        cluster_mus=cluster_mus,
        selected_mask=selected_mask,
        condensed_tree=condensed_tree,
    )
