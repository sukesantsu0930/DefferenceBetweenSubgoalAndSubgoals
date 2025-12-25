"""
Environment interface for OpenAI MPE Predator–Prey (simple_tag), used in TSOM.

We wrap the original `multiagent-particle-envs` implementation that you added
in `multiagent-particle-envs-master/` and expose a simple interface:

    s_0 = env.reset()                                  # prey's observation
    s', r_self, a_opp_taken, done, info = env.step(a_self, a_opp)

where `a_self` is the prey (good agent) action and `a_opp` is a joint opponent
action that we broadcast to all adversarial agents, and `a_opp_taken` is the
executed opponent action (identical to `a_opp` in this wrapper).
"""

import abc
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class TimeStep:
    s: np.ndarray
    r_self: float
    done: bool
    info: Dict[str, Any]


class PredatorPreyEnv(abc.ABC):
    """
    Abstract interface for the Predator–Prey environment.

    Note: the environment now exposes the realized opponent action a_opp_t as
    part of the step output so that callers can condition on what was actually
    executed.
    """

    @abc.abstractmethod
    def reset(self) -> np.ndarray:
        """Reset environment and return initial state s_0."""

    @abc.abstractmethod
    def step(
        self, a_self: int, a_opp: Any
    ) -> Tuple[np.ndarray, float, Any, bool, Dict[str, Any]]:
        """
        Step environment with prey and (joint) opponent action.

        Arguments:
            a_self: int action for the prey (good agent).
            a_opp:  int (broadcast to all predators) or List[int] of length n_predators.

        Returns:
            s_next: next state vector
            r_self: reward of the prey
            a_opp_taken: opponent action(s) actually applied by the env (List[int] of length n_predators)
            done:   episode termination flag
            info:   env-specific info dict (contains "a_opp" as List[int])
        """


class OpenAIMPEPredatorPreyEnv(PredatorPreyEnv):
    """
    Wrapper around OpenAI's `multiagent-particle-envs` simple_tag scenario.

    The underlying code lives in:
        `multiagent-particle-envs-master/`
    which is added to `sys.path` at runtime so that `make_env` works without
    installing the package.

    Supports Reward Randomization (RPG) via reward_weights parameter.
    """

    def __init__(
        self,
        scenario_name: str = "simple_tag",
        max_steps: int = 100,
        reward_weights: Dict[str, float] = None,
        opp_reward_mode: str = "raw_total",
    ):
        # Add multiagent-particle-envs-master to sys.path
        base_dir = Path(__file__).resolve().parents[2]
        mpe_dir = base_dir / "multiagent-particle-envs-master"
        if mpe_dir.exists() and str(mpe_dir) not in sys.path:
            sys.path.insert(0, str(mpe_dir))

        from make_env import make_env  # type: ignore

        self._env = make_env(scenario_name)
        # Use discrete integer actions so that we can pass int indices directly from policies.
        setattr(self._env, "discrete_action_input", True)
        self._n_agents: int = self._env.n

        # Identify prey (good) vs predators (adversaries) using scenario's flags.
        world_agents = self._env.world.agents
        self._predator_indices: List[int] = [
            i for i, ag in enumerate(world_agents) if ag.adversary
        ]
        self._prey_indices: List[int] = [
            i for i, ag in enumerate(world_agents) if not ag.adversary
        ]
        assert len(self._prey_indices) == 1, "Expected exactly one prey (good agent)."
        self._prey_idx: int = self._prey_indices[0]
        self.n_predators: int = len(self._predator_indices)

        # Episode horizon (the underlying MPE env has no done condition; we enforce one here)
        self._max_steps: int = int(max_steps)
        self._step_count: int = 0

        # Action dimensions (assume Discrete for all agents)
        self.n_action_prey: int = self._env.action_space[self._prey_idx].n
        self.n_action_predator: int = self._env.action_space[
            self._predator_indices[0]
        ].n

        # Infer state dimension from a reset: we use prey observation as "state"
        self._step_count = 0
        obs_n = self._env.reset()
        self.n_state: int = int(len(obs_n[self._prey_idx]))

        # Reward Randomization (RPG): reward weights for diverse opponent strategies
        # Default weights (1.0) correspond to original reward structure
        # Weights are applied to opponent (predator) rewards to encourage diversity
        if reward_weights is None:
            reward_weights = {
                "collision": 1.0,  # weight for collision reward (±10)
                "boundary": 1.0,  # weight for boundary penalty
                "distance_shape": 1.0,  # weight for distance shaping (if enabled)
            }
        self.reward_weights = reward_weights
        # Opponent reward mode:
        # - "raw_total": sum of raw MPE predator rewards across all predators (MBOM-style)
        # - "randomized": reward-randomization surrogate (used when creating diverse opponent policies)
        if opp_reward_mode not in ("raw_total", "randomized"):
            raise ValueError(
                f"opp_reward_mode must be 'raw_total' or 'randomized', got {opp_reward_mode!r}"
            )
        self.opp_reward_mode = opp_reward_mode

    def reset(self) -> np.ndarray:
        # Reset underlying env and episode step counter
        self._step_count = 0
        obs_n = self._env.reset()
        return self._build_state(obs_n)

    def step(
        self, a_self: int, a_opp: Any
    ) -> Tuple[np.ndarray, float, Any, bool, Dict[str, Any]]:
        # MultiAgentEnv expects a list of actions, one per agent.
        # Accept scalar (broadcast) or iterable of length n_predators.
        actions: List[int] = [0] * self._n_agents
        actions[self._prey_idx] = int(a_self)
        if isinstance(a_opp, (list, tuple, np.ndarray)):
            if len(a_opp) != self.n_predators:
                raise ValueError(
                    f"a_opp must have length {self.n_predators}, got {len(a_opp)}"
                )
            for p_idx, agent_idx in enumerate(self._predator_indices):
                actions[agent_idx] = int(a_opp[p_idx])
            a_opp_taken = [int(x) for x in a_opp]
        else:
            for agent_idx in self._predator_indices:
                actions[agent_idx] = int(a_opp)
            a_opp_taken = [int(a_opp)] * self.n_predators

        obs_n, reward_n, done_n, info_n = self._env.step(actions)

        self._step_count += 1

        s_next = self._build_state(obs_n)
        r_self = float(reward_n[self._prey_idx])

        # Reward Randomization (RPG): Decompose opponent rewards into features and apply weights
        # According to the paper: R(s, a1, a2; i) = φ(s, a1, a2; i)^T w
        # where φ is the feature vector and w is the weight vector
        #
        # In simple_tag, predator (adversary) rewards have the following structure:
        # - Collision feature: +10 when any predator catches the prey
        # - Distance shaping: -0.1 * min_distance (disabled in original env, shape=False)
        # - Boundary penalty: not applicable to predators
        #
        # To implement Reward Randomization, we:
        # 1. Decompose the reward into feature components: φ = [φ_collision, φ_distance, ...]
        # 2. Apply randomized weights: R_weighted = w_collision * φ_collision + w_distance * φ_distance + ...
        # 3. Each seed gets different weights, creating different reward functions

        # Extract raw opponent rewards (sum/mean across all predators)
        r_opp_raw_total = float(sum(reward_n[idx] for idx in self._predator_indices))
        r_opp_raw_mean = float(r_opp_raw_total / max(1, len(self._predator_indices)))

        # Compute feature vector φ from state/reward
        agents = self._env.world.agents
        prey_agent = agents[self._prey_idx]

        # Feature 1: Collision count (how many predators are colliding with prey)
        # In MPE simple_tag, each colliding predator receives +10, so total raw predator reward
        # is proportional to the number of collisions.
        def _is_collision(agent1, agent2) -> bool:
            delta_pos = agent1.state.p_pos - agent2.state.p_pos
            dist = np.sqrt(np.sum(np.square(delta_pos)))
            dist_min = agent1.size + agent2.size
            return bool(dist < dist_min)

        collisions_count = 0
        for pred_idx in self._predator_indices:
            pred_agent = agents[pred_idx]
            if _is_collision(pred_agent, prey_agent):
                collisions_count += 1

        # Feature 2: Distance to prey (for distance shaping)
        # We compute this feature even if not in original reward, to enable diversity via weight variation.
        min_distances = []
        for pred_idx in self._predator_indices:
            pred_agent = agents[pred_idx]
            dist = np.sqrt(
                np.sum(np.square(pred_agent.state.p_pos - prey_agent.state.p_pos))
            )
            min_distances.append(dist)
        min_distance = min(min_distances) if len(min_distances) > 0 else 0.0
        distance_feature = float(min_distance)

        # Feature 3: Prey boundary penalty magnitude (encourages herding prey to boundaries)
        # In simple_tag, prey reward includes: rew -= bound(|pos|)
        def _bound(x: float) -> float:
            if x < 0.9:
                return 0.0
            if x < 1.0:
                return (x - 0.9) * 10.0
            return float(min(np.exp(2 * x - 2), 10.0))

        boundary_penalty = 0.0
        for p in range(2):
            boundary_penalty += _bound(float(abs(prey_agent.state.p_pos[p])))

        # Apply Reward Randomization: R_weighted = φ^T w
        # Get randomized weights (sampled per seed in create_fixed_opponent_set.py)
        w_collision = self.reward_weights.get("collision", 1.0)
        w_boundary = self.reward_weights.get("boundary", 1.0)
        w_distance = self.reward_weights.get("distance_shape", 1.0)

        # Compute weighted reward components
        # Collision: each colliding predator yields +10 in simple_tag
        r_opp_collision = float(w_collision) * 10.0 * float(collisions_count)

        # Boundary: give predators positive reward proportional to prey's boundary penalty magnitude
        r_opp_boundary = float(w_boundary) * float(boundary_penalty)

        # Distance shaping: -0.1 * min_distance (as in MPE shaped variants)
        r_opp_distance = -0.1 * float(w_distance) * float(distance_feature)

        # Total opponent reward: sum of weighted features (randomized surrogate)
        r_opp_rr = r_opp_collision + r_opp_boundary + r_opp_distance

        # Choose which opponent reward to expose as info["r_opp"]
        # TSOM training/eval typically wants raw MPE reward (so curves are comparable to prey reward scale).
        # Opponent-set creation wants the randomized surrogate.
        r_opp = r_opp_rr if self.opp_reward_mode == "randomized" else r_opp_raw_total

        # Underlying env never returns done=True, so we add our own horizon-based termination.
        done_env = bool(any(done_n))
        done_horizon = self._step_count >= self._max_steps
        done = done_env or done_horizon
        info: Dict[str, Any] = {
            "raw_rewards": reward_n,
            "r_opp": r_opp,
            "r_opp_raw_total": r_opp_raw_total,
            "r_opp_raw_mean": r_opp_raw_mean,
            "r_opp_rr": r_opp_rr,
            "rr_terms": {
                "collision_count": int(collisions_count),
                "min_distance": float(distance_feature),
                "boundary_penalty": float(boundary_penalty),
            },
            "dones": done_n,
            "infos": info_n,
            "step_count": self._step_count,
            "done_horizon": done_horizon,
            "a_opp": a_opp_taken,  # 相手のアクションを観測可能にする
        }
        return s_next, r_self, a_opp_taken, done, info

    def _build_state(self, obs_n: List[np.ndarray]) -> np.ndarray:
        """
        Return the prey agent's observation as the state vector s.
        """
        return np.asarray(obs_n[self._prey_idx], dtype=np.float32)
