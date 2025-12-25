"""
Environment interface for Thief-Police game, used in TSOM.

We wrap the original `multiagent-particle-envs` implementation with a custom
scenario `simple_thief_police` and expose a simple interface:

    s_0 = env.reset()                           # thief's observation
    s', r_self, done, info = env.step(a_self, a_opp)

where `a_self` is the thief (good agent) action and `a_opp` is a joint opponent
action that we broadcast to all police agents.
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


class ThiefPoliceEnv(abc.ABC):
    """Abstract interface for the Thief–Police environment."""

    @abc.abstractmethod
    def reset(self) -> np.ndarray:
        """Reset environment and return initial state s_0."""

    @abc.abstractmethod
    def step(
        self, a_self: int, a_opp: int
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Step environment with thief and (joint) opponent action.

        Arguments:
            a_self: int action for the thief (good agent).
            a_opp:  int action for police (joint action index or shared action).

        Returns:
            s_next: next state vector
            r_self: reward of the thief
            done:   episode termination flag
            info:   env-specific info dict
        """


class OpenAIMPEThiefPoliceEnv(ThiefPoliceEnv):
    """
    Wrapper around custom `simple_thief_police` scenario.

    The underlying code lives in:
        `Predator_Prey/multiagent-particle-envs-master/`
    which is added to `sys.path` at runtime so that `make_env` works without
    installing the package.
    """

    def __init__(
        self,
        scenario_name: str = "simple_thief_police",
        max_steps: int = 100,
        R_treasure: float = 10.0,
        R_catch: float = 10.0,
        r_treasure: float = 0.1,
        r_catch: float = None,  # Uses collision detection if None
        terminate_on_catch: bool = True,
    ):
        # Add multiagent-particle-envs-master to sys.path
        base_dir = Path(__file__).resolve().parents[3]
        mpe_dir = base_dir / "Predator_Prey" / "multiagent-particle-envs-master"
        if mpe_dir.exists() and str(mpe_dir) not in sys.path:
            sys.path.insert(0, str(mpe_dir))

        import multiagent.scenarios as scenarios
        from multiagent.environment import MultiAgentEnv

        # Load scenario and set config before creating world
        self._scenario = scenarios.load(scenario_name + ".py").Scenario()

        # Store config parameters
        self.R_treasure = float(R_treasure)
        self.R_catch = float(R_catch)
        self.r_treasure = float(r_treasure)
        self.r_catch = float(r_catch) if r_catch is not None else None
        self.terminate_on_catch = bool(terminate_on_catch)

        # Set config in scenario
        self._scenario.R_treasure = self.R_treasure
        self._scenario.R_catch = self.R_catch
        self._scenario.r_treasure = self.r_treasure
        self._scenario.r_catch = self.r_catch
        self._scenario.terminate_on_catch = self.terminate_on_catch

        # Create world with configured scenario
        world = self._scenario.make_world()

        # Create multiagent environment
        self._env = MultiAgentEnv(
            world,
            self._scenario.reset_world,
            self._scenario.reward,
            self._scenario.observation,
        )

        # Use discrete integer actions so that we can pass int indices directly from policies.
        setattr(self._env, "discrete_action_input", True)
        self._n_agents: int = self._env.n

        # Identify thief (good) vs police (adversaries) using scenario's flags.
        world_agents = self._env.world.agents
        self._police_indices: List[int] = [
            i for i, ag in enumerate(world_agents) if ag.adversary
        ]
        self._thief_indices: List[int] = [
            i for i, ag in enumerate(world_agents) if not ag.adversary
        ]
        assert len(self._thief_indices) == 1, "Expected exactly one thief (good agent)."
        self._thief_idx: int = self._thief_indices[0]
        self.n_police: int = len(self._police_indices)
        # Alias for compatibility with training code (architecture.txt uses "predator" generically)
        self.n_predators: int = self.n_police

        # Episode horizon
        self._max_steps: int = int(max_steps)
        self._step_count: int = 0

        # Action dimensions (assume Discrete for all agents)
        self.n_action_thief: int = self._env.action_space[self._thief_idx].n
        self.n_action_police: int = self._env.action_space[self._police_indices[0]].n

        # Alias for compatibility with training code (architecture.txt uses "prey" and "predator" generically)
        self.n_action_prey: int = self.n_action_thief
        self.n_action_predator: int = self.n_action_police

        # Infer state dimension from a reset: we use thief observation as "state"
        self._step_count = 0
        obs_n = self._env.reset()
        self.n_state: int = int(len(obs_n[self._thief_idx]))

        # Track treasure and catch events
        self._treasure_collected = False
        self._thief_caught = False

    def reset(self) -> np.ndarray:
        # Reset underlying env and episode step counter
        self._step_count = 0
        self._treasure_collected = False
        self._thief_caught = False

        # Update config in scenario before reset
        self._scenario.R_treasure = self.R_treasure
        self._scenario.R_catch = self.R_catch
        self._scenario.r_treasure = self.r_treasure
        self._scenario.r_catch = self.r_catch
        self._scenario.terminate_on_catch = self.terminate_on_catch

        obs_n = self._env.reset()
        return self._build_state(obs_n)

    def step(
        self, a_self: int, a_opp: int
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        # MultiAgentEnv expects a list of actions, one per agent.
        actions: List[int] = [0] * self._n_agents
        actions[self._thief_idx] = int(a_self)
        for idx in self._police_indices:
            actions[idx] = int(a_opp)

        obs_n, reward_n, done_n, info_n = self._env.step(actions)

        self._step_count += 1

        # Check for treasure collection and catch events
        world = self._env.world
        thief = world.agents[self._thief_idx]
        treasure = world.landmarks[0] if len(world.landmarks) > 0 else None

        # Check treasure collection
        treasure_collected_this_step = False
        if treasure is not None:
            if self._scenario.is_treasure_collected(thief, treasure):
                treasure_collected_this_step = True
                if not self._treasure_collected:  # Only respawn once per collection
                    self._scenario.respawn_treasure(world)
                    # Update observation after respawn
                    obs_n = [self._env._get_obs(agent) for agent in world.agents]
                self._treasure_collected = True
            else:
                self._treasure_collected = False

        # Check catch
        thief_caught_this_step = False
        for police_idx in self._police_indices:
            police = world.agents[police_idx]
            if self._scenario.is_collision(police, thief):
                thief_caught_this_step = True
                self._thief_caught = True
                if not self.terminate_on_catch:
                    # Respawn thief at random position
                    self._scenario.respawn_thief(world)
                    # Update observation after respawn
                    obs_n = [self._env._get_obs(agent) for agent in world.agents]
                break

        s_next = self._build_state(obs_n)
        r_self = float(reward_n[self._thief_idx])

        # Approximate two-player rewards:
        # - thief reward: reward at thief index
        # - opponent reward: sum of rewards for all police agents
        r_opp = float(sum(reward_n[idx] for idx in self._police_indices))

        # Episode termination
        done_env = bool(any(done_n))
        done_horizon = self._step_count >= self._max_steps
        done_catch = self._thief_caught and self.terminate_on_catch
        done = done_env or done_horizon or done_catch

        info: Dict[str, Any] = {
            "raw_rewards": reward_n,
            "r_opp": r_opp,
            "dones": done_n,
            "infos": info_n,
            "step_count": self._step_count,
            "done_horizon": done_horizon,
            "treasure_collected": treasure_collected_this_step,
            "thief_caught": thief_caught_this_step,
        }
        return s_next, r_self, done, info

    def _build_state(self, obs_n: List[np.ndarray]) -> np.ndarray:
        """
        Return the thief agent's observation as the state vector s.
        """
        return np.asarray(obs_n[self._thief_idx], dtype=np.float32)
