import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from tsom.algorithms.goal_inference import (
    GoalInferenceConfig,
    rollout_based_goal_inference,
)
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

# Common opponent loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate a TSOM checkpoint produced by train_base_model_shared.py or train_phase1_mp.py.\n"
            "- base/shared: prey acts with c=0 (no goal inference)\n"
            "- cond: prey acts with â^opp predicted by opp_model\n"
            "- uni/multi: prey acts with rollout-based goal inference (HDBSCAN) using dynamics+opp_model"
        )
    )
    p.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to a checkpoint file (models.pt).",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num_eval_episodes", type=int, default=200)
    p.add_argument("--max_steps_per_episode", type=int, default=200)
    p.add_argument(
        "--mode_override",
        type=str,
        choices=["base", "cond", "uni", "multi", "reverse_uni", "reverse_multi", "uncond"],
        default=None,
        help="Override mode inferred from the checkpoint.",
    )
    # Goal inference params (uni/multi only)
    p.add_argument("--rollout_depth", type=int, default=5)
    p.add_argument("--num_rollouts", type=int, default=32)
    p.add_argument("--K_goal_max", type=int, default=5)
    p.add_argument("--hdbscan_min_cluster_size", type=int, default=5)
    p.add_argument(
        "--hdbscan_min_samples",
        type=int,
        default=2,
        help="DEPRECATED: ignored (min_samples is forced to equal min_cluster_size).",
    )
    p.add_argument(
        "--hdbscan_h",
        type=int,
        default=None,
        help="HDBSCAN policy parameter h. Enforce min_cluster_size=min_samples=h.",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _infer_mode(ckpt: dict, override: Optional[str]) -> str:
    if override is not None:
        return override
    m = ckpt.get("mode", None)
    if isinstance(m, str) and m in {"cond", "uni", "multi", "reverse_uni", "reverse_multi", "uncond"}:
        return m
    # train_base_model_shared.py checkpoints do not have "mode" by default.
    return "base"


def _sample_opponent_action(
    opp_policy: OpponentPolicy, s_tensor: torch.Tensor
) -> List[int]:
    with torch.no_grad():
        dist = opp_policy(s_tensor)
        a_opp, _ = select_action_and_log_prob(dist)
    return [int(x) for x in a_opp.view(-1).tolist()]


def _choose_c_rollout(
    mode: str,
    s: np.ndarray,
    opp_model: OpponentPolicyModel,
    dynamics: DynamicsModel,
    prey_policy_uni_multi: PreyPolicy,
    cfg_goal: GoalInferenceConfig,
    device: torch.device,
    rng: np.random.RandomState,
) -> np.ndarray:
    goal_mixture, _S_T = rollout_based_goal_inference(
        s_t=s,
        opp_model=opp_model,
        dynamics=dynamics,
        cfg=cfg_goal,
        device=device,
        prey_policy=prey_policy_uni_multi,
        epsilon=0.0,
    )
    if not goal_mixture:
        return np.zeros((prey_policy_uni_multi.goal_dim,), dtype=np.float32)
    if mode == "uni":
        return goal_mixture[0][0].astype(np.float32)
    if mode == "reverse_uni":
        return goal_mixture[-1][0].astype(np.float32)
    # multi: sample cluster index using w_j (already normalized; re-normalize defensively)
    weights = np.array([w for _mu, w in goal_mixture], dtype=np.float32)
    w_sum = float(weights.sum())
    if w_sum > 0:
        p = weights / w_sum
    else:
        p = np.ones_like(weights) / len(weights)
    if mode == "multi":
        j = int(rng.choice(len(goal_mixture), p=p))
        return goal_mixture[j][0].astype(np.float32)
    # reverse_multi: sample from q ∝ (1 - p)
    if len(goal_mixture) <= 1:
        return goal_mixture[0][0].astype(np.float32)
    q_raw = 1.0 - p
    q_sum = float(q_raw.sum())
    if q_sum > 0:
        q = q_raw / q_sum
    else:
        q = np.ones_like(q_raw) / len(q_raw)
    j = int(rng.choice(len(goal_mixture), p=q))
    return goal_mixture[j][0].astype(np.float32)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    rng = np.random.RandomState(seed=args.seed)
    if args.seed is not None and args.seed >= 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    conf = ckpt.get("config", {})

    mode = _infer_mode(ckpt, args.mode_override)

    # Environment
    env = OpenAIMPEPredatorPreyEnv(max_steps=args.max_steps_per_episode)
    state_dim = int(conf.get("state_dim", env.n_state))
    prey_action_dim = int(conf.get("prey_action_dim", env.n_action_prey))
    opp_action_dim = int(conf.get("opp_action_dim", env.n_action_predator))
    n_predators = int(getattr(env, "n_predators", 1))
    if env.n_state != state_dim:
        raise ValueError(
            f"State dim mismatch: env.n_state={env.n_state}, ckpt.state_dim={state_dim}"
        )

    opponent_set_dir = conf.get("opponent_set_dir", "checkpoints/fixed_opponents")
    num_opponents = int(conf.get("num_opponents", 0))

    # Load fixed opponents
    fixed_opponent_data = load_opponent_set(
        set_type="training",
        opponent_set_dir=opponent_set_dir,
        indices=None,
        device="cpu",
    )
    if num_opponents and len(fixed_opponent_data) != num_opponents:
        raise ValueError(
            f"Expected {num_opponents} fixed opponents, but loaded {len(fixed_opponent_data)} from {opponent_set_dir}"
        )
    opponents: List[OpponentPolicy] = []
    for od in fixed_opponent_data:
        opp = OpponentPolicy(
            state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
        )
        opp.load_state_dict(od["state_dict"])
        opponents.append(opp)
    if not opponents:
        raise RuntimeError(f"No opponents loaded from {opponent_set_dir}")

    # Models
    if mode == "cond":
        prey_policy_cond = PreyPolicyConditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
        ).to(device)
        prey_policy_cond.load_state_dict(ckpt["prey_policy"])
        prey_policy_cond.eval()
        prey_policy_uni_multi = None
        prey_policy_uncond = None
    elif mode == "uncond":
        prey_policy_uncond = PreyPolicyUnconditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
        ).to(device)
        prey_policy_uncond.load_state_dict(ckpt["prey_policy"])
        prey_policy_uncond.eval()
        prey_policy_uni_multi = None
        prey_policy_cond = None
    else:
        prey_policy_uni_multi = PreyPolicy(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            goal_dim=int(conf.get("goal_dim", state_dim)),
        ).to(device)
        prey_policy_uni_multi.load_state_dict(ckpt["prey_policy"])
        prey_policy_uni_multi.eval()
        prey_policy_cond = None
        prey_policy_uncond = None

    opp_model = OpponentPolicyModel(
        state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
    ).to(device)
    opp_model.load_state_dict(ckpt["opp_model"])
    opp_model.eval()

    dynamics = None
    if mode in {"uni", "multi", "reverse_uni", "reverse_multi"}:
        if "dynamics" not in ckpt:
            raise ValueError(
                "uni/multi evaluation requires dynamics in the checkpoint."
            )
        dynamics = DynamicsModel(
            state_dim=state_dim,
            self_action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
        ).to(device)
        dynamics.load_state_dict(ckpt["dynamics"])
        dynamics.eval()

    for opp in opponents:
        opp.to(device)
        opp.eval()

    gi_cfg = None
    if mode in {"uni", "multi", "reverse_uni", "reverse_multi"}:
        if args.hdbscan_h is not None:
            h = int(args.hdbscan_h)
        else:
            h = int(args.hdbscan_min_cluster_size)
            if int(args.hdbscan_min_samples) != h:
                print(
                    f"[Eval-TSOM] WARNING: --hdbscan_min_samples is deprecated and ignored. "
                    f"Forcing min_samples=min_cluster_size={h}.",
                    flush=True,
                )
        gi_cfg = GoalInferenceConfig(
            rollout_depth=args.rollout_depth,
            num_rollouts=args.num_rollouts,
            n_self_actions=prey_action_dim,
            n_opp_actions=opp_action_dim,
            multimodal=(mode in {"multi", "reverse_uni", "reverse_multi"}),
            K_goal_max=args.K_goal_max,
            min_cluster_size=h,
            min_samples=h,
        )

    prey_returns: List[float] = []
    opp_returns: List[float] = []

    print(
        f"[Eval-TSOM] ckpt={ckpt_path} | mode={mode} | episodes={args.num_eval_episodes} | "
        f"max_steps={args.max_steps_per_episode} | opponents={len(opponents)}",
        flush=True,
    )

    for ep in range(args.num_eval_episodes):
        s = env.reset()
        done = False
        i = int(rng.randint(0, len(opponents)))
        opp_policy = opponents[i]

        ep_ret_prey = 0.0
        ep_ret_opp = 0.0
        steps = 0

        while not done and steps < args.max_steps_per_episode:
            s_tensor = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)

            # Prey action (mode-specific)
            if mode == "base":
                assert prey_policy_uni_multi is not None
                c_zero = torch.zeros(
                    (1, prey_policy_uni_multi.goal_dim),
                    dtype=torch.float32,
                    device=device,
                )
                with torch.no_grad():
                    dist = prey_policy_uni_multi(s_tensor, c_zero)
                    a_self, _ = select_action_and_log_prob(dist)
                a_self_int = int(a_self.item())
            elif mode == "cond":
                assert prey_policy_cond is not None
                with torch.no_grad():
                    dist_hat = opp_model(s_tensor)
                    a_opp_hat, _ = select_action_and_log_prob(dist_hat)
                    dist = prey_policy_cond(s_tensor, a_opp_hat)
                    a_self, _ = select_action_and_log_prob(dist)
                a_self_int = int(a_self.item())
            elif mode == "uncond":
                assert prey_policy_uncond is not None
                with torch.no_grad():
                    dist = prey_policy_uncond(s_tensor)
                    a_self, _ = select_action_and_log_prob(dist)
                a_self_int = int(a_self.item())
            else:  # uni / multi
                assert (
                    prey_policy_uni_multi is not None
                    and dynamics is not None
                    and gi_cfg is not None
                )
                c = _choose_c_rollout(
                    mode,
                    s,
                    opp_model,
                    dynamics,
                    prey_policy_uni_multi,
                    gi_cfg,
                    device,
                    rng,
                )
                c_tensor = torch.tensor(
                    c, dtype=torch.float32, device=device
                ).unsqueeze(0)
                with torch.no_grad():
                    dist = prey_policy_uni_multi(s_tensor, c_tensor)
                    a_self, _ = select_action_and_log_prob(dist)
                a_self_int = int(a_self.item())

            # Opponent action from fixed policy π^{(i)}
            a_opp_vec = _sample_opponent_action(opp_policy, s_tensor)

            step_out = env.step(a_self_int, a_opp_vec)
            if isinstance(step_out, tuple) and len(step_out) == 5:
                s_next, r_self, _a_opp_taken, done, info = step_out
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
            steps += 1

        prey_returns.append(ep_ret_prey)
        opp_returns.append(ep_ret_opp)

        if (ep + 1) % 20 == 0 or (ep + 1) == args.num_eval_episodes:
            print(
                f"[Eval-TSOM] ep={ep+1}/{args.num_eval_episodes} | prey_return={ep_ret_prey:.3f} | opp_return={ep_ret_opp:.3f}",
                flush=True,
            )

    prey_arr = np.asarray(prey_returns, dtype=np.float32)
    opp_arr = np.asarray(opp_returns, dtype=np.float32)
    print(
        f"[Eval-TSOM] Prey: min={prey_arr.min():.3f}, max={prey_arr.max():.3f}, mean={prey_arr.mean():.3f}, std={prey_arr.std():.3f}",
        flush=True,
    )
    print(
        f"[Eval-TSOM] Opp : min={opp_arr.min():.3f}, max={opp_arr.max():.3f}, mean={opp_arr.mean():.3f}, std={opp_arr.std():.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
