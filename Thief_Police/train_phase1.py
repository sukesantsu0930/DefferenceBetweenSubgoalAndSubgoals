import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from tsom.envs.thief_police_env import OpenAIMPEThiefPoliceEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.policy import OpponentPolicy, OpponentPolicyModel, PreyPolicy
from tsom.train.pretrain import PretrainConfig, run_pretraining

# Common opponent loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.opponent_loader import load_opponent_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 pretraining for Thief–Police (MBOM-style)."
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_episodes", type=int, default=1000)
    parser.add_argument("--num_opponents", type=int, default=8)
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=16,
        help="Deprecated: goal_dim is now state_dim. Kept for backward compatibility.",
    )
    parser.add_argument("--env_model_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--opponent_set_dir",
        type=str,
        default="checkpoints/fixed_opponents",
        help="Directory containing pretrained fixed opponents.",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="checkpoints/phase1/latest",
        help="Directory to save Phase 1 checkpoints.",
    )
    # Thief-Police specific config
    parser.add_argument(
        "--R_treasure", type=float, default=10.0, help="Reward for treasure collection."
    )
    parser.add_argument(
        "--R_catch", type=float, default=10.0, help="Reward for catching thief."
    )
    parser.add_argument(
        "--r_treasure", type=float, default=0.1, help="Radius for treasure collection."
    )
    parser.add_argument(
        "--r_catch",
        type=float,
        default=None,
        help="Radius for catch (None = use collision detection).",
    )
    parser.add_argument(
        "--terminate_on_catch",
        action="store_true",
        help="Terminate episode on catch (default: False, respawn).",
    )
    parser.add_argument(
        "--max_steps", type=int, default=100, help="Maximum steps per episode."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Reproducibility
    if args.seed is not None and args.seed >= 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device(args.device)

    # Environment
    env = OpenAIMPEThiefPoliceEnv(
        max_steps=args.max_steps,
        R_treasure=args.R_treasure,
        R_catch=args.R_catch,
        r_treasure=args.r_treasure,
        r_catch=args.r_catch,
        terminate_on_catch=args.terminate_on_catch,
    )

    state_dim = env.n_state
    thief_action_dim = env.n_action_thief
    opp_action_dim = env.n_action_police

    # Models
    # goal_dim = state_dim (target-state is now in state space, not latent space)
    prey_policy = PreyPolicy(
        state_dim=state_dim,
        action_dim=thief_action_dim,
        goal_dim=state_dim,
    )

    # Load fixed opponents from the opponent set (pretrained)
    print(f"[Phase1] Loading fixed opponents from {args.opponent_set_dir}...")
    fixed_opponent_data = load_opponent_set(
        set_type="training",
        opponent_set_dir=args.opponent_set_dir,
        indices=None,  # Load all opponents
        device="cpu",  # Load to CPU first, will move to device later
    )

    if len(fixed_opponent_data) != args.num_opponents:
        raise ValueError(
            f"Expected {args.num_opponents} fixed opponents, "
            f"but loaded {len(fixed_opponent_data)} from {args.opponent_set_dir}"
        )

    # Create opponent policies and load their state_dicts
    opponents: List[OpponentPolicy] = []
    for opp_data in fixed_opponent_data:
        opp_policy = OpponentPolicy(state_dim=state_dim, action_dim=opp_action_dim)
        opp_policy.load_state_dict(opp_data["state_dict"])
        opponents.append(opp_policy)

    print(
        f"[Phase1] Loaded {len(opponents)} fixed opponents (they will NOT be updated during training)."
    )
    opp_model = OpponentPolicyModel(state_dim=state_dim, action_dim=opp_action_dim)
    dynamics = DynamicsModel(
        state_dim=state_dim,
        self_action_dim=thief_action_dim,
        opp_action_dim=opp_action_dim,
    )

    cfg = PretrainConfig(
        num_episodes=args.num_episodes,
        buffer_capacity=5000,
        env_model_batch_size=args.env_model_batch_size,
        device=args.device,
    )

    # Run Phase 1 pretraining
    replay_buffer = run_pretraining(
        env=env,
        prey_policy=prey_policy,
        opponents=opponents,
        opp_model=opp_model,
        dynamics=dynamics,
        cfg=cfg,
    )

    # Save checkpoints
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "prey_policy": prey_policy.state_dict(),
        "opponents": [opp.state_dict() for opp in opponents],
        "opp_model": opp_model.state_dict(),
        "dynamics": dynamics.state_dict(),
        "config": {
            "state_dim": state_dim,
            "thief_action_dim": thief_action_dim,
            "opp_action_dim": opp_action_dim,
            "latent_dim": args.latent_dim,
            "num_opponents": args.num_opponents,
            "num_episodes": args.num_episodes,
            "env_model_batch_size": args.env_model_batch_size,
            "buffer_capacity": cfg.buffer_capacity,
            "device": args.device,
            "seed": args.seed,
            "opponent_set_dir": args.opponent_set_dir,
            "R_treasure": args.R_treasure,
            "R_catch": args.R_catch,
            "r_treasure": args.r_treasure,
            "r_catch": args.r_catch,
            "terminate_on_catch": args.terminate_on_catch,
            "max_steps": args.max_steps,
        },
    }
    ckpt_path = ckpt_dir / "models.pt"
    torch.save(ckpt, ckpt_path)

    # Optionally, store replay buffer size as a simple sanity check
    with open(ckpt_dir / "buffer_size.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(replay_buffer)}\n")

    # Save a human-readable hyperparameter summary for this run.
    hparams_path = ckpt_dir / "hparams.txt"
    try:
        with open(hparams_path, "w", encoding="utf-8") as f:
            f.write("Phase1 (single-process) hyperparameters\n")
            f.write("=== CLI args ===\n")
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write("\n=== Checkpoint config ===\n")
            for k, v in sorted(ckpt["config"].items()):
                f.write(f"{k}: {v}\n")
    except OSError:
        # Best-effort logging only.
        pass

    print(f"[Phase1] Pretraining finished. Checkpoints saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()
