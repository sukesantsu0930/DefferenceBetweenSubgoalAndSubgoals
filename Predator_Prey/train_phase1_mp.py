import argparse
import csv
import gzip
import json
import multiprocessing as mp
import os
import queue as pyqueue
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from tsom.algorithms.goal_inference import (
    GoalInferenceConfig,
    rollout_based_goal_inference,
    rollout_based_goal_inference_with_stats,
)
from tsom.algorithms.ppo import PPOConfig, PPOTrainer, PPOValueNet
from tsom.buffer.replay_buffer import ReplayBuffer
from tsom.envs.predator_prey_env import OpenAIMPEPredatorPreyEnv
from tsom.models.dynamics import DynamicsModel
from tsom.models.goal_net import GoalInferenceNet
from tsom.models.policy import (
    OpponentPolicy,
    OpponentPolicyModel,
    PreyPolicy,
    PreyPolicyConditional,
    PreyPolicyUnconditional,
    select_action_and_log_prob,
)
from tsom.train.pretrain import PretrainConfig, PreyPolicyZeroGoal

# Common opponent loader
sys.path.insert(0, str(Path(__file__).parent))
from utils.learning_curve import (
    save_learning_curve_plots,
    write_hparams_txt,
    write_learning_curve_csv,
)
from utils.opponent_loader import load_opponent_set


def rollout_worker(
    worker_id: int,
    args: argparse.Namespace,
    param_queue: mp.Queue,
    data_queue: mp.Queue,
) -> None:
    """
    Worker process:
    - Owns its own Predator–Prey environment and local copies of policies.
    - Receives parameters from parent, performs rollouts, and sends back episode data.
    """
    # Keep worker logs readable (sklearn/hdbscan can emit FutureWarnings every step)
    warnings.simplefilter("ignore", FutureWarning)
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=r".*code base is no longer maintained.*",
    )
    # Each worker runs environments on CPU
    device = torch.device("cpu")

    env = OpenAIMPEPredatorPreyEnv(max_steps=args.max_steps_per_episode)
    state_dim = env.n_state
    prey_action_dim = env.n_action_prey
    opp_action_dim = env.n_action_predator
    n_predators = env.n_predators

    # Local models (initialized lazily once we know mode from the first message)
    mode = None  # set by first "run" message
    prey_policy = None
    dynamics = None
    goal_net = None
    # Optional: per-worker clustering dumps (uni/multi only). Use per-worker files to avoid
    # multi-process write corruption.
    clusters_calls_writer = None
    clusters_calls_f = None

    # opponent model は全モードで共通
    opp_model = OpponentPolicyModel(
        state_dim=state_dim,
        action_dim=opp_action_dim,
        n_predators=n_predators,
    ).to(device)

    # Opponents list will be initialized from parent process state_dicts
    # The length will be determined by the number of state_dicts received
    opponents: List[OpponentPolicy] = []

    rng = np.random.RandomState(seed=worker_id)

    while True:
        msg: Dict[str, Any] = param_queue.get()
        cmd = msg.get("cmd", None)
        if cmd == "exit":
            # Close any open dump files before exiting.
            try:
                if clusters_calls_f is not None:
                    clusters_calls_f.close()
            finally:
                clusters_calls_f = None
                clusters_calls_writer = None
            break

        if cmd != "run":
            continue

        # 最初のメッセージでmodeを取得し、モデルを初期化
        if mode is None:
            mode = msg["mode"]
            if mode == "cond":
                prey_policy = PreyPolicyConditional(
                    state_dim=state_dim,
                    action_dim=prey_action_dim,
                    opp_action_dim=opp_action_dim,
                    n_predators=n_predators,
                ).to(device)
                dynamics = None
                goal_net = None
            elif mode == "uncond":
                prey_policy = PreyPolicyUnconditional(
                    state_dim=state_dim,
                    action_dim=prey_action_dim,
                ).to(device)
                dynamics = None
                goal_net = None
            elif mode in ["uni", "multi", "reverse_uni", "reverse_multi"]:
                prey_policy = PreyPolicy(
                    state_dim=state_dim,
                    action_dim=prey_action_dim,
                    goal_dim=state_dim,
                ).to(device)
                # IMPORTANT: uni/multi では GoalInference に dynamics が必須
                dynamics = DynamicsModel(
                    state_dim=state_dim,
                    self_action_dim=prey_action_dim,
                    opp_action_dim=opp_action_dim,
                    n_predators=n_predators,
                ).to(device)
                goal_net = GoalInferenceNet(
                    state_dim=state_dim,
                    opp_action_dim=opp_action_dim,
                    goal_dim=state_dim,
                    n_predators=n_predators,
                ).to(device)

            # Set up per-worker clustering dumps for goal-inference modes if requested.
            if args.save_goal_clusters and mode in ["uni", "multi", "reverse_uni", "reverse_multi"]:
                base_dir = os.path.dirname(os.path.abspath(args.ckpt_dir))
                os.makedirs(base_dir, exist_ok=True)
                clusters_calls_path = os.path.join(
                    base_dir, f"clusters_calls_w{int(worker_id)}.csv.gz"
                )
                calls_header = [
                    "it",
                    "worker_id",
                    "episodes_done_at_dispatch",
                    "episode_in_batch",
                    "step",
                    "state_dim",
                    "K_rollouts",
                    "n_clusters",
                    "clusters_json",
                    "condensed_tree_json",
                ]

                if clusters_calls_writer is None:
                    new_file = not os.path.exists(clusters_calls_path)
                    clusters_calls_f = gzip.open(
                        clusters_calls_path, "at", encoding="utf-8", newline=""
                    )
                    clusters_calls_writer = csv.writer(clusters_calls_f)
                    if new_file:
                        clusters_calls_writer.writerow(calls_header)

        # Load weights from parent
        prey_policy.load_state_dict(msg["prey_policy"])
        opp_model.load_state_dict(msg["opp_model"])
        if dynamics is not None and msg["dynamics"] is not None:
            dynamics.load_state_dict(msg["dynamics"])
        if goal_net is not None and msg["goal_net"] is not None:
            goal_net.load_state_dict(msg["goal_net"])

        opp_sds: List[Dict[str, Any]] = msg["opponents"]
        # Initialize opponents list if needed (first time or if length changed)
        if len(opponents) != len(opp_sds):
            opponents.clear()
            opponents.extend(
                [
                    OpponentPolicy(
                        state_dim=state_dim,
                        action_dim=opp_action_dim,
                        n_predators=n_predators,
                    ).to(device)
                    for _ in range(len(opp_sds))
                ]
            )
        # Load state_dicts
        for opp, sd in zip(opponents, opp_sds):
            opp.load_state_dict(sd)

        episodes_per_worker: int = msg.get("episodes_per_worker", 1)
        goal_inference_cfg = msg.get(
            "goal_inference_cfg", None
        )  # Goal推論設定（uni/multiモードのみ）
        episodes_done_global = msg.get("episodes_done", 0)  # グローバルなエピソード数
        it_global = msg.get("it", None)  # training iteration index (for logging/debug)
        E_warmup = msg.get("E_warmup", 45000)  # Warmupエピソード数

        worker_episodes: List[Dict[str, Any]] = []

        for episode_in_batch in range(int(episodes_per_worker)):
            s = env.reset()
            done = False

            # Sample opponent index for this episode (uniform over fixed opponent set)
            i = int(rng.randint(0, len(opponents)))
            opp_policy = opponents[i]

            # エピソードデータ収集（選択されたモードのみ）
            ep_prey_states: List[np.ndarray] = []
            ep_prey_actions: List[int] = []
            ep_prey_logps: List[float] = []
            ep_prey_rewards: List[float] = []
            ep_prey_dones: List[float] = []
            ep_prey_goals: List[np.ndarray] = []  # uni/multiモードで使用
            ep_num_clusters: List[int] = (
                []
            )  # 各タイムステップで見つかったクラスタ数（uni/multiモードのみ）
            # 各タイムステップでのクラスタ要素数（rank別）を集計するための中間統計
            # 欠損(rankが存在しないステップ)は平均の分母に入れない
            K_goal_max = 5
            if goal_inference_cfg is not None:
                K_goal_max = int(goal_inference_cfg.get("K_goal_max", 5))
            ep_rank_size_sum = [0.0 for _ in range(K_goal_max)]
            ep_rank_size_count = [0 for _ in range(K_goal_max)]

            # Buffer用データ
            ep_states: List[np.ndarray] = []
            ep_a_self: List[int] = []
            ep_a_opp: List[int] = []
            ep_a_opp_hat: List[List[int]] = (
                []
            )  # condモードで使用: â_t^opp（意思決定時の予測）
            ep_s_next: List[np.ndarray] = []
            ep_rewards: List[float] = []
            ep_dones: List[bool] = []
            ep_c: List[np.ndarray] = []  # uni/multiモードで使用

            ep_ret_prey = 0.0
            ep_ret_opp = 0.0

            steps = 0

            while not done and steps < args.max_steps_per_episode:
                s_tensor = torch.tensor(
                    s, dtype=torch.float32, device=device
                ).unsqueeze(0)

                # モードに応じた行動選択
                if mode == "cond":
                    # アクションモード: π_θ_cond(a | s, a^opp)
                    # architecture.txt の設計通り: 意思決定時に opponent model で予測したアクションを使用
                    with torch.no_grad():
                        if opp_model is not None:
                            opp_dist_pred = opp_model(s_tensor)
                            a_opp_pred, _ = select_action_and_log_prob(opp_dist_pred)
                            # a_opp_predは [1] (single predator) または [1, P] (multiple predators) の形状
                            # PreyPolicyConditionalは [B] または [B, n_predators] の形状を受け取れる
                        else:
                            # opp_modelがまだ初期化されていない場合はランダム
                            if n_predators == 1:
                                a_opp_pred = torch.tensor(
                                    [rng.randint(0, opp_action_dim)],
                                    dtype=torch.long,
                                    device=device,
                                )
                            else:
                                a_opp_pred = torch.tensor(
                                    [
                                        [
                                            rng.randint(0, opp_action_dim)
                                            for _ in range(n_predators)
                                        ]
                                    ],
                                    dtype=torch.long,
                                    device=device,
                                )

                    # PreyPolicyConditionalは a_opp を [B] または [B, n_predators] の形状で受け取る
                    prey_dist = prey_policy(s_tensor, a_opp_pred)
                    a_self, logp_self = select_action_and_log_prob(prey_dist)
                    c = None  # condモードではgoalは使用しない
                    # PPO更新時に cond policy の入力として使う â_t^opp（予測）を保持
                    a_opp_hat_vec = [int(x) for x in a_opp_pred.view(-1).tolist()]

                elif mode in ["uni", "multi", "reverse_uni", "reverse_multi"]:
                    # 単峰/多峰モード: Goal推論とサンプリング
                    # E_warmup期間中はc=0のみを使用（GoalInferenceをスキップ）
                    if episodes_done_global < E_warmup:
                        # Warmup期間: c=0を使用
                        c = np.zeros(state_dim, dtype=np.float32)
                        c_tensor = torch.tensor(
                            c, dtype=torch.float32, device=device
                        ).unsqueeze(0)
                        prey_dist = prey_policy(s_tensor, c_tensor)
                        a_self, logp_self = select_action_and_log_prob(prey_dist)
                        ep_num_clusters.append(
                            0
                        )  # GoalInferenceを行わないためクラスタ数は0
                    else:
                        # Warmup期間後: GoalInferenceを実行
                        # opp_modelとdynamicsはすべてのモードで初期化されている
                        if goal_inference_cfg is not None:
                            cfg_goal = GoalInferenceConfig(
                                rollout_depth=goal_inference_cfg["rollout_depth"],
                                num_rollouts=goal_inference_cfg["num_rollouts"],
                                n_self_actions=prey_action_dim,
                                n_opp_actions=opp_action_dim,
                                multimodal=goal_inference_cfg["multimodal"],
                                K_goal_max=goal_inference_cfg.get("K_goal_max", 5),
                                min_cluster_size=goal_inference_cfg.get(
                                    "min_cluster_size", 5
                                ),
                                min_samples=goal_inference_cfg.get("min_samples", 2),
                            )
                            gi_res = rollout_based_goal_inference_with_stats(
                                s, opp_model, dynamics, cfg_goal, device, prey_policy
                            )
                            goal_mixture = gi_res.goal_mixture

                            # Save clustering summary (no per-point elements):
                            # - cluster size/count
                            # - stability (HDBSCAN persistence)
                            # - cluster mean μ
                            # - nested/hierarchical structure via condensed tree (if available)
                            if clusters_calls_writer is not None:
                                state_dim_local = int(gi_res.S_T.shape[1])
                                clusters = []
                                for rank, (
                                    cid,
                                    cnt,
                                    stab,
                                    w_raw,
                                    sel,
                                ) in enumerate(
                                    zip(
                                        gi_res.cluster_ids,
                                        gi_res.cluster_counts,
                                        gi_res.cluster_stabilities,
                                        gi_res.cluster_weights_raw,
                                        gi_res.selected_mask,
                                    )
                                ):
                                    mu = (
                                        gi_res.cluster_mus[rank].tolist()
                                        if gi_res.cluster_mus is not None
                                        and rank < int(gi_res.cluster_mus.shape[0])
                                        else []
                                    )
                                    clusters.append(
                                        {
                                            "rank": int(rank),
                                            "cluster_id": int(cid),
                                            "count": int(cnt),
                                            "stability": float(stab),
                                            "weight_raw": float(w_raw),
                                            "selected": bool(sel),
                                            "mu": mu,
                                        }
                                    )

                                clusters_calls_writer.writerow(
                                    [
                                        it_global,
                                        int(worker_id),
                                        int(episodes_done_global),
                                        int(episode_in_batch),
                                        int(steps),
                                        int(state_dim_local),
                                        int(gi_res.S_T.shape[0]),
                                        int(len(clusters)),
                                        json.dumps(clusters, separators=(",", ":")),
                                        json.dumps(
                                            gi_res.condensed_tree or [],
                                            separators=(",", ":"),
                                        ),
                                    ]
                                )
                            # Rank-wise cluster sizes aligned to goal_mixture order.
                            # 欠損(rankなし)は分母に入れない（=ここでは加算しない）
                            for r, sz in enumerate(gi_res.cluster_sizes):
                                if r >= len(ep_rank_size_sum):
                                    break
                                # sz==0 は「クラスタなしフォールバック」の場合にのみ出る想定。
                                # 0 も値として加算してよいが、その場合も rank は存在しているので count に入れる。
                                ep_rank_size_sum[r] += float(sz)
                                ep_rank_size_count[r] += 1

                            # クラスタ数を記録
                            num_clusters = len(goal_mixture) if goal_mixture else 0
                            ep_num_clusters.append(num_clusters)

                            # Goalサンプリングとアクション生成
                            if goal_mixture:
                                if mode == "uni":
                                    # 単峰モード: argmax_j w_jで選択（architecture.txt Algorithm 1 line 20）
                                    # goal_mixtureは既に重みでソート済みなので、最初の要素が最大重み
                                    mu, _w = goal_mixture[0]
                                    c = mu
                                    c_tensor = torch.tensor(
                                        c, dtype=torch.float32, device=device
                                    ).unsqueeze(0)
                                    prey_dist = prey_policy(s_tensor, c_tensor)
                                    a_self, logp_self = select_action_and_log_prob(
                                        prey_dist
                                    )
                                elif mode == "reverse_uni":
                                    # 逆転単峰: argmin_j w_j（最小stabilityクラスタ）を選択
                                    mu_min, _w_min = goal_mixture[-1]
                                    c = mu_min
                                    c_tensor = torch.tensor(
                                        c, dtype=torch.float32, device=device
                                    ).unsqueeze(0)
                                    prey_dist = prey_policy(s_tensor, c_tensor)
                                    a_self, logp_self = select_action_and_log_prob(
                                        prey_dist
                                    )
                                elif mode == "multi":
                                    # 多峰モード: 各クラスタからアクションを生成し、密度に基づくsoftmaxで選択
                                    # (1) 各クラスタ j について、c_j = μ_j としてアクション a_j を生成
                                    actions_per_cluster = []
                                    logps_per_cluster = []
                                    weights_list = []

                                    for mu_j, w_j in goal_mixture:
                                        c_j = mu_j
                                        c_j_tensor = torch.tensor(
                                            c_j, dtype=torch.float32, device=device
                                        ).unsqueeze(0)
                                        prey_dist_j = prey_policy(s_tensor, c_j_tensor)
                                        a_j, logp_j = select_action_and_log_prob(
                                            prey_dist_j
                                        )
                                        actions_per_cluster.append(a_j)
                                        logps_per_cluster.append(logp_j)
                                        weights_list.append(w_j)

                                    # (2) 密度 w_j に基づいて softmax で重み p_j を計算
                                    weights_array = np.array(
                                        weights_list, dtype=np.float32
                                    )
                                    # w_j は正規化済み（Σ w_j = 1）として扱う。念のため再正規化。
                                    w_sum = float(weights_array.sum())
                                    if w_sum > 0:
                                        p_j = weights_array / w_sum
                                    else:
                                        p_j = np.ones_like(weights_array) / len(
                                            weights_array
                                        )

                                    # (3) Categorical({p_j}) からクラスタインデックス j を選択
                                    idx = rng.choice(len(goal_mixture), p=p_j)

                                    # (4) 選択されたクラスタに対応するアクション a_j を使用
                                    a_self = actions_per_cluster[idx]
                                    logp_self = logps_per_cluster[idx]

                                    # データ保存用に選択されたクラスタのgoalを保存
                                    mu_selected, _ = goal_mixture[idx]
                                    c = mu_selected
                                else:  # reverse_multi
                                    # 逆転多峰: p_j ∝ w_j を作り、q_j ∝ (1 - p_j) を再正規化してサンプル
                                    actions_per_cluster = []
                                    logps_per_cluster = []
                                    weights_list = []

                                    for mu_j, w_j in goal_mixture:
                                        c_j = mu_j
                                        c_j_tensor = torch.tensor(
                                            c_j, dtype=torch.float32, device=device
                                        ).unsqueeze(0)
                                        prey_dist_j = prey_policy(s_tensor, c_j_tensor)
                                        a_j, logp_j = select_action_and_log_prob(
                                            prey_dist_j
                                        )
                                        actions_per_cluster.append(a_j)
                                        logps_per_cluster.append(logp_j)
                                        weights_list.append(w_j)

                                    weights_array = np.array(weights_list, dtype=np.float32)
                                    w_sum = float(weights_array.sum())
                                    if w_sum > 0:
                                        p_j = weights_array / w_sum
                                    else:
                                        p_j = np.ones_like(weights_array) / len(weights_array)

                                    if len(p_j) <= 1:
                                        idx = 0
                                    else:
                                        q_raw = 1.0 - p_j
                                        q_sum = float(q_raw.sum())
                                        if q_sum > 0:
                                            q = q_raw / q_sum
                                        else:
                                            # Defensive fallback (shouldn't happen unless NaN/Inf)
                                            q = np.ones_like(q_raw) / len(q_raw)
                                        idx = int(rng.choice(len(goal_mixture), p=q))

                                    a_self = actions_per_cluster[idx]
                                    logp_self = logps_per_cluster[idx]
                                    mu_selected, _ = goal_mixture[idx]
                                    c = mu_selected
                            else:
                                # goal_mixtureが空の場合のフォールバック
                                c = np.zeros(state_dim, dtype=np.float32)
                                c_tensor = torch.tensor(
                                    c, dtype=torch.float32, device=device
                                ).unsqueeze(0)
                                prey_dist = prey_policy(s_tensor, c_tensor)
                                a_self, logp_self = select_action_and_log_prob(
                                    prey_dist
                                )
                        else:
                            # goal_inference_cfgがNoneの場合のフォールバック
                            c = np.zeros(state_dim, dtype=np.float32)
                            c_tensor = torch.tensor(
                                c, dtype=torch.float32, device=device
                            ).unsqueeze(0)
                            prey_dist = prey_policy(s_tensor, c_tensor)
                            a_self, logp_self = select_action_and_log_prob(prey_dist)
                elif mode == "uncond":
                    # Unconditional policy: π(a | s)
                    prey_dist = prey_policy(s_tensor)
                    a_self, logp_self = select_action_and_log_prob(prey_dist)
                    c = None
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                a_self_int = int(a_self.item())
                a_self_logp = float(logp_self.item())

                # Opponent行動（固定された相手方策から取得）
                # 注: 環境ステップ後、観測されたアクションを使用するため、ここで取得したアクションは環境入力用
                opp_dist = opp_policy(s_tensor)
                a_opp, logp_opp = select_action_and_log_prob(opp_dist)  # [1, P]
                a_opp_vec = [int(x) for x in a_opp.view(-1).tolist()]

                # 実環境遷移（新インターフェースは a_opp を返す）
                step_out = env.step(a_self_int, a_opp_vec)
                if isinstance(step_out, tuple) and len(step_out) == 5:
                    s_next, r_self, a_opp_observed, done, info = step_out
                elif isinstance(step_out, tuple) and len(step_out) == 4:
                    s_next, r_self, done, info = step_out
                    # 環境が a_opp を返さない旧実装に対して後方互換
                    a_opp_observed = a_opp_vec
                else:
                    raise ValueError(
                        f"Unexpected env.step output length: {len(step_out)}"
                    )

                if isinstance(info, dict) and "r_opp" in info:
                    r_opp = float(info["r_opp"])
                else:
                    r_opp = -float(r_self)

                # Prey policy用データを記録
                ep_prey_states.append(s)
                ep_prey_actions.append(a_self_int)
                ep_prey_logps.append(a_self_logp)
                ep_prey_rewards.append(float(r_self))
                ep_prey_dones.append(float(done))
                if c is not None:
                    ep_prey_goals.append(c)

                # Buffer用データ: 観測された相手のアクションを使用 <s, a, a^opp, s', r>
                ep_states.append(s)
                ep_a_self.append(a_self_int)
                ep_a_opp.append(a_opp_observed)  # 観測されたアクションを使用
                if mode == "cond":
                    ep_a_opp_hat.append(a_opp_hat_vec)  # 予測 â_t^opp を保存
                ep_s_next.append(s_next)
                ep_rewards.append(float(r_self))
                ep_dones.append(done)
                if c is not None:
                    ep_c.append(c)

                s = s_next
                steps += 1
                ep_ret_prey += float(r_self)
                ep_ret_opp += float(r_opp)

            # 平均クラスタ数の計算（uni/multiモードのみ意味がある）
            avg_num_clusters = (
                float(np.mean(ep_num_clusters)) if ep_num_clusters else 0.0
            )

            # エピソード内 rank別クラスタ要素数平均（欠損は除外）
            # mean_r = sum_r / count_r, count_r==0 の場合は None
            ep_rank_size_mean = []
            for s_sum, s_cnt in zip(ep_rank_size_sum, ep_rank_size_count):
                if s_cnt > 0:
                    ep_rank_size_mean.append(float(s_sum / s_cnt))
                else:
                    ep_rank_size_mean.append(None)

            worker_episodes.append(
                {
                    "opponent_index": i,
                    "mode": mode,
                    # Prey policyデータ
                    "prey": {
                        "states": (
                            np.asarray(ep_prey_states, dtype=np.float32)
                            if ep_prey_states
                            else np.array([], dtype=np.float32).reshape(0, state_dim)
                        ),
                        "actions": np.asarray(ep_prey_actions, dtype=np.int64),
                        "logps": np.asarray(ep_prey_logps, dtype=np.float32),
                        "rewards": np.asarray(ep_prey_rewards, dtype=np.float32),
                        "dones": np.asarray(ep_prey_dones, dtype=np.float32),
                        "goals": (
                            np.asarray(ep_prey_goals, dtype=np.float32)
                            if ep_prey_goals
                            else None
                        ),
                        # condモードのみ: 意思決定時に用いた â_t^opp（予測）
                        "a_opp_hat": (
                            np.asarray(ep_a_opp_hat, dtype=np.int64)
                            if mode == "cond"
                            else None
                        ),
                    },
                    # Buffer用データ
                    "buffer_data": {
                        "states": np.asarray(ep_states, dtype=np.float32),
                        "a_self": np.asarray(ep_a_self, dtype=np.int64),
                        "a_opp": np.asarray(ep_a_opp, dtype=np.int64),
                        "s_next": np.asarray(ep_s_next, dtype=np.float32),
                        "rewards": np.asarray(ep_rewards, dtype=np.float32),
                        "dones": np.asarray(ep_dones, dtype=bool),
                        "c": np.asarray(ep_c, dtype=np.float32) if ep_c else None,
                    },
                    "returns": {
                        "prey": float(ep_ret_prey),
                        "opp": float(ep_ret_opp),
                    },
                    "avg_num_clusters": avg_num_clusters,  # エピソード内の平均クラスタ数
                    # uni/multiモードのみ意味がある: rank別クラスタ要素数平均（欠損は除外）
                    "cluster_size_rank_mean": (
                        ep_rank_size_mean
                        if mode in ["uni", "multi", "reverse_uni", "reverse_multi"]
                        else None
                    ),
                    "cluster_size_rank_count": (
                        ep_rank_size_count
                        if mode in ["uni", "multi", "reverse_uni", "reverse_multi"]
                        else None
                    ),
                }
            )

        data_queue.put(worker_episodes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本学習 (multi-process) for Predator–Prey (TSOM). "
        "複数のモード（cond/uni/multi/reverse_uni/reverse_multi/uncond）でそれぞれ独立に実行する。"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["cond", "uni", "multi", "reverse_uni", "reverse_multi", "uncond"],
        help=(
            "学習モード: "
            "'cond' (action-conditioned), "
            "'uni' (unimodal; choose max-stability cluster), "
            "'multi' (multimodal; sample by stability weights), "
            "'reverse_uni' (unimodal; choose min-stability cluster), "
            "'reverse_multi' (multimodal; sample by (1-p) where p is stability-normalized), "
            "'uncond' (π(a|s))"
        ),
    )
    parser.add_argument("--device", type=str, default="cuda")
    # Match MBOM pretrain_predator_prey_mp defaults and architecture.txt (50,000 episodes)
    # num_iterations * episodes_per_worker * num_workers = total episodes
    # 3125 * 4 * 4 = 50,000 episodes
    parser.add_argument("--num_iterations", type=int, default=3125)
    parser.add_argument("--episodes_per_worker", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--num_opponents",
        type=int,
        default=None,
        help="DEPRECATED: All opponents from training set are now loaded automatically. This argument is ignored.",
    )
    parser.add_argument(
        "--opponent_set_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent / "checkpoints" / "fixed_opponents"
        ),
        help="Directory containing fixed opponent set",
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=None,
        help="DEPRECATED: TSOM in this repo uses goal_dim=state_dim (state-space). This argument is ignored.",
    )
    parser.add_argument("--max_steps_per_episode", type=int, default=200)
    parser.add_argument("--buffer_capacity", type=int, default=5000)
    parser.add_argument("--env_model_batch_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=None,
        help="Directory to save checkpoints. Default: checkpoints/main_training/{mode}/latest",
    )
    parser.add_argument(
        "--base_model_ckpt",
        type=str,
        default=None,
        help="Path to base model checkpoint (for uni/multi mode additional training)",
    )
    parser.add_argument(
        "--warmup_episodes",
        type=int,
        default=None,
        help=(
            "Warmup episodes E_warmup for uni/multi where c=0 is used and GoalInference is skipped. "
            "Default: 45000 for from-scratch uni/multi; 0 when --base_model_ckpt is provided. "
            "Set to 0 to use fixed HDBSCAN GoalInference from the beginning."
        ),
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
        help=(
            "HDBSCAN policy parameter h. We enforce: min_cluster_size = min_samples = h. "
            "If set, overrides --hdbscan_min_cluster_size/--hdbscan_min_samples."
        ),
    )
    parser.add_argument(
        "--worker_queue_timeout_s",
        type=int,
        default=600,
        help="Timeout (seconds) for waiting worker results each iteration. Prevents silent hangs if a worker dies.",
    )
    parser.add_argument(
        "--log_every_episodes",
        type=int,
        default=None,
        help=(
            "Console logging frequency (episodes). "
            "If set, overrides the default schedule (episode 1000, then every 2500). "
            "Example: --log_every_episodes 10"
        ),
    )
    parser.add_argument(
        "--save_goal_clusters",
        action="store_true",
        help=(
            "If set (goal-inference modes only), save clustering summaries (cluster size/stability/mean and "
            "nested structure via HDBSCAN condensed tree if available) "
            "to per-worker files `clusters_calls_w{worker_id}.csv.gz` under the run directory. "
            "Warning: can be large."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Keep logs readable during long runs (sklearn/hdbscan can emit FutureWarnings frequently)
    warnings.simplefilter("ignore", FutureWarning)
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=r".*code base is no longer maintained.*",
    )
    # Default checkpoint directory: under Predator_Prey/checkpoints/... regardless of CWD
    if args.ckpt_dir is None:
        args.ckpt_dir = str(
            Path(__file__).resolve().parent
            / "checkpoints"
            / "main_training"
            / args.mode
            / "latest"
        )

    # Backward-compatibility guard: goal_dim is state_dim; latent_dim is ignored.
    if getattr(args, "latent_dim", None) not in (None, 0):
        print(
            f"[本学習-{args.mode}] WARNING: --latent_dim is deprecated and ignored. "
            f"Using goal_dim=state_dim.",
            flush=True,
        )

    device = torch.device(args.device)

    if args.seed is not None and args.seed >= 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # Reference environment (to get dimensions)
    env_ref = OpenAIMPEPredatorPreyEnv(max_steps=args.max_steps_per_episode)
    state_dim = env_ref.n_state
    prey_action_dim = env_ref.n_action_prey
    opp_action_dim = env_ref.n_action_predator
    n_predators = env_ref.n_predators

    goal_modes = {"uni", "multi", "reverse_uni", "reverse_multi"}

    # Models: モードに応じて1つのprey policyのみを初期化
    # goal_dim = state_dim (target-state is now in state space, not latent space)
    if args.mode == "cond":
        prey_policy = PreyPolicyConditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
        )
        prey_policy_uni = None
        prey_policy_multi = None
    elif args.mode == "uncond":
        prey_policy = PreyPolicyUnconditional(
            state_dim=state_dim,
            action_dim=prey_action_dim,
        )
        prey_policy_cond = None
        prey_policy_uni = None
        prey_policy_multi = None
    elif args.mode in goal_modes:
        prey_policy = PreyPolicy(
            state_dim=state_dim,
            action_dim=prey_action_dim,
            goal_dim=state_dim,
        )
        prey_policy_cond = None
        prey_policy_multi = None
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # Load fixed opponents from the opponent set (load ALL available opponents)
    print(f"[Phase1-MP] Loading fixed opponents from {args.opponent_set_dir}...")
    fixed_opponent_data = load_opponent_set(
        set_type="training",
        opponent_set_dir=args.opponent_set_dir,
        indices=None,  # Load all available opponents from training set
        device="cpu",  # Load to CPU first, will move to device later
    )

    # Use the actual number of loaded opponents (not the --num_opponents argument)
    actual_num_opponents = len(fixed_opponent_data)
    if actual_num_opponents == 0:
        raise ValueError(
            f"No opponents found in {args.opponent_set_dir}/training. "
            f"Please ensure the opponent set has been created."
        )

    # Create opponent policies and load their state_dicts
    opponents: List[OpponentPolicy] = []
    for opp_data in fixed_opponent_data:
        opp_policy = OpponentPolicy(
            state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
        )
        opp_policy.load_state_dict(opp_data["state_dict"])
        opponents.append(opp_policy)

    print(
        f"[Phase1-MP] Loaded {len(opponents)} fixed opponents from training set (they will NOT be updated during training)."
    )

    # Opponent modelとDynamics modelはuni/multiモードのみ必要（Goal推論に使用）
    # アクションモード（cond）では相手行動を直接観測できるため不要
    # すべてのモードで共通モデルを初期化（各モード独立に学習される）
    # opponent model はすべてのモードで初期化・学習
    opp_model = OpponentPolicyModel(
        state_dim=state_dim, action_dim=opp_action_dim, n_predators=n_predators
    )

    # dynamics model と goal_net は goal推論モードのみ初期化・学習（Goal推論に使用）
    if args.mode in goal_modes:
        dynamics = DynamicsModel(
            state_dim=state_dim,
            self_action_dim=prey_action_dim,
            opp_action_dim=opp_action_dim,
            n_predators=n_predators,
        )
        goal_net = GoalInferenceNet(
            state_dim=state_dim,
            opp_action_dim=opp_action_dim,
            goal_dim=state_dim,
            n_predators=n_predators,
        )
    else:  # cond mode
        dynamics = None
        goal_net = None
    # NOTE: AutoEncoder is NOT used (state space is used directly, no latent mapping)

    # Load base model checkpoint if specified (for goal-inference mode additional training)
    if args.base_model_ckpt is not None and args.mode in goal_modes:
        print(f"[Phase1-MP] Loading base model from {args.base_model_ckpt}...")
        base_ckpt = torch.load(args.base_model_ckpt, map_location=device)
        prey_policy.load_state_dict(base_ckpt["prey_policy"])
        opp_model.load_state_dict(base_ckpt["opp_model"])
        if dynamics is not None:
            dynamics.load_state_dict(base_ckpt["dynamics"])
        print(f"[Phase1-MP] Base model loaded successfully.")

    prey_policy.to(device)
    for opp in opponents:
        opp.to(device)
    opp_model.to(device)
    if dynamics is not None:
        dynamics.to(device)
    if goal_net is not None:
        goal_net.to(device)

    # Replay buffer shared across all workers' data
    buffer = ReplayBuffer(capacity=args.buffer_capacity)

    # PPO setup: モードに応じて1つのprey policyのみ
    ppo_cfg = PPOConfig()

    # Value netとPPO trainerの初期化（モードに応じて）
    if args.mode == "cond":
        # Cond policy用のvalue netは (state_dim + opp_action_dim) 次元の入力を想定
        # ただし、実際のvalue netは状態のみを見るのでstate_dim
        prey_value_net = PPOValueNet(state_dim=state_dim).to(device)
        prey_value_opt = torch.optim.Adam(
            prey_value_net.parameters(), lr=ppo_cfg.learning_rate
        )
        prey_ppo = PPOTrainer(
            cfg=ppo_cfg, value_net=prey_value_net, optimizer=prey_value_opt
        )
        prey_policy_opt = torch.optim.Adam(
            prey_policy.parameters(), lr=ppo_cfg.learning_rate
        )
    else:  # uni or multi
        prey_value_net = PPOValueNet(state_dim=state_dim).to(device)
        prey_value_opt = torch.optim.Adam(
            prey_value_net.parameters(), lr=ppo_cfg.learning_rate
        )
        prey_ppo = PPOTrainer(
            cfg=ppo_cfg, value_net=prey_value_net, optimizer=prey_value_opt
        )
        prey_policy_opt = torch.optim.Adam(
            prey_policy.parameters(), lr=ppo_cfg.learning_rate
        )

    # NOTE: Opponents are FIXED and will NOT be updated during training
    # So we don't need PPO trainers or optimizers for them
    # But we still need to pass them to workers, so we keep them as-is

    # Optimizers for opponent model, dynamics, and goal inference network
    # opponent model はすべてのモードで学習
    opp_model_opt = torch.optim.Adam(opp_model.parameters(), lr=1e-3)
    # dynamics model と goal_net は uni/multiモードのみ学習
    if dynamics is not None:
        dynamics_opt = torch.optim.Adam(dynamics.parameters(), lr=1e-3)
    else:
        dynamics_opt = None
    if goal_net is not None:
        goal_net_opt = torch.optim.Adam(goal_net.parameters(), lr=1e-3)
    else:
        goal_net_opt = None

    # Statistics for summaries
    episode_returns_prey: List[float] = []
    episode_returns_opp: List[float] = []
    opp_return_sum = [0.0 for _ in opponents]
    opp_return_count = [0 for _ in opponents]

    opp_loss_sum = 0.0
    opp_loss_count = 0
    opp_acc_correct = 0
    opp_acc_total = 0
    dyn_loss_sum = 0.0
    dyn_loss_count = 0
    goal_net_loss_sum = 0.0
    goal_net_loss_count = 0
    # クラスタ数統計（uni/multiモードのみ使用、アクションモードでは使用しない）
    cluster_count_sum = 0.0
    cluster_count_count = 0

    # Enforce HDBSCAN policy: min_samples = min_cluster_size = h
    if args.hdbscan_h is not None:
        h = int(args.hdbscan_h)
    else:
        h = int(getattr(args, "hdbscan_min_cluster_size", 2))
        if int(getattr(args, "hdbscan_min_samples", h)) != h:
            print(
                f"[Phase1-MP] WARNING: --hdbscan_min_samples is deprecated and ignored. "
                f"Forcing min_samples=min_cluster_size={h}.",
                flush=True,
            )
    args.hdbscan_min_cluster_size = h
    args.hdbscan_min_samples = h

    # Goal inference設定（goal推論モードのみ使用）
    if args.mode in goal_modes:
        goal_inference_cfg = {
            "rollout_depth": 5,  # Default rollout depth
            "num_rollouts": 32,  # Default number of rollouts
            "K_goal_max": 5,  # Maximum number of goal clusters (architecture.txt Algorithm 1)
            "multimodal": (
                args.mode in {"multi", "reverse_uni", "reverse_multi"}
            ),  # uniのみFalse（単一クラスタに切る）。reverseは「選択だけ逆転」なのでmixtureは保持。
            "min_cluster_size": int(args.hdbscan_min_cluster_size),
            "min_samples": int(args.hdbscan_min_samples),
        }
    else:
        goal_inference_cfg = None

    total_episodes_target = (
        args.num_iterations * args.episodes_per_worker * args.num_workers
    )
    start_time = time.time()
    # Logging schedule:
    # - default: align to one iteration worth of episodes (num_workers * episodes_per_worker), e.g. 16
    # - override: --log_every_episodes N
    default_log_every = int(args.num_workers) * int(args.episodes_per_worker)
    if default_log_every <= 0:
        default_log_every = 1
    if args.log_every_episodes is not None and args.log_every_episodes > 0:
        log_every_episodes = int(args.log_every_episodes)
    else:
        log_every_episodes = default_log_every
    next_log_episode = log_every_episodes
    checkpoint_interval = 5000  # Save checkpoint every 5000 episodes
    last_checkpoint_episode = 0
    checkpoint_counter = 0  # Counter for checkpoint numbering

    # E_warmup: goal推論モードの GoalInference 開始タイミング
    # - 追加学習（base_model_ckpt 指定）ではデフォルトで 0
    # - 初期値から 50,000ep で固定 HDBSCAN を使いたい場合も warmup_episodes=0 を指定
    if args.warmup_episodes is not None:
        E_warmup = int(args.warmup_episodes)
    else:
        if args.base_model_ckpt is not None and args.mode in goal_modes:
            E_warmup = 0
        elif args.mode in goal_modes:
            E_warmup = 45000
        else:
            E_warmup = 0

    # 学習曲線用のファイルパス
    base_dir = os.path.dirname(os.path.abspath(args.ckpt_dir))
    os.makedirs(base_dir, exist_ok=True)
    learning_curve_file = os.path.join(base_dir, "learning_curve.csv")

    # --- Save run parameters (hparams) once per run ---
    # (For HDBSCAN sweeps, use distinct --ckpt_dir per (mode, h) so each run has its own base_dir.)
    hparams: Dict[str, Any] = dict(vars(args))
    hparams.update(
        {
            "derived_base_dir": base_dir,
            "derived_total_episodes_target": int(total_episodes_target),
            "derived_E_warmup": int(E_warmup),
            "derived_goal_inference_cfg": goal_inference_cfg,
        }
    )
    write_hparams_txt(base_dir, hparams, filename="hparams.txt")

    # --- Cluster stats (per episode) ---
    # We store:
    #   - avg_num_clusters: step-averaged number of clusters found
    #   - cluster_size_rank_mean_k: per-episode, rank-wise mean cluster size (missing ranks excluded)
    #   - cluster_size_rank_count_k: how many steps contributed to that rank mean
    cluster_stats_path = os.path.join(base_dir, "cluster_stats.csv")
    cluster_stats_rows: List[Dict[str, Any]] = []
    K_goal_max_for_logging = 5
    if goal_inference_cfg is not None:
        K_goal_max_for_logging = int(goal_inference_cfg.get("K_goal_max", 5))

    def _flush_cluster_stats() -> None:
        if not cluster_stats_rows:
            return
        # Rewrite whole file to keep it consistent (and easy to load).
        with open(cluster_stats_path, "w", encoding="utf-8") as f:
            header = ["episode", "avg_num_clusters"]
            for k in range(1, K_goal_max_for_logging + 1):
                header.append(f"cluster_size_rank{k}_mean")
            for k in range(1, K_goal_max_for_logging + 1):
                header.append(f"cluster_size_rank{k}_count")
            f.write(",".join(header) + "\n")

            for row in cluster_stats_rows:
                ep = int(row["episode"])
                avg_nc = float(row.get("avg_num_clusters", 0.0))
                means = row.get("cluster_size_rank_mean", None)
                counts = row.get("cluster_size_rank_count", None)

                # Fill means/counts to fixed length; missing values are left blank (NOT 0).
                mean_cells: List[str] = []
                count_cells: List[str] = []
                for i in range(K_goal_max_for_logging):
                    v = None
                    if isinstance(means, list) and i < len(means):
                        v = means[i]
                    mean_cells.append("" if v is None else f"{float(v):.6f}")

                for i in range(K_goal_max_for_logging):
                    c = None
                    if isinstance(counts, list) and i < len(counts):
                        c = counts[i]
                    count_cells.append("" if c is None else str(int(c)))

                f.write(
                    ",".join([str(ep), f"{avg_nc:.6f}"] + mean_cells + count_cells)
                    + "\n"
                )

    def _flush_learning_artifacts() -> None:
        # Save per-episode CSV + plots (prey returns) for this run.
        # Keep filename stable so repeated calls overwrite with newest.
        if len(episode_returns_prey) == 0:
            return
        write_learning_curve_csv(
            base_dir, episode_returns_prey, window=100, filename="learning_curve.csv"
        )
        save_learning_curve_plots(
            base_dir, episode_returns_prey, window=100, prefix="learning_curve"
        )

    def _calc_eta(episodes_done_now: int) -> str:
        elapsed_time = time.time() - start_time
        if episodes_done_now > 0:
            time_per_episode = elapsed_time / episodes_done_now
            remaining_episodes = total_episodes_target - episodes_done_now
            eta_seconds = time_per_episode * remaining_episodes
            eta_hours = eta_seconds / 3600.0
            eta_minutes = (eta_seconds % 3600) / 60.0
        else:
            eta_hours = 0.0
            eta_minutes = 0.0
        return f"{eta_hours:.1f}h {eta_minutes:.0f}m"

    # NOTE: We intentionally do NOT log per-episode. In this codebase,
    # one training iteration aggregates num_workers * episodes_per_worker episodes (e.g., 16),
    # and we align console logs to that cadence.

    print(
        f"[本学習-{args.mode}] Starting multi-process training on device={device} | "
        f"num_iterations={args.num_iterations}, episodes_per_worker={args.episodes_per_worker}, "
        f"num_workers={args.num_workers}, total_episodes≈{total_episodes_target}",
        flush=True,
    )
    print(
        f"[本学習-{args.mode}] Opponent selection: Random sampling from training set ({len(opponents)} opponents available)",
        flush=True,
    )

    # Multiprocessing setup
    mp.set_start_method("spawn", force=True)
    param_queues: List[mp.Queue] = [
        mp.Queue(maxsize=1) for _ in range(args.num_workers)
    ]
    data_queues: List[mp.Queue] = [mp.Queue(maxsize=1) for _ in range(args.num_workers)]

    workers: List[mp.Process] = []
    for wid in range(args.num_workers):
        p = mp.Process(
            target=rollout_worker, args=(wid, args, param_queues[wid], data_queues[wid])
        )
        p.start()
        workers.append(p)

    episodes_done = 0

    for it in range(1, args.num_iterations + 1):
        # 終了条件チェック: 目標エピソード数に達したらループを終了
        if episodes_done >= total_episodes_target:
            print(
                f"[本学習-{args.mode}] Target episodes ({total_episodes_target}) reached. Stopping training.",
                flush=True,
            )
            break
        # Distribute current parameters to workers (CPU state_dicts)
        prey_sd_cpu = {k: v.cpu() for k, v in prey_policy.state_dict().items()}
        opp_model_sd_cpu = {k: v.cpu() for k, v in opp_model.state_dict().items()}
        dynamics_sd_cpu = (
            {k: v.cpu() for k, v in dynamics.state_dict().items()}
            if dynamics is not None
            else None
        )
        goal_net_sd_cpu = (
            {k: v.cpu() for k, v in goal_net.state_dict().items()}
            if goal_net is not None
            else None
        )
        opp_sds_cpu = [
            {k: v.cpu() for k, v in opp.state_dict().items()} for opp in opponents
        ]

        msg = {
            "cmd": "run",
            "mode": args.mode,
            "prey_policy": prey_sd_cpu,
            "opp_model": opp_model_sd_cpu,
            "dynamics": dynamics_sd_cpu,
            "goal_net": goal_net_sd_cpu,
            "opponents": opp_sds_cpu,
            "episodes_per_worker": args.episodes_per_worker,
            "goal_inference_cfg": goal_inference_cfg,
            "episodes_done": episodes_done,  # 現在のエピソード数をworkerに渡す
            "it": it,
            "E_warmup": E_warmup,  # Warmupエピソード数
        }
        for q in param_queues:
            q.put(msg)

        # Light heartbeat to avoid "infinite loop?" confusion (especially when GoalInference is expensive)
        if it == 1 or it % 10 == 0:
            print(
                f"[本学習-{args.mode}] iter {it}/{args.num_iterations} | episodes_done={episodes_done}/{total_episodes_target}",
                flush=True,
            )

        # Aggregated on-policy data for this iteration (選択されたモードのみ)
        iter_prey_states: List[np.ndarray] = []
        iter_prey_actions: List[int] = []
        iter_prey_logps: List[float] = []
        iter_prey_rewards: List[float] = []
        iter_prey_dones: List[float] = []
        iter_prey_goals: List[np.ndarray] = []  # uni/multiモードで使用
        iter_prey_a_opp_hat: List[np.ndarray] = []  # condモードで使用 (â^opp)

        # Collect data from all workers
        # エピソード情報を保存（環境モデル学習後のログ出力用）
        episodes_for_logging: List[Dict[str, Any]] = []

        for wid in range(args.num_workers):
            try:
                worker_eps = data_queues[wid].get(
                    timeout=int(args.worker_queue_timeout_s)
                )
            except pyqueue.Empty as e:
                # Check worker status and fail fast with actionable error instead of hanging forever.
                dead = [
                    (i, p.exitcode) for i, p in enumerate(workers) if not p.is_alive()
                ]
                if dead:
                    raise RuntimeError(
                        f"[本学習-{args.mode}] Timed out waiting for worker results (wid={wid}). "
                        f"Dead workers detected: {dead}. "
                        f"This usually means a worker crashed—check stderr/log for the worker traceback."
                    ) from e
                raise RuntimeError(
                    f"[本学習-{args.mode}] Timed out waiting for worker results (wid={wid}) after "
                    f"{args.worker_queue_timeout_s}s, but all workers are still alive. "
                    f"GoalInference (HDBSCAN) may be extremely slow; consider reducing num_rollouts/rollout_depth."
                ) from e
            for ep in worker_eps:
                episodes_for_logging.append(ep)  # ログ出力用に保存
                m = int(ep["opponent_index"])
                buffer_data = ep["buffer_data"]
                prey_ep = ep["prey"]

                # Append to global replay buffer for supervised models
                states = buffer_data["states"]
                actions_self = buffer_data["a_self"]
                actions_opp = buffer_data["a_opp"]
                s_next = buffer_data["s_next"]
                rewards = buffer_data["rewards"]
                dones = buffer_data["dones"]
                c_arr = buffer_data["c"]  # uni/multiモードではgoal、condモードではNone

                for t in range(states.shape[0]):
                    s_t = states[t]
                    a_self_t = int(actions_self[t])
                    a_opp_t = actions_opp[t]  # [P] array
                    s_next_t = s_next[t]
                    r_t = float(rewards[t])
                    done_t = bool(dones[t])
                    c_t = c_arr[t] if c_arr is not None else None

                    buffer.add(
                        s=s_t,
                        a_self=np.array([a_self_t], dtype=np.int64),
                        a_opp=np.array(a_opp_t, dtype=np.int64),  # [P] array
                        s_next=s_next_t,
                        r=r_t,
                        done=done_t,
                        c_uni=c_t if args.mode in {"uni", "reverse_uni"} else None,
                        c_multi=c_t if args.mode in {"multi", "reverse_multi"} else None,
                    )

                # Aggregate for PPO (選択されたモードのみ)
                if prey_ep["states"].shape[0] > 0:
                    iter_prey_states.extend(list(prey_ep["states"]))
                    iter_prey_actions.extend(list(prey_ep["actions"]))
                    iter_prey_logps.extend(list(prey_ep["logps"]))
                    iter_prey_rewards.extend(list(prey_ep["rewards"]))
                    iter_prey_dones.extend(list(prey_ep["dones"]))
                    if prey_ep["goals"] is not None:
                        iter_prey_goals.extend(list(prey_ep["goals"]))
                    if args.mode == "cond":
                        # Cond policy は意思決定時の相手行動予測 â^opp を条件とする（観測 a^{opp,obs} は使わない）
                        a_opp_hat_arr = prey_ep.get("a_opp_hat", None)
                        if a_opp_hat_arr is None:
                            raise RuntimeError(
                                "cond mode requires prey['a_opp_hat'] (predicted opponent actions)"
                            )
                        for t_idx in range(a_opp_hat_arr.shape[0]):
                            iter_prey_a_opp_hat.append(
                                a_opp_hat_arr[t_idx]
                            )  # [P] array

                # Episode-level stats
                ep_ret_prey = float(ep["returns"]["prey"])
                ep_ret_opp = float(ep["returns"]["opp"])
                episode_returns_prey.append(ep_ret_prey)
                episode_returns_opp.append(ep_ret_opp)
                opp_return_sum[m] += ep_ret_opp
                opp_return_count[m] += 1

                # クラスタ数統計（goal推論モードのみ）
                if args.mode in goal_modes and "avg_num_clusters" in ep:
                    avg_clusters_ep = float(ep["avg_num_clusters"])
                    cluster_count_sum += avg_clusters_ep
                    cluster_count_count += 1

                # Cluster stats per episode (goal inference only)
                if args.mode in goal_modes:
                    cluster_stats_rows.append(
                        {
                            "episode": int(
                                episodes_done + 1
                            ),  # will be incremented right below
                            "avg_num_clusters": float(ep.get("avg_num_clusters", 0.0)),
                            "cluster_size_rank_mean": ep.get(
                                "cluster_size_rank_mean", None
                            ),
                            "cluster_size_rank_count": ep.get(
                                "cluster_size_rank_count", None
                            ),
                        }
                    )

                # Increment episode counter (this is the global episode index)
                episodes_done += 1

                # No per-episode logging (see note above).

        # NOTE: Opponents are FIXED, so we skip PPO updates for them

        # --- PPO update for this iteration (選択されたモードのみ) ---
        # IMPORTANT:
        # PPOTrainer in this repo computes GAE/returns assuming the batch is in time order
        # (it uses dones[t] / dones[t+1] and values[t+1] as the "next step").
        # Therefore, *randomly subsampling or shuffling individual transitions* breaks the
        # temporal structure and leads to incorrect advantage estimates and degraded learning.
        #
        # To keep training comparable with `train_base_model_shared.py` and to ensure correct
        # PPO updates, we feed the collected transitions in their original order.
        if len(iter_prey_states) > 0:
            sampled_states = iter_prey_states
            sampled_actions = iter_prey_actions
            sampled_logps = iter_prey_logps
            sampled_rewards = iter_prey_rewards
            sampled_dones = iter_prey_dones
            if args.mode == "cond":
                sampled_a_opp_hat = iter_prey_a_opp_hat
            elif args.mode == "uncond":
                pass
            else:  # uni or multi
                sampled_goals = iter_prey_goals

            obs = torch.tensor(
                np.asarray(sampled_states, dtype=np.float32), device=device
            )
            act = torch.tensor(sampled_actions, dtype=torch.long, device=device)
            logp_old = torch.tensor(sampled_logps, dtype=torch.float32, device=device)
            rew = torch.tensor(sampled_rewards, dtype=torch.float32, device=device)
            done = torch.tensor(sampled_dones, dtype=torch.float32, device=device)

            batch = {
                "obs": obs,
                "actions": act,
                "logp_old": logp_old,
                "rewards": rew,
                "dones": done,
            }

            # モードに応じたpolicy wrapper
            if args.mode == "cond":
                # sampled_a_opp_hat は [P] 配列のリストなので、[T, P] の形状にスタック
                a_opp_array = np.stack(sampled_a_opp_hat, axis=0)  # [T, P]
                a_opp_tensor = torch.tensor(
                    a_opp_array, dtype=torch.long, device=device
                )  # [T, P]

                class CondPolicyWrapper(torch.nn.Module):
                    def __init__(self, base_policy, a_opp_tensor):
                        super().__init__()
                        self.base_policy = base_policy
                        self.a_opp_tensor = a_opp_tensor

                    def forward(self, obs):
                        return self.base_policy(obs, self.a_opp_tensor)

                policy_wrapper = CondPolicyWrapper(prey_policy, a_opp_tensor)
            elif args.mode == "uncond":
                # prey_policy is already π(a|s)
                policy_wrapper = prey_policy
            else:  # uni or multi
                goals_tensor = torch.tensor(
                    np.asarray(sampled_goals, dtype=np.float32), device=device
                )

                class GoalPolicyWrapper(torch.nn.Module):
                    def __init__(self, base_policy, goals_tensor):
                        super().__init__()
                        self.base_policy = base_policy
                        self.goals_tensor = goals_tensor

                    def forward(self, obs):
                        return self.base_policy(obs, self.goals_tensor)

                policy_wrapper = GoalPolicyWrapper(prey_policy, goals_tensor)

            prey_ppo.update(policy_wrapper, prey_policy_opt, batch)

        # NOTE: Opponents are FIXED and will NOT be updated during training
        # (Removed PPO update code for opponents)

        # --- Supervised updates for opponent model, dynamics, and goal inference network ---
        # 相手モデル（opp_model）はすべてのモードで学習
        # 環境モデル（dynamics）の学習はuni/multiモードのみ（アクションモードでは不要）
        if len(buffer) >= args.env_model_batch_size:
            s_b, c_b, a_self_b, a_opp_b, s_next_b, r_b, done_b = buffer.sample(
                args.env_model_batch_size
            )

            obs = torch.tensor(s_b, dtype=torch.float32, device=device)
            actions_self = torch.tensor(
                a_self_b, dtype=torch.long, device=device
            ).squeeze(-1)
            actions_opp = torch.tensor(
                a_opp_b, dtype=torch.long, device=device
            )  # [B, P]
            s_next_t = torch.tensor(s_next_b, dtype=torch.float32, device=device)

            # Opponent policy model π_φ^{opp}（すべてのモードで学習）
            dist_opp_model = opp_model(obs)  # logits [B,P,A]
            logits_opp = dist_opp_model.logits.reshape(-1, opp_action_dim)  # [B*P, A]
            tgt_opp = actions_opp.reshape(-1)
            loss_opp = torch.nn.functional.nll_loss(
                torch.nn.functional.log_softmax(logits_opp, dim=-1),
                tgt_opp,
            )
            with torch.no_grad():
                pred_opp = torch.argmax(logits_opp, dim=-1)
                opp_acc_correct += int((pred_opp == tgt_opp).sum().item())
                opp_acc_total += int(tgt_opp.numel())
            opp_model_opt.zero_grad()
            loss_opp.backward()
            opp_model_opt.step()
            opp_loss_sum += float(loss_opp.item())
            opp_loss_count += 1

            # Dynamics model Γ_ζ(s, a_self, a_opp)（uni/multiモードのみ学習）
            # アクションモードではGoal推論を行わないため、dynamics modelは学習しない
            if (
                args.mode in ["uni", "multi"]
                and dynamics is not None
                and dynamics_opt is not None
            ):
                a_self_oh = torch.nn.functional.one_hot(
                    actions_self, num_classes=prey_action_dim
                ).float()
                a_opp_oh = torch.nn.functional.one_hot(
                    actions_opp, num_classes=opp_action_dim
                ).float()  # [B,P,A]
                dyn_out = dynamics(obs, a_self_oh, a_opp_oh)
                loss_dyn = 0.5 * torch.mean((dyn_out.s_next_pred - s_next_t) ** 2)
                dynamics_opt.zero_grad()
                loss_dyn.backward()
                dynamics_opt.step()
                dyn_loss_sum += float(loss_dyn.item())
                dyn_loss_count += 1

            # Goal inference network η_ϑ (uni/multiモードのみ学習)
            if goal_net is not None and goal_net_opt is not None:
                try:
                    states_seq, opp_actions_seq, lengths, targets_c = (
                        buffer.sample_goal_trajectories(
                            batch_size=min(args.env_model_batch_size, len(buffer)),
                            history_len=10,  # Default history length
                        )
                    )

                    states_seq_t = torch.tensor(
                        states_seq, dtype=torch.float32, device=device
                    )
                    opp_actions_seq_t = torch.tensor(
                        opp_actions_seq, dtype=torch.long, device=device
                    )
                    lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
                    targets_c_t = torch.tensor(
                        targets_c, dtype=torch.float32, device=device
                    )

                    # Goal inference networkの予測
                    pred_c = goal_net(states_seq_t, opp_actions_seq_t, lengths_t)

                    # MSE loss
                    loss_goal = torch.mean((pred_c - targets_c_t) ** 2)
                    goal_net_opt.zero_grad()
                    loss_goal.backward()
                    goal_net_opt.step()
                    goal_net_loss_sum += float(loss_goal.item())
                    goal_net_loss_count += 1
                except (RuntimeError, ValueError) as e:
                    # Goal trajectory dataが不足している場合はスキップ
                    pass

            # NOTE: AutoEncoder is NOT used (state space is used directly)

        # Logging summary: log every N episodes (default: one-iteration cadence).
        if episodes_done >= next_log_episode:
            if episode_returns_prey and len(episode_returns_prey) >= 100:
                # 直近100エピソードの平均報酬を計算
                recent_100_prey = episode_returns_prey[-100:]
                recent_100_opp = episode_returns_opp[-100:]

                avg_reward_prey_100 = float(np.mean(recent_100_prey))
                avg_reward_opp_100 = float(np.mean(recent_100_opp))
            else:
                # 100エピソード未満の場合は全エピソードの平均
                if episode_returns_prey:
                    avg_reward_prey_100 = float(np.mean(episode_returns_prey))
                    avg_reward_opp_100 = float(np.mean(episode_returns_opp))
                else:
                    avg_reward_prey_100 = 0.0
                    avg_reward_opp_100 = 0.0

            # Note: dyn_loss is defined as 0.5 * MSE in the supervised update, so convert back to MSE for logging.
            opp_nll_avg = (
                (opp_loss_sum / max(1, opp_loss_count)) if opp_loss_count > 0 else 0.0
            )
            dyn_mse_half = (
                (dyn_loss_sum / max(1, dyn_loss_count)) if dyn_loss_count > 0 else 0.0
            )
            dyn_mse = 2.0 * float(dyn_mse_half)
            opp_acc = (
                (opp_acc_correct / max(1, opp_acc_total)) if opp_acc_total > 0 else 0.0
            )
            goal_mse_avg = (
                (goal_net_loss_sum / max(1, goal_net_loss_count))
                if goal_net_loss_count > 0
                else 0.0
            )
            last_ep_ret = (
                float(episode_returns_prey[-1]) if episode_returns_prey else 0.0
            )
            buffer_len = int(len(buffer))
            avg_clusters_interval = (
                float(cluster_count_sum / max(1, cluster_count_count))
                if cluster_count_count > 0
                else 0.0
            )

            # Progress and time estimation
            progress_pct = (
                100.0 * episodes_done / total_episodes_target
                if total_episodes_target > 0
                else 0.0
            )
            elapsed_time = time.time() - start_time
            if episodes_done > 0:
                time_per_episode = elapsed_time / episodes_done
                remaining_episodes = total_episodes_target - episodes_done
                eta_seconds = time_per_episode * remaining_episodes
                eta_hours = eta_seconds / 3600.0
                eta_minutes = (eta_seconds % 3600) / 60.0
            else:
                eta_hours = 0.0
                eta_minutes = 0.0

            # ログ出力: Prey/Predatorの100エピソード平均報酬と残り時間
            print(
                f"[本学習-{args.mode}] Episode {episodes_done}/{total_episodes_target} ({progress_pct:.1f}%) | "
                f"Last ep: {last_ep_ret:.3f} | "
                f"Prey (100ep avg): {avg_reward_prey_100:.3f} | "
                f"Predator (100ep avg): {avg_reward_opp_100:.3f} | "
                f"OppModel acc: {opp_acc*100:.1f}% | "
                f"OppModel NLL: {opp_nll_avg:.4f} | Dyn MSE: {dyn_mse:.4f} | "
                f"GoalNet MSE: {goal_mse_avg:.4f} | "
                f"Avg clusters: {avg_clusters_interval:.2f} | "
                f"Buffer: {buffer_len} | "
                f"ETA: {eta_hours:.1f}h {eta_minutes:.0f}m",
                flush=True,
            )
            # Reset interval stats
            opp_loss_sum = 0.0
            opp_loss_count = 0
            opp_acc_correct = 0
            opp_acc_total = 0
            dyn_loss_sum = 0.0
            dyn_loss_count = 0
            goal_net_loss_sum = 0.0
            goal_net_loss_count = 0
            cluster_count_sum = 0.0
            cluster_count_count = 0

            # Schedule next log
            next_log_episode += log_every_episodes

        # Save checkpoint every 5000 episodes
        if episodes_done - last_checkpoint_episode >= checkpoint_interval:
            checkpoint_counter += 1
            checkpoint_episode = checkpoint_interval * checkpoint_counter

            # Save checkpoint
            ckpt_dir_interval = os.path.join(
                os.path.dirname(os.path.abspath(args.ckpt_dir)),
                f"ep{checkpoint_episode}",
            )
            os.makedirs(ckpt_dir_interval, exist_ok=True)

            # チェックポイントデータの構築
            ckpt_interval = {
                "prey_policy": prey_policy.state_dict(),
                "mode": args.mode,
                "opp_model": opp_model.state_dict(),
            }
            if dynamics is not None:
                ckpt_interval["dynamics"] = dynamics.state_dict()
            if goal_net is not None:
                ckpt_interval["goal_net"] = goal_net.state_dict()

            ckpt_interval["config"] = {
                "state_dim": state_dim,
                "prey_action_dim": prey_action_dim,
                "opp_action_dim": opp_action_dim,
                "n_predators": n_predators,
                # NOTE: goal is in state space. Keep latent_dim for backward compatibility.
                "goal_dim": state_dim,
                "latent_dim": state_dim,
                "num_opponents": len(opponents),
                "opponent_set_dir": args.opponent_set_dir,
                "num_iterations": args.num_iterations,
                "num_workers": args.num_workers,
                "episodes_per_worker": args.episodes_per_worker,
                "num_episodes": checkpoint_episode,
                "max_steps_per_episode": args.max_steps_per_episode,
                "buffer_capacity": args.buffer_capacity,
                "env_model_batch_size": args.env_model_batch_size,
                "batch_size": args.batch_size,
                "ppo_learning_rate": ppo_cfg.learning_rate,
                "ppo_gamma": ppo_cfg.gamma,
                "ppo_clip_ratio": ppo_cfg.clip_ratio,
                "ppo_train_iters": ppo_cfg.train_iters,
                "device": args.device,
                "seed": args.seed,
            }

            # チェックポイントファイルを保存
            ckpt_path_interval = os.path.join(ckpt_dir_interval, "models.pt")
            torch.save(ckpt_interval, ckpt_path_interval)

            # Save buffer size
            with open(
                os.path.join(ckpt_dir_interval, "buffer_size.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(f"{len(buffer)}\n")

            print(
                f"[本学習-{args.mode}] Checkpoint saved at episode {checkpoint_episode}: {ckpt_dir_interval}",
                flush=True,
            )

            # Also flush learning artifacts at checkpoint (so sweeps can be monitored mid-run)
            _flush_learning_artifacts()
            _flush_cluster_stats()

            # 学習曲線は毎エピソードで記録されているため、チェックポイント保存時には記録不要
            last_checkpoint_episode = episodes_done

    # Tell workers to exit
    for q in param_queues:
        q.put({"cmd": "exit"})
    for p in workers:
        p.join()

    # --- Training summary ---
    if episode_returns_prey:
        avg_prey = float(np.mean(episode_returns_prey))
        last_n = min(50, len(episode_returns_prey))
        avg_prey_last = float(np.mean(episode_returns_prey[-last_n:]))
        print(
            f"[本学習-{args.mode}/Summary] Prey return: avg={avg_prey:.3f}, "
            f"last{last_n}_avg={avg_prey_last:.3f}",
            flush=True,
        )

    for idx in range(len(opponents)):
        if opp_return_count[idx] > 0:
            avg_ri = opp_return_sum[idx] / opp_return_count[idx]
            print(
                f"[本学習-{args.mode}/Summary] Opponent {idx}: "
                f"episodes={opp_return_count[idx]}, avg_return={avg_ri:.3f}",
                flush=True,
            )
        else:
            print(
                f"[本学習-{args.mode}/Summary] Opponent {idx}: episodes=0 (not sampled)",
                flush=True,
            )

    if opp_loss_count > 0:
        print(
            f"[本学習-{args.mode}/Summary] Opponent model NLL: "
            f"avg_loss={opp_loss_sum / max(1, opp_loss_count):.4f} "
            f"(updates={opp_loss_count})",
            flush=True,
        )
    if dyn_loss_count > 0:
        print(
            f"[本学習-{args.mode}/Summary] Dynamics model MSE: "
            f"avg_loss={dyn_loss_sum / max(1, dyn_loss_count):.4f} "
            f"(updates={dyn_loss_count})",
            flush=True,
        )
    if goal_net_loss_count > 0:
        print(
            f"[本学習-{args.mode}/Summary] Goal inference network MSE: "
            f"avg_loss={goal_net_loss_sum / max(1, goal_net_loss_count):.4f} "
            f"(updates={goal_net_loss_count})",
            flush=True,
        )

    # --- Save final checkpoint ---
    final_episode = episodes_done
    base_dir = os.path.dirname(os.path.abspath(args.ckpt_dir))

    # 学習曲線は毎エピソードで記録されているため、最終エピソードも既に記録済み

    # Save final checkpoint (always save, even if already saved at interval)
    if final_episode > 0:
        ckpt_dir_final = os.path.join(base_dir, f"ep{final_episode}")
        os.makedirs(ckpt_dir_final, exist_ok=True)

        # 最終チェックポイントデータの構築
        ckpt_final = {
            "prey_policy": prey_policy.state_dict(),
            "mode": args.mode,
            "opp_model": opp_model.state_dict(),
        }
        if dynamics is not None:
            ckpt_final["dynamics"] = dynamics.state_dict()
        if goal_net is not None:
            ckpt_final["goal_net"] = goal_net.state_dict()

        ckpt_final["config"] = {
            "state_dim": state_dim,
            "prey_action_dim": prey_action_dim,
            "opp_action_dim": opp_action_dim,
            "n_predators": n_predators,
            # NOTE: goal is in state space. Keep latent_dim for backward compatibility.
            "goal_dim": state_dim,
            "latent_dim": state_dim,
            "num_opponents": len(opponents),
            "opponent_set_dir": args.opponent_set_dir,
            "num_iterations": args.num_iterations,
            "num_workers": args.num_workers,
            "episodes_per_worker": args.episodes_per_worker,
            "num_episodes": final_episode,
            "max_steps_per_episode": args.max_steps_per_episode,
            "buffer_capacity": args.buffer_capacity,
            "env_model_batch_size": args.env_model_batch_size,
            "batch_size": args.batch_size,
            "ppo_learning_rate": ppo_cfg.learning_rate,
            "ppo_gamma": ppo_cfg.gamma,
            "ppo_clip_ratio": ppo_cfg.clip_ratio,
            "ppo_train_iters": ppo_cfg.train_iters,
            "device": args.device,
            "seed": args.seed,
        }

        # 最終チェックポイントファイルを保存
        ckpt_path_final = os.path.join(ckpt_dir_final, "models.pt")
        torch.save(ckpt_final, ckpt_path_final)

        # Save buffer size
        with open(
            os.path.join(ckpt_dir_final, "buffer_size.txt"), "w", encoding="utf-8"
        ) as f:
            f.write(f"{len(buffer)}\n")

        print(
            f"[本学習-{args.mode}] Final checkpoint saved at episode {final_episode}: {ckpt_dir_final}",
            flush=True,
        )

    # --- Save learning artifacts (final) ---
    _flush_learning_artifacts()
    _flush_cluster_stats()

    # Summary: List all saved checkpoints
    saved_checkpoints = []
    for ep in range(
        checkpoint_interval, final_episode + checkpoint_interval, checkpoint_interval
    ):
        if ep <= final_episode:
            saved_checkpoints.append(f"ep{ep}")
    if final_episode % checkpoint_interval != 0:
        saved_checkpoints.append(f"ep{final_episode}")

    print(
        f"[本学習-{args.mode}] Training finished. "
        f"Saved {len(saved_checkpoints)} checkpoints: {', '.join(saved_checkpoints)}",
        flush=True,
    )
    print(
        f"[本学習-{args.mode}] Checkpoint directory: {base_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
