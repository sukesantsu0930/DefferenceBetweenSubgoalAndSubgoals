# RUN_COMMANDS.md
TSOM 実行フローとコマンド集（**現行実装準拠**・`python3` 前提）。

## 実行場所（重要）
以降のコマンドは **`/workspace/Predator_Prey`** で実行する前提です。

```bash
cd /workspace/Predator_Prey
```

## 重要な設計（現行）
- **HDBSCAN**: `min_cluster_size = min_samples = h` を強制し、`h ∈ {2..10}` をスイープ
- **クラスタ重み**: **`w = stability(c)` を正式採用**（サイズ補正なし）
- **クラスタ保存（任意）**: uni/multi で `--save_goal_clusters` を付けると、各 GoalInference 呼び出しごとに
  - クラスタサイズ / stability / 平均 μ
  - ネスト構造（HDBSCAN condensed tree が取れる場合）
  を **per-worker の `clusters_calls_w{worker_id}.csv.gz`** に追記保存する（要素は保存しない）。
- **総エピソード数**: `num_iterations * episodes_per_worker * num_workers`
  - 50,000 の例: `3125 * 4 * 4 = 50,000`
  - 5,000 近傍例: `313 * 4 * 4 = 5,008`

---

## 0) 固定 Opponent Set 作成（必須）
出力: `checkpoints/pretraining/fixed_opponents/{training,validation,test}` と `checkpoints/pretraining/simple_ppo_prey/{training,validation,test}`

```bash
python3 create_fixed_opponent_set.py --device cuda
```

---

## 1) まず回す3本（50,000 ep）
ここまでを一区切りとして回す想定：
- base（c=0）: `train_base_model_shared.py`
- uncond（π(a|s)）: `train_phase1_mp.py --mode uncond`
- cond（アクションモード）: `train_phase1_mp.py --mode cond`

### 1.1 base(c=0) を 50,000 ep
途中チェックポイントとして `ep35000/`, `ep40000/`, `ep45000/` が分岐基点になる。

```bash
mkdir -p checkpoints/main_training/base_shared_50k

python3 train_base_model_shared.py \
  --device cuda \
  --num_workers 4 \
  --episodes_per_worker 4 \
  --num_iterations 3125 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/base_shared_50k/latest \
  --log_every_episodes 16 \
  2>&1 | tee checkpoints/main_training/base_shared_50k/run.log
```

### 1.2 uncond（π(a|s)）を 50,000 ep

```bash
mkdir -p checkpoints/main_training/uncond_50k

python3 train_phase1_mp.py \
  --mode uncond \
  --device cuda \
  --num_workers 4 \
  --episodes_per_worker 4 \
  --num_iterations 3125 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/uncond_50k/latest \
  --log_every_episodes 16 \
  2>&1 | tee checkpoints/main_training/uncond_50k/run.log
```

### 1.3 cond（アクションモード）を 50,000 ep

```bash
mkdir -p checkpoints/main_training/cond_50k

python3 train_phase1_mp.py \
  --mode cond \
  --device cuda \
  --num_workers 4 \
  --episodes_per_worker 4 \
  --num_iterations 3125 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/cond_50k/latest \
  --log_every_episodes 16 \
  2>&1 | tee checkpoints/main_training/cond_50k/run.log
```

---

## 2) 分岐追加学習（base から 5,000 ep）: uni / multi
base の分岐点（warmup長）を 3パターンで実験（**合計が 50,000 になるように追加学習長を調整**）：
- `45,000 + 5,000`
- `40,000 + 10,000`（余力があれば）
- `35,000 + 15,000`（余力があれば）

追加学習run中は `--warmup_episodes 0`（最初からGoalInference）で実行。

### 2.1 HDBSCAN sweep（h=2..10）をまとめて実行（推奨）
`run_additional_sweep.py` が 9 run（h=2..10）を自動で回す。

#### (A) 45,000 + 5,000

```bash
python3 run_additional_sweep.py \
  --mode uni \
  --base_model_ckpt checkpoints/main_training/base_shared_50k \
  --base_episode 45000 \
  --total_episodes 5000 \
  --device cuda \
  --save_goal_clusters

python3 run_additional_sweep.py \
  --mode multi \
  --base_model_ckpt checkpoints/main_training/base_shared_50k \
  --base_episode 45000 \
  --total_episodes 5000 \
  --device cuda \
  --save_goal_clusters
```

#### (B) 40,000 + 10,000（余力があれば）

```bash
python3 run_additional_sweep.py \
  --mode uni \
  --base_model_ckpt checkpoints/main_training/base_shared_50k \
  --base_episode 40000 \
  --total_episodes 10000 \
  --device cuda \
  --save_goal_clusters

python3 run_additional_sweep.py \
  --mode multi \
  --base_model_ckpt checkpoints/main_training/base_shared_50k \
  --base_episode 40000 \
  --total_episodes 10000 \
  --device cuda \
  --save_goal_clusters
```

#### (C) 35,000 + 15,000（余力があれば）

```bash
python3 run_additional_sweep.py \
  --mode uni \
  --base_model_ckpt checkpoints/main_training/base_shared_50k \
  --base_episode 35000 \
  --total_episodes 15000 \
  --device cuda \
  --save_goal_clusters

python3 run_additional_sweep.py \
  --mode multi \
  --base_model_ckpt checkpoints/main_training/base_shared_50k \
  --base_episode 35000 \
  --total_episodes 15000 \
  --device cuda \
  --save_goal_clusters
```

---

## 3) HDBSCAN デバッグ（任意）
固定 base ckpt を使って「1エピソードだけ」クラスタ数やサイズを確認する。
`min_samples` は無視され、`h` が使われる。

```bash
python3 tune_hdbscan_params.py \
  --base_model_ckpt checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --device cuda \
  --hdbscan_h 5 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --K_goal_max 5 \
  --multimodal
```

---

## 4) 評価（checkpoint の return 統計）
各 checkpoint（`models.pt`）を直接評価する。

```bash
python3 eval_tsom_returns.py \
  --ckpt checkpoints/main_training/cond_50k/ep50000/models.pt \
  --device cuda \
  --num_eval_episodes 200 \
  --max_steps_per_episode 200
```

モードを強制したい場合（例：uncond）:

```bash
python3 eval_tsom_returns.py \
  --ckpt checkpoints/main_training/uncond_50k/ep50000/models.pt \
  --mode_override uncond \
  --device cuda \
  --num_eval_episodes 200 \
  --max_steps_per_episode 200
```

---

## 5) ロールアウト可視化（分析フェーズ・最終版）
各方策（ウォームアップ後方策 / uni / multi）について、**1エピソード（200ステップ）**を実行し、各ステップ \(t\) で **深さ \(d\)** のゴール推論ロールアウトを **\(K\) 本**生成して可視化する。

- 出力（フレームPNG）: `rollout_viz_outputs/<run_name>/{warmup,uni,multi}/png/frame_XXXX.png`
- 出力（動画）: `rollout_viz_outputs/<run_name>/{warmup,uni,multi}/episode.mp4`
  - `ffmpeg` が無い環境では `episode.sh`（同等の ffmpeg コマンド）を出力する
- 出力（報酬ログ）: `rollout_viz_outputs/<run_name>/{warmup,uni,multi}/episode_rewards.txt`
- 描画内容（各フレーム）:
  - 実軌跡（全エージェント）: \(t \rightarrow t+d\)
  - ロールアウト代表 8 経路（全エージェント）: 低 α で重ね描画
  - クラスタが存在する場合: **各クラスタの平均 μ（状態ベクトル）を座標に変換して点描画**

### 5.1 例（45,000 + 5,000 で選んだ h を使う）
例として、`h=5` の追加学習 checkpoint を使う（適宜置き換え）。

```bash
python3 visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --ckpt_multi checkpoints/main_training/multi_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --device cuda \
  --max_steps 200 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --representative_rollouts 8 \
  --K_goal_max 5 \
  --hdbscan_h 5 \
  --opponent_set test \
  --run_name viz_h5
```

### 5.2 対戦相手を変更する手順（重要）
`visualize_rollouts.py` は固定 opponent set（`checkpoints/fixed_opponents/{training,test}`）から相手方策を選ぶ。
相手を変えるには以下：

- **set を切り替える**: `--opponent_set training`（学習相手） / `--opponent_set test`（評価相手）
- **相手を固定する（おすすめ）**: `--opponent_index N` を指定すると、**warmup/uni/multi の3方策すべてで同じ相手**（index=N）と対戦する
- **ランダムに相手を変える**: `--opponent_index` を付けない場合は乱数で相手が選ばれる（`--seed` を変えると選択も変わる）

例（training set の相手で、index=0 を固定）:

```bash
python3 visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --ckpt_multi checkpoints/main_training/multi_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --device cuda \
  --opponent_set training \
  --opponent_index 0 \
  --run_name viz_h5_training_opp0
```

### 5.3 再現性（同じ相手で揃えて比較）
同じ opponent を固定して 3 方策を比較したい場合（= `--opponent_index` を指定）:

```bash
python3 visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --ckpt_multi checkpoints/main_training/multi_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --device cuda \
  --opponent_set test \
  --opponent_index 0 \
  --run_name viz_h5_opp0
```

### 5.4 動画オプション
デフォルトで `episode.mp4` を作る。動画を作らない場合:

```bash
python3 visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --ckpt_multi checkpoints/main_training/multi_sweep_h2_10_from_ep45000/h5/ep5000/models.pt \
  --device cuda \
  --no_video \
  --run_name viz_h5_no_video
```

---

## 6) Pretraining の可視化（実軌跡のみ）
simple PPO prey（π(a|s)） vs fixed opponents（RPG Predator）を **実軌跡のみ**で可視化する（ロールアウト/クラスタリングなし）。

出力: `Predator_Prey/pretraining_viz_outputs/<run_name>/`

```bash
python3 visualize_pretraining_match.py \
  --prey_ckpt checkpoints/pretraining/simple_ppo_prey/test/seed8_final.pt \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --opponent_set test \
  --opponent_index 0 \
  --device cuda \
  --max_steps 200 \
  --trail_length 50 \
  --run_name pretrain_viz_test_opp0
```

