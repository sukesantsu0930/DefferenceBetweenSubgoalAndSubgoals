# RUM_COMMANDS.md
TSOM 実行フローとコマンド集（`python3` 前提）。

## 実行場所（重要）
以降のコマンドは **`/workspace/Predator_Prey`** で実行する前提です。

```bash
cd /workspace/Predator_Prey
```

## エピソード数メモ
- 総エピソード数 = `num_iterations * episodes_per_worker * num_workers`
- 50,000 例: `3125 * 4 * 4 = 50,000`
- 45,000 近傍例: `2813 * 4 * 4 = 45,008`
- 5,000 近傍例: `313 * 4 * 4 = 5,008`

---

## 1) opponent 学習（固定 Opponent Set 作成）
出力: `checkpoints/fixed_opponents/{training,validation,test}`

```bash
python3 create_fixed_opponent_set.py --device cuda
```

---

## 2) ベースモデル学習（共通 π_base：45,000ep / c=0）
単峰/多峰の共通初期値になるベースモデル（GoalInferenceなし）。

```bash
python3 train_base_model_shared.py \
  --device cuda \
  --num_iterations 2813 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --max_steps_per_episode 200 \
  --opponent_set_dir checkpoints/fixed_opponents
```

出力（デフォルト）:
- `checkpoints/main_training/base_shared/`

---

## 3) HDBSCAN のパラメータ模索（学習停止・固定 ckpt でデバッグ）
π_base（固定チェックポイント）を使って、ロールアウトベース推論を毎ステップ実行して目視・ログで調整。

```bash
python3 tune_hdbscan_params.py \
  --base_model_ckpt checkpoints/main_training/base_shared/ep45008/models.pt \
  --device cuda \
  --max_steps_per_episode 200 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --hdbscan_min_cluster_size 5 \
  --hdbscan_min_samples 2 \
  --K_goal_max 5 \
  --multimodal
```

---

## 4) 残り 5,000 エピソードの再学習（単峰：45,000+5,000 / 多峰：45,000+5,000）
確定した HDBSCAN パラメータで、π_base を初期値として追加学習（GoalInferenceあり）。

### 4.1 単峰（45,000+5,000）

```bash
python3 train_phase1_mp.py \
  --mode uni \
  --device cuda \
  --num_iterations 313 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --max_steps_per_episode 200 \
  --base_model_ckpt checkpoints/main_training/base_shared/ep45008/models.pt \
  --hdbscan_min_cluster_size 5 \
  --hdbscan_min_samples 2 \
  --ckpt_dir checkpoints/main_training/uni_45000plus5000/latest \
  --log_every_episodes 10
```

### 4.2 多峰（45,000+5,000）

```bash
python3 train_phase1_mp.py \
  --mode multi \
  --device cuda \
  --num_iterations 313 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --max_steps_per_episode 200 \
  --base_model_ckpt checkpoints/main_training/base_shared/ep45008/models.pt \
  --hdbscan_min_cluster_size 5 \
  --hdbscan_min_samples 2 \
  --ckpt_dir checkpoints/main_training/multi_45000plus5000/latest \
  --log_every_episodes 10
```

---

## 5) アクションモードの学習（cond：50,000）
予測 â^opp を条件に学習（GoalInferenceなし）。

```bash
python3 train_phase1_mp.py \
  --mode cond \
  --device cuda \
  --num_iterations 3125 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --max_steps_per_episode 200 \
  --ckpt_dir checkpoints/main_training/cond/latest
```

---

## 6) （追加）固定 HDBSCAN で初期値から 50,000 エピソード学習（単峰/多峰）
HDBSCAN パラメータ確定後、**初期値から** GoalInference を最初から有効にして 50,000 エピソード学習。  
`--warmup_episodes 0` で「最初からGI」を指定します。

### 6.1 単峰（50,000）

```bash
python3 train_phase1_mp.py \
  --mode uni \
  --device cuda \
  --num_iterations 3125 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --max_steps_per_episode 200 \
  --warmup_episodes 0 \
  --hdbscan_min_cluster_size 5 \
  --hdbscan_min_samples 2 \
  --ckpt_dir checkpoints/main_training/uni_50000/latest
```

### 6.2 多峰（50,000）

```bash
python3 train_phase1_mp.py \
  --mode multi \
  --device cuda \
  --num_iterations 3125 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --max_steps_per_episode 200 \
  --warmup_episodes 0 \
  --hdbscan_min_cluster_size 5 \
  --hdbscan_min_samples 2 \
  --ckpt_dir checkpoints/main_training/multi_50000/latest
```

---

## 評価（現行 TSOM checkpoint）
各 checkpoint（`models.pt`）を直接評価します。

```bash
python3 eval_tsom_returns.py \
  --ckpt checkpoints/main_training/cond/ep50000/models.pt \
  --device cuda \
  --num_eval_episodes 200 \
  --max_steps_per_episode 200
```


