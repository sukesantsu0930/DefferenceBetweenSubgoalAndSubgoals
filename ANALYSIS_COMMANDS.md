# ANALYSIS_COMMANDS.md

## Pretraining visualization (PPO prey vs fixed opponents)

Pretraining で学習した **PPO prey** を、固定 opponent（`checkpoints/pretraining/fixed_opponents`）と戦わせた **実軌跡（real trajectory）** を可視化します。

Run from repo root or `Predator_Prey/`.

### Basic usage

```bash
cd Predator_Prey
python visualize_pretraining_match.py \
  --prey_ckpt auto \
  --opponent_set test \
  --seed 0 \
  --device cpu
```

### Useful options

- **opponent を固定したい**: `--opponent_index 0`（未指定の場合は `--seed` でランダムに決まる）
- **最大ステップ数**: `--max_steps 200`
- **軌跡を直近 N ステップだけ描く**: `--trail_length 50`（`<=0` で全履歴）
- **出力先の名前**: `--run_name pretrain_viz_test_opp0`（未指定なら timestamp）
- **動画を作らない**: `--no_video`
- **出力ディレクトリを指定**: `--output_dir /path/to/outdir`（その配下に `run_name/` が作られる）

### Output

結果は `Predator_Prey/pretraining_viz_outputs/<run_name>/` に保存されます：

- `png/frame_XXXX.png`: 各ステップのフレーム
- `episode_rewards.txt`: 1エピソードの報酬（step ごと）
- `episode.mp4`: エピソード動画（`--no_video` のときは作られない）

## Experiments (analysis.txt)

Run from repo root or `Predator_Prey/`.

### Run A+B (h=2..9)

```bash
cd Predator_Prey
DEVICE=cpu NUM_SCENARIOS=1000 bash run_analysis_h2_9.sh
```

### Run A only (h=2..9)

```bash
cd Predator_Prey
DEVICE=cpu NUM_SCENARIOS=1000 bash run_experiment_A_h2_9.sh
```

### Run B only (h=2..9)

```bash
cd Predator_Prey
DEVICE=cpu NUM_SCENARIOS=1000 bash run_experiment_B_h2_9.sh
```

### Run C (base/uncond/cond comparison)

Experiment C: base_shared_50k, cond_50k, uncond_50kを同じシナリオで性能比較します。
クラスタリングやロールアウトがないため、A/Bと比較して高速に実行できます。

```bash
cd Predator_Prey
DEVICE=cuda NUM_SCENARIOS=1000 bash run_experiment_C.sh
```

**デフォルトチェックポイント**:
- `CKPT_BASE=checkpoints/main_training/base_shared_50k/ep50000/models.pt`
- `CKPT_UNCOND=checkpoints/main_training/uncond_50k/ep50000/models.pt`
- `CKPT_COND=checkpoints/main_training/cond_50k/ep50000/models.pt`

**カスタムチェックポイントを指定する場合**:

```bash
cd Predator_Prey
DEVICE=cuda \
CKPT_BASE=checkpoints/main_training/base_shared_50k/ep45000/models.pt \
CKPT_UNCOND=checkpoints/main_training/uncond_50k/ep45000/models.pt \
CKPT_COND=checkpoints/main_training/cond_50k/ep45000/models.pt \
NUM_SCENARIOS=1000 \
bash run_experiment_C.sh
```

**出力**:
- `experiments_outputs/expC_<timestamp>/episodes.csv`: 各エピソードの結果
- `experiments_outputs/expC_<timestamp>/summary.json`: 集計結果（base/uncond/condの比較）

## Visualization

### Visualize scenarios from Experiment results

Experiment A/Bの結果から、特定のシナリオを視覚化できます。

**重要**: `scenario_id`だけではエピソードが一意に定まりません。エピソードの再現には以下の4つの値が必要です：
- `scenario_id`: シナリオの連番（0から始まる）
- `opponent_index`: 使用するopponent policyのインデックス
- `env_seed`: 環境の初期化用シード
- `self_seed`: Preyエージェントの行動選択用シード

#### Method 1: to_visualize.jsonから読み込む（推奨）

Experiment A/Bの出力ディレクトリにある`to_visualize.json`を使用します。このファイルには、視覚化に推奨されるシナリオの完全な情報が含まれています。

**Experiment A の例（h=4）**: Experiment A は `OUT_ROOT/A_h{h}/to_visualize.json` に出力されます。

```bash
cd Predator_Prey
python visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_multi checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --uni_mode uni \
  --multi_mode multi \
  --to_visualize_json experiments_outputs/expA_h2_9_YYYYMMDD_HHMMSS/A_h4/to_visualize.json \
  --opponent_set test \
  --hdbscan_h 4 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --K_goal_max 5
```

**Experiment B の例（h=4）**: Experiment B は集約ファイル `OUT_DIR/to_visualize.json` に加えて、A と同様に `OUT_DIR/B_h{h}/to_visualize.json` が生成されます（推奨シナリオが h ごとに分割済み）。

```bash
cd Predator_Prey
python visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_h4/ep5000/models.pt \
  --ckpt_multi checkpoints/main_training/multi_h4/ep5000/models.pt \
  --to_visualize_json experiments_outputs/expB_h2_9_YYYYMMDD_HHMMSS/B_h4/to_visualize.json \
  --opponent_set test \
  --hdbscan_h 4 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --K_goal_max 5
```

#### Method 2: 個別にシナリオ情報を指定

`episodes.csv`から必要な情報を取得して、個別に指定します。

**Experiment A の例（h=4）**: `experiments_outputs/expA_h2_9_.../A_h4/episodes.csv` から4つの値を拾って指定します。

```bash
cd Predator_Prey
python visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_multi checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --uni_mode uni \
  --multi_mode multi \
  --scenario_id 42 \
  --opponent_index 0 \
  --env_seed 12345 \
  --self_seed 67890 \
  --opponent_set test \
  --hdbscan_h 4 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --K_goal_max 5
```

**Experiment B の例（h=4）**: `experiments_outputs/expB_h2_9_.../episodes.csv` の `h=4` かつ `mode=uni`（または `mode=multi`）の行から4つの値を拾って指定します。

```bash
cd Predator_Prey
python visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_h4/ep5000/models.pt \
  --ckpt_multi checkpoints/main_training/multi_h4/ep5000/models.pt \
  --scenario_id 42 \
  --opponent_index 0 \
  --env_seed 12345 \
  --self_seed 67890 \
  --opponent_set test \
  --hdbscan_h 4 \
  --rollout_depth 5 \
  --num_rollouts 32 \
  --K_goal_max 5
```

**注意**: `--scenario_id`を指定する場合は、`--env_seed`と`--self_seed`も必須です（`--opponent_index`も推奨）。

#### 出力

視覚化結果は`Predator_Prey/rollout_viz_outputs/<run_name>/`に保存されます：
- `warmup/png/frame_XXXX.png`: 各ステップのフレーム（base policy）
- `uni/png/frame_XXXX.png`: 各ステップのフレーム（uni policy）
- `multi/png/frame_XXXX.png`: 各ステップのフレーム（multi policy）
- `*/episode.mp4`: エピソード全体の動画（オプション）

