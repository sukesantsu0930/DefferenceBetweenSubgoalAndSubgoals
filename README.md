# DefferenceBetweenSubgoalAndSubgoals

`architecture.txt` の設計に基づく、TSOM（Target-State Opponent Modeling）実験コードです。  
主対象は `Predator_Prey`（OpenAI MPE `simple_tag` ベース）で、比較・派生実装として `Thief_Police` も含みます。

この README は、環境構築から学習・評価・可視化までを一通り再現できるようにまとめています。

---

## 1. 何を比較するコードか

本実装では、prey（または thief）が相手の将来状態をどう仮定するかを比較します。

- `cond`: 相手行動予測 `â^opp` を直接条件に行動
- `uncond`: `π(a|s)` の無条件方策
- `uni`: 将来状態クラスタの代表 1 つ（最大安定度）で行動
- `multi`: 将来状態クラスタ分布に基づきサンプリングして行動
- `reverse_uni` / `reverse_multi`: 安定度に逆らう比較用モード

`uni` / `multi` / `reverse_*` は、ロールアウト + HDBSCAN でサブゴール候補を作るモードです。

---

## 2. リポジトリ構成

```text
DefferenceBetweenSubgoalAndSubgoals/
├── Predator_Prey/                         # 主実験系
│   ├── tsom/                              # アルゴリズム・モデル・環境ラッパ
│   ├── experiments/run_experiments.py     # 実験 A/B/C ランナー
│   ├── create_fixed_opponent_set.py       # 固定 opponent 生成
│   ├── train_base_model_shared.py         # base 共有モデル（c=0）
│   ├── train_phase1_mp.py                 # cond/uncond/uni/multi/reverse_* 学習
│   ├── eval_tsom_returns.py               # checkpoint 評価
│   ├── visualize_rollouts.py              # ロールアウト可視化
│   └── multiagent-particle-envs-master/   # 同梱サードパーティ
├── Thief_Police/                          # 派生環境の実験系
├── RUN_COMMANDS.md                        # 代表的な実行レシピ（詳細版）
├── ANALYSIS_COMMANDS.md                   # 分析・可視化コマンド集
├── architecture.txt                       # 設計仕様
├── analysis.txt                           # 実験 A/B の定義
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
└── pyproject.toml
```

---

## 3. 前提環境

- OS: Linux 推奨
- Python: 3.10 以上
- GPU: 任意（`--device cuda` / `--device cpu` で切替）
- 主要依存:
  - `torch>=2.2.0`
  - `gym==0.18.3`（旧 MPE 互換のため固定）
  - `hdbscan>=0.8.33`
  - `numpy`, `tqdm`, `matplotlib`

インストール:

```bash
python3 -m pip install -r requirements.txt
```

---

## 4. クイックスタート（最小確認）

以下は「動作確認を優先した短縮設定」です。  
実験本番の 50k エピソード構成は後述します。

```bash
cd Predator_Prey

# 1) 固定 opponent 生成（短縮）
python3 create_fixed_opponent_set.py \
  --device cpu \
  --num_seeds 2 \
  --episodes_per_seed 200

# 2) base 学習（短縮）
python3 train_base_model_shared.py \
  --device cpu \
  --num_iterations 10 \
  --episodes_per_worker 1 \
  --num_workers 1 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents

# 3) uni 学習（短縮）
python3 train_phase1_mp.py \
  --mode uni \
  --device cpu \
  --num_iterations 10 \
  --episodes_per_worker 1 \
  --num_workers 1 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/uni_debug/latest
```

---

## 5. 標準パイプライン（Predator_Prey）

以降は `cd Predator_Prey` 前提です。

### Step 0. 固定 opponent set を作る（必須）

出力先（デフォルト）:

- `checkpoints/pretraining/fixed_opponents/{training,validation,test}`
- `checkpoints/pretraining/simple_ppo_prey/{training,validation,test}`

```bash
python3 create_fixed_opponent_set.py --device cuda
```

現行デフォルトでは、最終 checkpoint を seed ごとに保存し、

- training: seeds `0..7`（8体）
- test: seeds `8..9`（2体）
- validation: 空ディレクトリ

となります。

### Step 1. base 共有モデルを学習

`uni` / `multi` の共通ウォームアップ用モデルです。

```bash
python3 train_base_model_shared.py \
  --device cuda \
  --num_iterations 2813 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/base_shared_50k/latest
```

`2813 * 4 * 4 = 45,008` エピソード（約 45k）。

### Step 2. 各モードを学習

#### `uncond`（50k 例）

```bash
python3 train_phase1_mp.py \
  --mode uncond \
  --device cuda \
  --num_iterations 3125 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/uncond_50k/latest
```

#### `cond`（50k 例）

```bash
python3 train_phase1_mp.py \
  --mode cond \
  --device cuda \
  --num_iterations 3125 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/cond_50k/latest
```

#### `uni` / `multi` の追加学習（base 45k から分岐）

```bash
# uni
python3 train_phase1_mp.py \
  --mode uni \
  --device cuda \
  --base_model_ckpt checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --warmup_episodes 0 \
  --num_iterations 313 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --hdbscan_h 5 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/uni_h5_from_45k/latest

# multi
python3 train_phase1_mp.py \
  --mode multi \
  --device cuda \
  --base_model_ckpt checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --warmup_episodes 0 \
  --num_iterations 313 \
  --episodes_per_worker 4 \
  --num_workers 4 \
  --hdbscan_h 5 \
  --opponent_set_dir checkpoints/pretraining/fixed_opponents \
  --ckpt_dir checkpoints/main_training/multi_h5_from_45k/latest
```

`train_phase1_mp.py` では `--hdbscan_h h` を指定すると、
`min_cluster_size = min_samples = h` が強制されます。

---

## 6. 評価

checkpoint（`models.pt`）を直接評価します。

```bash
python3 eval_tsom_returns.py \
  --ckpt checkpoints/main_training/cond_50k/ep50000/models.pt \
  --device cuda \
  --num_eval_episodes 200 \
  --max_steps_per_episode 200
```

モードを強制する場合:

```bash
python3 eval_tsom_returns.py \
  --ckpt checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --mode_override base \
  --device cuda
```

---

## 7. 可視化と分析

### ロールアウト可視化

`warmup` / `uni` / `multi` の 3 方策を同一条件で比較可視化します。

```bash
python3 visualize_rollouts.py \
  --ckpt_warmup checkpoints/main_training/base_shared_50k/ep45000/models.pt \
  --ckpt_uni checkpoints/main_training/uni_h5_from_45k/latest/ep5008/models.pt \
  --ckpt_multi checkpoints/main_training/multi_h5_from_45k/latest/ep5008/models.pt \
  --device cuda \
  --hdbscan_h 5 \
  --opponent_set test \
  --opponent_index 0 \
  --run_name viz_h5_opp0
```

出力例:

- `rollout_viz_outputs/<run_name>/warmup/png/frame_XXXX.png`
- `rollout_viz_outputs/<run_name>/uni/png/frame_XXXX.png`
- `rollout_viz_outputs/<run_name>/multi/png/frame_XXXX.png`
- `rollout_viz_outputs/<run_name>/*/episode.mp4`

### 事前学習マッチ可視化

```bash
python3 visualize_pretraining_match.py \
  --prey_ckpt auto \
  --opponent_set test \
  --opponent_index 0 \
  --device cuda
```

### 実験 A/B/C

詳細は `analysis.txt` と `ANALYSIS_COMMANDS.md` を参照。  
実行入口は `experiments/run_experiments.py` または各 `run_*.sh` です。

---

## 8. Docker 実行

`Dockerfile` は CUDA ランタイムを前提にし、`gym==0.18.3` を互換フラグ付きで導入します。

```bash
# repo root
docker build -t tsom-mpe .
docker run --gpus all -it --rm -v "$PWD":/workspace tsom-mpe
```

コンテナ内:

```bash
cd /workspace/Predator_Prey
python3 create_fixed_opponent_set.py --device cuda
```

---

## 9. Thief_Police 側の実行

最小例:

```bash
cd Thief_Police
python3 create_fixed_opponent_set.py --device cpu
python3 train_phase1.py --device cpu --num_episodes 1000
```

主研究対象は `Predator_Prey` ですが、同様の枠組みで比較実験できます。

---

## 10. 開発補助（format / lint）

```bash
python3 -m pip install -r requirements-dev.txt
pysen run format
pysen run lint
```

`pyproject.toml` で以下は除外済みです。

- `Predator_Prey/multiagent-particle-envs-master`
- `**/checkpoints/**`

---

## 11. よくある詰まりどころ

- `No opponents found ...`  
  - `create_fixed_opponent_set.py` を先に実行し、`--opponent_set_dir` の向きを確認
- `gym==0.18.3` のビルド失敗  
  - Docker 利用、または `setuptools<60` + `--no-build-isolation` の導入手順を使用
- `uni/multi` で挙動が変  
  - `--hdbscan_h` を明示して比較し、`--warmup_episodes` の設定を再確認
- 可視化で比較条件が揃わない  
  - `--opponent_index` を固定し、同一 scenario 情報（`scenario_id/env_seed/self_seed`）を使用

---

## 12. 補助ドキュメント

- `RUN_COMMANDS.md`: 実行レシピの詳細（50k 構成、スイープ、評価）
- `ANALYSIS_COMMANDS.md`: 分析・可視化コマンド
- `analysis.txt`: 実験 A/B の狙いと評価設計
- `architecture.txt`: 理論設計とアルゴリズム仕様


