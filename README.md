## DefferenceBetweenSubgoalAndSubgoals

本リポジトリは、`architecture.txt` に記載した設計に基づき、**OpenAI MPE Predator–Prey（simple_tag）** および関連環境（**Thief–Police**）での実験コード一式をまとめたものです。

このREADMEでは以下を説明します。

- 開発環境（OS / 言語 / ライブラリ）
- 実行方法（リポジトリのクローン → 環境構築 → プログラム実行）

---

## ディレクトリ構造

```
DefferenceBetweenSubgoalAndSubgoals/
├── Predator_Prey/                       # Predator–Prey 実験（主）
│   ├── tsom/                            # モデル/アルゴリズム/環境ラッパ
│   ├── utils/                           # 学習曲線・ログ出力などのユーティリティ
│   ├── multiagent-particle-envs-master/ # サードパーティ（OpenAI MPEの同梱コード）
│   ├── checkpoints/                     # 学習結果（巨大になりやすいので基本コミットしない）
│   ├── create_fixed_opponent_set.py     # 固定 opponent set の作成
│   ├── train_base_model_shared.py       # ベースモデル学習（GoalInferenceなし）
│   ├── train_phase1_mp.py               # 学習（uni/multi/cond 等のモード）
│   ├── tune_hdbscan_params.py           # HDBSCAN パラメータ調整
│   └── eval_tsom_returns.py             # 評価
├── Thief_Police/                        # Thief–Police 実験
│   ├── tsom/
│   ├── utils/
│   ├── create_fixed_opponent_set.py
│   └── train_phase1.py
├── architecture.txt                     # 設計メモ
├── RUM_COMMANDS.md                      # Predator–Prey 実行コマンド集
├── requirements.txt                     # 実行に必要な依存関係
├── requirements-dev.txt                 # 開発用（pysen 等）
└── pyproject.toml                       # pysen/formatter/linter 設定
```

---

## 開発環境

項目 | 内容
--- | ---
OS | Linux（Ubuntu系サーバ環境で動作確認）
Python | 3.10+（サーバ側のPythonが3.12でも動作確認想定）
主要ライブラリ | `requirements.txt` を参照（例：`torch`, `numpy`, `gym==0.18.3`, `hdbscan`, `tqdm`, `matplotlib`）

---

## 実行フロー（Predator–Prey）

以降のコマンドは **リポジトリ直下**で `cd Predator_Prey` して実行します。

### 1) リポジトリのクローン

```bash
git clone <GITLABのURL>
cd DefferenceBetweenSubgoalAndSubgoals
```

### 2) 依存ライブラリのインストール

通常は以下でOKです。

```bash
python3 -m pip install -r requirements.txt
```

※ サーバで `pip` が入っていない場合は、管理者に `python3-pip` の導入を依頼するか、後述の「pysen実行（pip無し環境対応）」の方法を使用してください。

### 3) プログラム実行

```bash
cd Predator_Prey
```

#### (A) 固定 Opponent Set の作成

出力: `Predator_Prey/checkpoints/fixed_opponents/{training,validation,test}`

```bash
python3 create_fixed_opponent_set.py --device cpu
```

#### (B) ベースモデル学習（GoalInferenceなし）

出力（デフォルト）: `Predator_Prey/checkpoints/main_training/base_shared/`

```bash
python3 train_base_model_shared.py \
  --device cpu \
  --num_iterations 10 \
  --episodes_per_worker 1 \
  --num_workers 1 \
  --max_steps_per_episode 200 \
  --opponent_set_dir checkpoints/fixed_opponents
```

#### (C) 学習（uni/multi/cond）

出力: `Predator_Prey/checkpoints/` 配下（`--ckpt_dir` で指定）

```bash
python3 train_phase1_mp.py \
  --mode uni \
  --device cpu \
  --num_iterations 10 \
  --episodes_per_worker 1 \
  --num_workers 1 \
  --max_steps_per_episode 200 \
  --ckpt_dir checkpoints/main_training/uni_example/latest
```

実験用のコマンドは `RUM_COMMANDS.md` にまとめています。

---

## 実行フロー（Thief–Police）

```bash
cd Thief_Police
python3 train_phase1.py --device cpu
```

---

## ソースコードの取り扱い（notebook）

- `.ipynb` は原則ソースコードとみなさないため、本リポジトリには **`.ipynb` を含めません**。
- 分析専用で notebook を置く場合は `notebooks/` ディレクトリを作成し、その配下に限定してください。

---

## ソースコード整形（pysen）

### 対象範囲

- サードパーティ（例：`Predator_Prey/multiagent-particle-envs-master/`）は **整形/解析の対象外**です。
- 学習生成物（例：`**/checkpoints/`）も対象外です。

### pysen の実行

通常は `pip` で `requirements-dev.txt` を入れて実行します。

```bash
python3 -m pip install -r requirements-dev.txt
pysen run format
pysen run lint
```

#### pip が無いサーバ環境での実行（uv を使用）

サーバのPythonに `pip` が無い場合は、ユーザ権限で `uv` を導入して実行できます。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv tool run pysen run format
~/.local/bin/uv tool run pysen run lint
```


