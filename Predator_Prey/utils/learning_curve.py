from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass
class RollingStats:
    window: int = 100

    def compute(self, values: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (mean, min, var) arrays aligned to episode index (1..N).
        For i < window, the window is values[:i].
        """
        n = len(values)
        if n == 0:
            return np.array([]), np.array([]), np.array([])

        v = np.asarray(values, dtype=np.float64)
        mean = np.empty(n, dtype=np.float64)
        vmin = np.empty(n, dtype=np.float64)
        var = np.empty(n, dtype=np.float64)

        for i in range(n):
            start = max(0, i + 1 - self.window)
            w = v[start : i + 1]
            mean[i] = float(w.mean()) if w.size else 0.0
            vmin[i] = float(w.min()) if w.size else 0.0
            var[i] = float(w.var()) if w.size else 0.0

        return mean, vmin, var


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_hparams_txt(
    out_dir: str,
    params: Dict[str, Any],
    filename: str = "hparams.txt",
) -> str:
    ensure_dir(out_dir)
    p = os.path.join(out_dir, filename)
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"timestamp: {datetime.now().isoformat()}\n")
        for k in sorted(params.keys()):
            f.write(f"{k}: {params[k]}\n")
        f.write("\njson:\n")
        f.write(json.dumps(params, ensure_ascii=False, indent=2))
        f.write("\n")
    return p


def write_learning_curve_csv(
    out_dir: str,
    episode_returns: List[float],
    window: int = 100,
    filename: str = "learning_curve.csv",
) -> str:
    """
    Writes per-episode rows:
      episode,return,mean_{window},min_{window},var_{window}
    """
    ensure_dir(out_dir)
    stats = RollingStats(window=window)
    mean, vmin, var = stats.compute(episode_returns)

    p = os.path.join(out_dir, filename)
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"episode,return,mean_{window},min_{window},var_{window}\n")
        for i, r in enumerate(episode_returns, start=1):
            f.write(
                f"{i},{float(r):.6f},{float(mean[i-1]):.6f},{float(vmin[i-1]):.6f},{float(var[i-1]):.6f}\n"
            )
    return p


def save_learning_curve_plots(
    out_dir: str,
    episode_returns: List[float],
    window: int = 100,
    prefix: str = "learning_curve",
) -> List[str]:
    """
    Saves 3 PNGs:
      - {prefix}_mean.png : rolling mean (window)
      - {prefix}_min.png  : rolling min (window) i.e., worst episode in window
      - {prefix}_var.png  : rolling variance (window)
    """
    ensure_dir(out_dir)
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless safe
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        # Keep training usable even if matplotlib import fails.
        return []

    stats = RollingStats(window=window)
    mean, vmin, var = stats.compute(episode_returns)
    x = np.arange(1, len(episode_returns) + 1, dtype=np.int64)

    paths: List[str] = []

    def _save(y: np.ndarray, title: str, ylabel: str, suffix: str) -> None:
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(x, y, linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel("episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, f"{prefix}_{suffix}.png")
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    _save(mean, f"Rolling mean reward (window={window})", "mean reward", "mean")
    _save(vmin, f"Rolling worst reward (min) (window={window})", "worst reward", "min")
    _save(var, f"Rolling reward variance (window={window})", "reward variance", "var")

    return paths
