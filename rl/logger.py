"""Training metrics logger and Matplotlib report plotter."""

import csv
from pathlib import Path
import time
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _moving_average(values: Sequence[float], window: int = 20) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if window <= 0:
        raise ValueError("Moving average window must be positive")
    ends = np.arange(1, len(arr) + 1)
    starts = np.maximum(ends - window, 0)
    cumulative = np.concatenate(([0.0], arr.cumsum()))
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


class MetricLogger:
    """Logs per-episode RL metrics to CSV and exports publication-ready PNG curves."""

    FIELDNAMES = (
        "episode",
        "steps",
        "epsilon",
        "reward",
        "max_x",
        "progress",
        "score",
        "cleared",
        "mean_loss",
        "mean_q",
        "fps",
        "elapsed_sec",
    )

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "metrics.csv"
        self.start_time = time.perf_counter()
        self.history: List[Dict[str, float]] = []

        if self.csv_path.exists():
            with self.csv_path.open(encoding="utf-8", newline="") as fh:
                self.history = [
                    {key: float(row[key]) for key in self.FIELDNAMES}
                    for row in csv.DictReader(fh)
                ]
            if self.history:
                self.start_time -= self.history[-1]["elapsed_sec"]
        else:
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log_episode(
        self,
        episode: int,
        steps: int,
        epsilon: float,
        reward: float,
        max_x: int,
        progress: float,
        score: int,
        cleared: bool,
        mean_loss: float,
        mean_q: float,
        fps: float,
    ) -> Dict[str, float]:
        row = {
            "episode": int(episode),
            "steps": int(steps),
            "epsilon": round(float(epsilon), 5),
            "reward": round(float(reward), 3),
            "max_x": int(max_x),
            "progress": round(float(progress), 2),
            "score": int(score),
            "cleared": int(bool(cleared)),
            "mean_loss": round(float(mean_loss), 5),
            "mean_q": round(float(mean_q), 4),
            "fps": round(float(fps), 1),
            "elapsed_sec": round(time.perf_counter() - self.start_time, 2),
        }
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.FIELDNAMES)
            writer.writerow(row)
        self.history.append(row)
        return row

    def save_plots(self, window: int = 20) -> List[Path]:
        if not self.history:
            return []
        episodes = [r["episode"] for r in self.history]
        outputs: List[Path] = []

        specs = (
            ("reward_curve.png", "reward", "Episode Reward", "训练回报收敛曲线 (Episode Reward)", "#2563eb"),
            ("max_x_curve.png", "max_x", "Max X Position (px)", "关卡推进最远距离曲线 (Max X)", "#16a34a"),
        )
        for filename, key, ylabel, title, color in specs:
            vals = [r[key] for r in self.history]
            fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
            ax.plot(episodes, vals, alpha=0.25, color=color, linewidth=1.0, label="单局值")
            ax.plot(
                episodes,
                _moving_average(vals, window),
                color=color,
                linewidth=2.0,
                label=f"{min(window, len(vals))} 局滑动均值",
            )
            if key == "max_x":
                ax.axhline(8505, color="#dc2626", linestyle="--", linewidth=1.2, label="旗杆终点 (8505px)")
            ax.set_title(title)
            ax.set_xlabel("Episode")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3, linestyle="--")
            ax.legend()
            fig.tight_layout()
            out = self.run_dir / filename
            fig.savefig(out)
            plt.close(fig)
            outputs.append(out)

        losses = [r["mean_loss"] for r in self.history]
        qs = [r["mean_q"] for r in self.history]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
        ax1.plot(episodes, _moving_average(losses, window), color="#ea580c", linewidth=2.0)
        ax1.set_title("TD Loss 变化趋势")
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("SmoothL1 Loss")
        ax1.grid(alpha=0.3, linestyle="--")

        ax2.plot(episodes, _moving_average(qs, window), color="#7c3aed", linewidth=2.0)
        ax2.set_title("平均估计 Q 值变化趋势")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Mean Predicted Q")
        ax2.grid(alpha=0.3, linestyle="--")

        fig.tight_layout()
        out = self.run_dir / "loss_q_curve.png"
        fig.savefig(out)
        plt.close(fig)
        outputs.append(out)
        return outputs

    @staticmethod
    def plot_comparison(
        run_dirs: Sequence[str | Path],
        labels: Sequence[str],
        output_path: str | Path,
        window: int = 20,
    ) -> Path:
        """Overlay Reward, Max X, and Mean Q curves across multiple runs (e.g. DDQN vs DQN)."""
        if not run_dirs or len(run_dirs) != len(labels):
            raise ValueError("Supply one label per run directory")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
        metrics = (
            ("reward", "Episode Reward", "回报对比"),
            ("max_x", "Max X (px)", "最远推进距离对比"),
            ("mean_q", "Mean Predicted Q", "平均估计 Q 值对比 (过估计分析)"),
        )
        for run_dir, label in zip(run_dirs, labels):
            csv_file = Path(run_dir) / "metrics.csv"
            with csv_file.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if not rows:
                continue
            eps = [int(r["episode"]) for r in rows]
            for ax, (key, ylabel, title) in zip(axes, metrics):
                vals = [float(r[key]) for r in rows]
                ax.plot(eps, _moving_average(vals, window), linewidth=2.0, label=label)
                ax.set_title(title)
                ax.set_xlabel("Episode")
                ax.set_ylabel(ylabel)
                ax.grid(alpha=0.3, linestyle="--")

        axes[1].axhline(8505, color="#dc2626", linestyle="--", linewidth=1.0, label="旗杆终点")
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
        return out
