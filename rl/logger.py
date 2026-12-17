"""Per-episode training metrics and CSV history for resumed runs."""

import csv
from pathlib import Path
import time


class MetricLogger:
    """Append episode metrics and restore elapsed time when resuming a run."""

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
        self.history: list[dict[str, float]] = []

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
    ) -> dict[str, float]:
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
