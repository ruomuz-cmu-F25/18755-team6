"""Configuration and split controls for formal operational-RL experiments."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .operational_resilience import LocalLinearQStudent, SequentialFlightReroutingEnv


@dataclass(frozen=True)
class OperationalSplit:
    """Disjoint train/validation/test BTS dates (ISO strings)."""
    train_dates: tuple[str, ...]
    validation_dates: tuple[str, ...]
    test_dates: tuple[str, ...]

    def validate(self) -> None:
        """Raise ValueError unless the three date sets are non-empty and disjoint."""
        groups = [set(self.train_dates), set(self.validation_dates), set(self.test_dates)]
        if not all(groups) or groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("Train, validation, and test date splits must be non-empty and disjoint.")

    def sample_train_date(self, rng: np.random.Generator) -> str:
        """Draw one training date uniformly."""
        return str(rng.choice(self.train_dates))


def load_operational_split(path: str | Path = "data/processed/2025_q2/operational_date_split.json") -> OperationalSplit:
    """Load and validate the date split JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    split = OperationalSplit(tuple(payload["train_dates"]), tuple(payload["validation_dates"]), tuple(payload["test_dates"]))
    split.validate()
    return split


def load_training_config(path: str | Path = "configs/operational_training.json") -> dict[str, object]:
    """Load a training config; ``episodes`` and ``requests_per_episode`` must be >= 1."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if int(config["episodes"]) < 1 or int(config["requests_per_episode"]) < 1:
        raise ValueError("Episodes and requests_per_episode must be positive.")
    return config


class CheckpointedTrainer:
    """Persistent student trainer with validation-only model selection."""

    def __init__(self, student: LocalLinearQStudent, split: OperationalSplit, episode_factory, output_dir: str | Path, seed: int = 42) -> None:
        self.student, self.split, self.episode_factory = student, split, episode_factory
        self.output_dir = Path(output_dir); self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(seed); self.history: list[dict[str, float | int | str]] = []
        self.best_validation = -np.inf

    def train(self, episodes: int, evaluation_interval: int) -> None:
        """Train on random training dates; every ``evaluation_interval`` episodes,
        score the validation dates, save a checkpoint and keep the best one.
        """
        for episode in range(1, episodes + 1):
            date = self.split.sample_train_date(self.rng)
            environment: SequentialFlightReroutingEnv = self.episode_factory(date, self.rng, "train")
            self.student.train(environment, episodes=1)
            if episode % evaluation_interval == 0:
                score = self._evaluate_dates(self.split.validation_dates)
                self.history.append({"episode": episode, "split": "validation", "student_reward": score})
                np.save(self.output_dir / f"student_episode_{episode}.npy", self.student.weights)
                if score > self.best_validation:
                    self.best_validation = score
                    np.save(self.output_dir / "best_student.npy", self.student.weights)
        (self.output_dir / "validation_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")

    def evaluate_test(self) -> float:
        """Load the best validation checkpoint and score the test dates once."""
        weights = np.load(self.output_dir / "best_student.npy")
        self.student.weights = weights
        return self._evaluate_dates(self.split.test_dates)

    def _evaluate_dates(self, dates: tuple[str, ...]) -> float:
        """Mean student reward over one episode per date."""
        scores = []
        for date in dates:
            environment: SequentialFlightReroutingEnv = self.episode_factory(date, self.rng, "evaluation")
            scores.append(self.student.evaluate(environment))
        return float(np.mean(scores))
