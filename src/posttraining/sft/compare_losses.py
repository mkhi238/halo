"""Compare train and eval loss from an SFT run's log and name the step with the lowest eval loss.

Run: python -m src.posttraining.sft.compare_losses <run log>
"""

import argparse
import ast
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

LOG_DICT = re.compile(r"\{'(?:loss|eval_loss)':[^{}]*\}")


@dataclass(frozen=True)
class EvalPoint:
    step: int
    epoch: float
    eval_loss: float
    train_loss: float | None

    @property
    def gap(self) -> float | None:
        return None if self.train_loss is None else self.eval_loss - self.train_loss


def read_eval_points(text: str) -> list[EvalPoint]:
    """One point per eval, with the mean train loss logged since the previous eval; logging_steps must be 1."""
    points, window, step = [], [], 0
    for match in LOG_DICT.finditer(text):
        entry = ast.literal_eval(match.group(0))
        if "eval_loss" in entry:
            train = sum(window) / len(window) if window else None
            points.append(EvalPoint(step, float(entry["epoch"]), float(entry["eval_loss"]), train))
            window = []
        else:
            step += 1
            window.append(float(entry["loss"]))
    return points


def best_point(points: list[EvalPoint]) -> EvalPoint:
    """The eval with the lowest loss; the earliest one wins a tie, as the trainer keeps it."""
    if not points:
        raise ValueError("the log holds no eval_loss; was eval_strategy set?")
    return min(points, key=lambda point: point.eval_loss)


def report(points: list[EvalPoint]) -> str:
    best = best_point(points)
    lines = ["| step | epoch | train loss | eval loss | gap |", "|---|---|---|---|---|"]
    for point in points:
        train = "–" if point.train_loss is None else f"{point.train_loss:.4f}"
        gap = "–" if point.gap is None else f"{point.gap:+.4f}"
        mark = " (best)" if point is best else ""
        lines.append(f"| {point.step}{mark} | {point.epoch:.2f} | {train} | {point.eval_loss:.4f} | {gap} |")
    lines.append(f"Best: step {best.step}, eval loss {best.eval_loss:.4f} -> checkpoint-{best.step}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", report(read_eval_points(args.log.read_text(encoding="utf-8", errors="replace"))))


if __name__ == "__main__":
    main()
