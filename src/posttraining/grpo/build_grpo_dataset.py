"""Score sampled rollouts in the candidate sandbox and build an offline GRPO JSONL dataset for Halo.

Run: python -m src.posttraining.grpo.build_grpo_dataset --prompts <prompts.jsonl> --rollouts <rollouts.jsonl>
     --out-dir <fresh dir> [--workers 6] [--timeout 20]
"""

import argparse
import json
import logging
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from src.data.formulate.response_format import QUESTION_ARGUMENT, extract_any_code, extract_code
from src.data.formulate.score_candidate import INSTANCE_TIMEOUT_S, WHOLE_RUN_TIMEOUT, run_candidate
from src.data.store import write_export
from src.eval.score_benchmarks import matches_answer

logger = logging.getLogger(__name__)

REWARD_EXACT = 1.0
REWARD_OPTIMAL_WRONG = 0.1
REWARD_FAIL = 0.0
MIN_GROUP_SIZE = 2
DATASET_FILE = "offline_grpo.jsonl"


@dataclass(frozen=True)
class RolloutScore:
    key: str
    text: str
    thinking: str | None
    chosen_paradigm: str | None
    reward: float | None


def prompt_key(row: dict) -> str:
    """Stable prompt identifier shared between prompt rows and sampled rollouts."""
    for field in ("sample_id", "problem_id", "id"):
        if field in row and row[field] is not None:
            return str(row[field])
    raise ValueError(f"row has no identifying key (sample_id/problem_id/id): {sorted(row)}")


def prompt_messages(row: dict) -> list[dict]:
    """System and user message list for a prompt row."""
    if "messages" in row:
        return list(row["messages"])
    if "prompt" in row:
        return [m for m in row["prompt"] if m["role"] != "assistant"]
    raise ValueError(f"prompt row {prompt_key(row)} has neither 'messages' nor 'prompt'")


def _evaluation_cases(row: dict, messages: list[dict]) -> tuple[list[dict], list[float]]:
    if "instances" in row:
        optimal = [inst for inst in row["instances"] if inst.get("status", "optimal") == "optimal"]
        if not optimal:
            raise ValueError(f"prompt row {prompt_key(row)} has no optimal instances")
        return [inst["data"] for inst in optimal], [float(inst["true_optimum"]) for inst in optimal]
    if "true_optimum" in row:
        user_text = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        return [{QUESTION_ARGUMENT: user_text}], [float(row["true_optimum"])]
    raise ValueError(f"prompt row {prompt_key(row)} has neither 'true_optimum' nor 'instances'")


def score_rollout(prompt_row: dict, text: str, timeout_s: int = INSTANCE_TIMEOUT_S) -> float | None:
    """Reward one rollout: 1.0 exact, 0.1 optimal status (wrong value), 0.0 failure, or None on timeout.

    When `prompt_row["paradigm"] == "any"`, accepts any supported paradigm (`milp` or `cp`) chosen by the model.
    """
    paradigm = prompt_row["paradigm"]
    if paradigm == "any":
        extracted = extract_any_code(text)
        if extracted is None:
            return REWARD_FAIL
        _, code = extracted
    else:
        code = extract_code(text, paradigm)
        if code is None:
            return REWARD_FAIL
    messages = prompt_messages(prompt_row)
    inputs, expected = _evaluation_cases(prompt_row, messages)
    run = run_candidate(code, inputs, timeout_s=timeout_s)
    if run.error == WHOLE_RUN_TIMEOUT or any("timeout" in entry for entry in run.results):
        return None
    if run.error is not None or len(run.results) != len(inputs):
        return REWARD_FAIL
    all_exact = True
    for entry, gold in zip(run.results, expected, strict=True):
        if "error" in entry or "ok" not in entry:
            return REWARD_FAIL
        out = entry["ok"]
        if not isinstance(out, dict) or out.get("status") != "optimal":
            return REWARD_FAIL
        try:
            objective = float(out.get("objective"))
        except (TypeError, ValueError):
            return REWARD_FAIL
        if not math.isfinite(objective):
            return REWARD_FAIL
        if not matches_answer(objective, gold):
            all_exact = False
    return REWARD_EXACT if all_exact else REWARD_OPTIMAL_WRONG


def build_groups(
    prompts: list[dict], rollouts: list[dict], workers: int = 4, timeout_s: int = INSTANCE_TIMEOUT_S
) -> tuple[list[dict], dict]:
    """Score rollouts in parallel, drop timeouts, filter to mixed-reward groups, and return Halo rows + audit."""
    prompt_by_key = {prompt_key(row): row for row in prompts}
    grouped_rollouts: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    unknown_rollouts = 0
    for rollout in rollouts:
        key = prompt_key(rollout)
        if key not in prompt_by_key:
            unknown_rollouts += 1
            continue
        thinking = rollout.get("thinking")
        grouped_rollouts[key].append((rollout.get("text", ""), thinking if isinstance(thinking, str) and thinking.strip() else None))

    jobs = [(key, text, thinking) for key, items in grouped_rollouts.items() for text, thinking in items]

    def _grade(item: tuple[str, str, str | None]) -> RolloutScore:
        key, text, thinking = item
        row = prompt_by_key[key]
        reward = score_rollout(row, text, timeout_s=timeout_s)
        extracted = extract_any_code(text)
        chosen = extracted[0] if extracted is not None else None
        return RolloutScore(key, text, thinking, chosen, reward)

    if workers > 1 and jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_grade, jobs))
    else:
        scored = [_grade(job) for job in jobs]

    kept_by_key: dict[str, list[tuple[str, str | None, float]]] = defaultdict(list)
    dropped_timeouts = 0
    reward_counts: Counter[str] = Counter()
    chosen_paradigm_counts: Counter[str] = Counter()
    for item in scored:
        if item.chosen_paradigm:
            chosen_paradigm_counts[item.chosen_paradigm] += 1
        if item.reward is None:
            dropped_timeouts += 1
            continue
        kept_by_key[item.key].append((item.text, item.thinking, item.reward))
        reward_counts[f"{item.reward:.1f}"] += 1

    dataset_rows = []
    dropped_too_few = 0
    dropped_zero_variance = 0
    kept_by_paradigm: Counter[str] = Counter()
    for row in prompts:
        key = prompt_key(row)
        if key not in grouped_rollouts:
            continue
        kept = kept_by_key.get(key, [])
        if len(kept) < MIN_GROUP_SIZE:
            dropped_too_few += 1
            continue
        rewards = [reward for _, _, reward in kept]
        if max(rewards) <= min(rewards):
            dropped_zero_variance += 1
            continue
        completions = []
        for text, thinking, _ in kept:
            msg: dict[str, str] = {"role": "assistant", "content": text}
            if thinking:
                msg["reasoning_content"] = thinking
            completions.append([msg])
        dataset_rows.append(
            {
                "prompt": prompt_messages(row),
                "completions": completions,
                "rewards": rewards,
            }
        )
        kept_by_paradigm[row["paradigm"]] += 1

    total_kept_completions = sum(len(row["completions"]) for row in dataset_rows)
    audit = {
        "prompts_total": len(prompts),
        "prompts_with_rollouts": len(grouped_rollouts),
        "unknown_rollouts_skipped": unknown_rollouts,
        "rollouts_total": len(jobs),
        "rollouts_dropped_timeout": dropped_timeouts,
        "reward_counts": dict(sorted(reward_counts.items())),
        "chosen_paradigm_counts": dict(sorted(chosen_paradigm_counts.items())),
        "kept_groups": len(dataset_rows),
        "dropped_too_few": dropped_too_few,
        "dropped_zero_variance": dropped_zero_variance,
        "mean_group_size": round(total_kept_completions / len(dataset_rows), 3) if dataset_rows else 0.0,
        "kept_by_paradigm": dict(sorted(kept_by_paradigm.items())),
    }
    return dataset_rows, audit


def export_grpo_dataset(
    prompts_path: Path,
    rollouts_path: Path,
    output_dir: Path,
    workers: int = 6,
    timeout_s: int = INSTANCE_TIMEOUT_S,
) -> dict:
    """Write `offline_grpo.jsonl` and `audit.json` into a fresh output directory."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    prompts = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rollouts = [json.loads(line) for line in rollouts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, audit = build_groups(prompts, rollouts, workers=workers, timeout_s=timeout_s)
    if not rows:
        raise ValueError("no mixed-reward GRPO groups survived scoring; inspect rollouts and audit")
    write_export({DATASET_FILE: rows}, audit, output_dir)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=INSTANCE_TIMEOUT_S)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    audit = export_grpo_dataset(args.prompts, args.rollouts, args.out_dir, args.workers, args.timeout)
    logger.info("%s", json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
