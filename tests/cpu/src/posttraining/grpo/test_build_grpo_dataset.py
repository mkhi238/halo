import json

import pytest

from src.data.formulate.response_format import SFT_SYSTEM_PROMPT, format_answer
from src.data.formulate.score_candidate import WHOLE_RUN_TIMEOUT, CandidateRun
from src.posttraining.grpo.build_grpo_dataset import (
    DATASET_FILE,
    REWARD_EXACT,
    REWARD_FAIL,
    REWARD_OPTIMAL_WRONG,
    build_groups,
    export_grpo_dataset,
    score_rollout,
)

EXACT_CODE = 'def solve(question):\n    return {"status": "optimal", "objective": 42.0, "solution": None}\n'
WRONG_CODE = 'def solve(question):\n    return {"status": "optimal", "objective": 10.0, "solution": None}\n'
INFEASIBLE_CODE = 'def solve(question):\n    return {"status": "infeasible", "objective": None, "solution": None}\n'
CRASH_CODE = "def solve(question):\n    raise RuntimeError('boom')\n"
MULTI_CODE = (
    'def solve(data):\n    return {"status": "optimal", "objective": float(data["x"] * 2), "solution": None}\n'
)


def _prompt(problem_id: str = "p1", paradigm: str = "milp", optimum: float = 42.0) -> dict:
    return {
        "problem_id": problem_id,
        "paradigm": paradigm,
        "true_optimum": optimum,
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": "Solve this problem."},
        ],
    }


def _answer(code: str, paradigm: str = "milp") -> str:
    return f"**Variables**\n- x\n**Objective**\n- min x\n**Constraints**\n- x >= 0\n\n{format_answer(paradigm, code)}"


def test_score_rollout_assigns_shaped_rewards_and_drops_timeouts(monkeypatch):
    prompt = _prompt()
    assert score_rollout(prompt, _answer(EXACT_CODE)) == REWARD_EXACT
    assert score_rollout(prompt, _answer(WRONG_CODE)) == REWARD_OPTIMAL_WRONG
    assert score_rollout(prompt, _answer(INFEASIBLE_CODE)) == REWARD_FAIL
    assert score_rollout(prompt, _answer(CRASH_CODE)) == REWARD_FAIL
    assert score_rollout(prompt, "missing tags completely") == REWARD_FAIL

    monkeypatch.setattr(
        "src.posttraining.grpo.build_grpo_dataset.run_candidate",
        lambda code, inputs, timeout_s=20: CandidateRun([{"timeout": True}], None),
    )
    assert score_rollout(prompt, _answer(EXACT_CODE)) is None

    monkeypatch.setattr(
        "src.posttraining.grpo.build_grpo_dataset.run_candidate",
        lambda code, inputs, timeout_s=20: CandidateRun([], WHOLE_RUN_TIMEOUT),
    )
    assert score_rollout(prompt, _answer(EXACT_CODE)) is None


def test_score_rollout_supports_multi_instance_grpo_rows():
    prompt = {
        "sample_id": "milp/p-multi/0",
        "problem_id": "p-multi",
        "paradigm": "milp",
        "prompt": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": "Double x."},
        ],
        "instances": [
            {"data": {"x": 3}, "status": "optimal", "true_optimum": 6.0},
            {"data": {"x": 5}, "status": "optimal", "true_optimum": 10.0},
        ],
    }
    assert score_rollout(prompt, _answer(MULTI_CODE)) == REWARD_EXACT
    assert score_rollout(prompt, _answer(WRONG_CODE)) == REWARD_OPTIMAL_WRONG


def test_build_groups_drops_timeouts_and_zero_variance_groups(monkeypatch):
    prompts = [_prompt("mixed"), _prompt("tied"), _prompt("timeout_only")]
    rollouts = [
        {"problem_id": "mixed", "text": "good"},
        {"problem_id": "mixed", "text": "wrong"},
        {"problem_id": "mixed", "text": "slow"},
        {"problem_id": "mixed", "text": "bad"},
        {"problem_id": "tied", "text": "good"},
        {"problem_id": "tied", "text": "good"},
        {"problem_id": "timeout_only", "text": "good"},
        {"problem_id": "timeout_only", "text": "slow"},
    ]
    fake_rewards = {"good": REWARD_EXACT, "wrong": REWARD_OPTIMAL_WRONG, "bad": REWARD_FAIL, "slow": None}
    monkeypatch.setattr(
        "src.posttraining.grpo.build_grpo_dataset.score_rollout",
        lambda row, text, timeout_s=20: fake_rewards[text],
    )

    rows, audit = build_groups(prompts, rollouts, workers=1)

    assert len(rows) == 1
    assert rows[0]["prompt"] == prompts[0]["messages"]
    assert rows[0]["completions"] == [
        [{"role": "assistant", "content": "good"}],
        [{"role": "assistant", "content": "wrong"}],
        [{"role": "assistant", "content": "bad"}],
    ]
    assert rows[0]["rewards"] == [REWARD_EXACT, REWARD_OPTIMAL_WRONG, REWARD_FAIL]
    assert audit["kept_groups"] == 1
    assert audit["dropped_zero_variance"] == 1
    assert audit["dropped_too_few"] == 1
    assert audit["rollouts_dropped_timeout"] == 2
    assert audit["reward_counts"] == {"0.0": 1, "0.1": 1, "1.0": 4}


def test_score_rollout_supports_paradigm_agnostic_and_preserves_thinking(monkeypatch):
    prompt = _prompt("open1", paradigm="any")
    assert score_rollout(prompt, _answer(EXACT_CODE, paradigm="cp")) == REWARD_EXACT
    assert score_rollout(prompt, _answer(EXACT_CODE, paradigm="milp")) == REWARD_EXACT
    assert score_rollout(prompt, _answer(EXACT_CODE, paradigm="maxsat")) == REWARD_FAIL

    rollouts = [
        {"problem_id": "open1", "text": _answer(EXACT_CODE, paradigm="cp"), "thinking": "Let me model this in CP."},
        {"problem_id": "open1", "text": _answer(WRONG_CODE, paradigm="milp"), "thinking": "Try MILP first."},
    ]
    rows, audit = build_groups([prompt], rollouts, workers=1)
    assert len(rows) == 1
    assert rows[0]["completions"][0][0]["reasoning_content"] == "Let me model this in CP."
    assert rows[0]["completions"][1][0]["reasoning_content"] == "Try MILP first."
    assert audit["chosen_paradigm_counts"] == {"cp": 1, "milp": 1}


def test_export_grpo_dataset_writes_halo_jsonl_and_audit(tmp_path):
    prompts_path = tmp_path / "prompts.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    prompts_path.write_text(json.dumps(_prompt("p1")) + "\n", encoding="utf-8")
    rollouts_path.write_text(
        "".join(
            json.dumps({"problem_id": "p1", "rollout": i, "text": txt}) + "\n"
            for i, txt in enumerate([_answer(EXACT_CODE), _answer(CRASH_CODE)])
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    audit = export_grpo_dataset(prompts_path, rollouts_path, out_dir, workers=2)

    assert audit["kept_groups"] == 1
    [row] = [json.loads(line) for line in (out_dir / DATASET_FILE).read_text(encoding="utf-8").splitlines()]
    assert row["rewards"] == [REWARD_EXACT, REWARD_FAIL]
    assert json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))["kept_groups"] == 1
    with pytest.raises(FileExistsError):
        export_grpo_dataset(prompts_path, rollouts_path, out_dir, workers=1)
