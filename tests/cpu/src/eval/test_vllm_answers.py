import json
from types import SimpleNamespace

import pytest

from src.eval.vllm_answers import format_completion, sampling_settings, split_thought, write_rollouts


def output(text):
    return SimpleNamespace(text=text, finish_reason="stop", token_ids=[0] * 7)


@pytest.mark.parametrize(
    "text",
    [
        "<|channel>thought\nweigh it<channel|>the answer",
        "weigh it</think>the answer",
        "<think>weigh it</think>the answer",
    ],
)
def test_split_thought_separates_each_familys_thought_block(text):
    answer = split_thought(output(text))

    assert answer["text"] == "the answer" and answer["thinking"] == "weigh it"
    assert answer["finish_reason"] == "stop" and answer["completion_tokens"] == 7


def test_an_unclosed_thought_leaves_no_answer():
    answer = split_thought(output("<think>still weighing"))

    assert answer["text"] == "" and answer["thinking"] == "<think>still weighing"


def test_sampling_settings_validates_multi_rollout_temperature():
    assert sampling_settings(False) == {"n": 1, "temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": 16384}
    assert sampling_settings(False, n=8, temperature=0.7)["n"] == 8
    assert sampling_settings(True, n=4)["temperature"] == 0.6
    with pytest.raises(ValueError, match="temperature > 0"):
        sampling_settings(False, n=8)
    with pytest.raises(ValueError, match="n must be"):
        sampling_settings(False, n=0)


def test_write_rollouts_tags_multi_sample_and_keeps_single_unchanged(tmp_path):
    single = tmp_path / "single.jsonl"
    write_rollouts(single, [{"problem_id": "p1"}], [[format_completion(output("a"), False)]])
    [row] = [json.loads(line) for line in single.read_text().splitlines()]
    assert row == {"problem_id": "p1", "text": "a", "finish_reason": "stop", "completion_tokens": 7}

    multi = tmp_path / "multi.jsonl"
    write_rollouts(
        multi,
        [{"problem_id": "p1"}],
        [[format_completion(output("a"), False), format_completion(output("b"), False)]],
    )
    rows = [json.loads(line) for line in multi.read_text().splitlines()]
    assert [(r["problem_id"], r["rollout"], r["text"]) for r in rows] == [("p1", 0, "a"), ("p1", 1, "b")]
