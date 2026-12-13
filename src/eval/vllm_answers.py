"""Answers to a prompt file from one model under vLLM on one GPU: greedy with thinking off by default, sampled with
thinking on, or multi-sample rollouts (`--n`, `--temperature`) for offline GRPO.

Run in the job: python -m src.eval.vllm_answers --model <hf id or checkpoint dir> --prompts <in> --out <out>
    [--no-empty-thought] [--thinking] [--n 8 --temperature 0.7] [--adapter <dir>] [--revision <rev>]
"""

import argparse
import json
import shutil
from pathlib import Path

MAX_TOKENS = 16384
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 256
MAX_LORA_RANK = 32
EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
# (open, close) of each family's thought block: Gemma 4's channel, and Nemotron's tags.
THOUGHT_MARKERS = (("<|channel>thought\n", "<channel|>"), ("<think>", "</think>"))
THINKING_MAX_TOKENS = 24000
THINKING_TEMPERATURE, THINKING_TOP_P = 0.6, 0.95
KEYS = ("id", "problem_id", "set", "paradigm", "sample_id")


def split_thought(output) -> dict:
    """The answer after the thought block, the thought apart; an unclosed thought leaves no answer."""
    text, thought, answer = output.text, output.text, ""
    for opening, closing in THOUGHT_MARKERS:
        if closing in text:
            thought, _, answer = text.removeprefix(opening).partition(closing)
            break
    return {
        "text": answer,
        "thinking": thought,
        "finish_reason": output.finish_reason,
        "completion_tokens": len(output.token_ids),
    }


def sampling_settings(
    thinking: bool, n: int = 1, temperature: float | None = None, top_p: float = THINKING_TOP_P
) -> dict:
    """Resolve and validate vLLM sampling arguments for greedy, thinking, or multi-sample rollout decoding."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    resolved_temp = (THINKING_TEMPERATURE if thinking else 0.0) if temperature is None else temperature
    if resolved_temp < 0:
        raise ValueError(f"temperature must be >= 0, got {resolved_temp}")
    if n > 1 and resolved_temp == 0.0:
        raise ValueError("n > 1 requires temperature > 0")
    settings = {
        "n": n,
        "temperature": resolved_temp,
        "top_p": top_p if resolved_temp > 0 else 1.0,
        "seed": 0,
        "max_tokens": THINKING_MAX_TOKENS if thinking else MAX_TOKENS,
    }
    if thinking:
        settings["skip_special_tokens"] = False
    return settings


def format_completion(candidate, thinking: bool) -> dict:
    """Normalize one vLLM CompletionOutput into the saved answer dict."""
    if thinking:
        return split_thought(candidate)
    return {
        "text": candidate.text,
        "finish_reason": candidate.finish_reason,
        "completion_tokens": len(candidate.token_ids),
    }


def generate_rollouts(
    model: str,
    conversations: list[list[dict]],
    revision: str | None,
    no_empty_thought: bool = False,
    thinking: bool = False,
    adapter: str | None = None,
    n: int = 1,
    temperature: float | None = None,
    top_p: float = THINKING_TOP_P,
) -> list[list[dict]]:
    """Generate `n` completions per conversation under vLLM."""
    if thinking and no_empty_thought:
        raise ValueError("--thinking renders the thought block itself; it cannot be combined with --no-empty-thought")
    settings = sampling_settings(thinking, n=n, temperature=temperature, top_p=top_p)
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    lora = LoRARequest("sft", 1, adapter) if adapter else None
    llm = LLM(
        model=model,
        revision=revision,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        enable_lora=lora is not None,
        max_lora_rank=MAX_LORA_RANK,
    )
    sampling = SamplingParams(**settings)
    if thinking:
        outputs = llm.chat(conversations, sampling, lora_request=lora, chat_template_kwargs={"enable_thinking": True})
    elif no_empty_thought:
        tokenizer = llm.get_tokenizer()
        prompts = []
        for conversation in conversations:
            text = tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            if not text.endswith(EMPTY_THOUGHT):
                raise ValueError("chat template did not end the generation prompt with the empty thought block")
            ids = tokenizer.encode(text.removesuffix(EMPTY_THOUGHT), add_special_tokens=False)
            prompts.append({"prompt_token_ids": ids})
        outputs = llm.generate(prompts, sampling, lora_request=lora)
    else:
        outputs = llm.chat(conversations, sampling, lora_request=lora, chat_template_kwargs={"enable_thinking": False})
    return [[format_completion(cand, thinking) for cand in output.outputs] for output in outputs]


def read_prompts(path: Path) -> tuple[list[dict], list[list[dict]]]:
    """Each prompt row's identifying keys, and its conversation."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [{key: row[key] for key in KEYS if key in row} for row in rows], [row["messages"] for row in rows]


def write_rollouts(path: Path, keys: list[dict], groups: list[list[dict]]) -> None:
    """One line per answer, its prompt's keys first, tagged with a `rollout` index when a prompt has several."""
    with path.open("x", encoding="utf-8") as stream:
        for key, group in zip(keys, groups, strict=True):
            if len(group) == 1:
                stream.write(json.dumps(key | group[0]) + "\n")
            else:
                for rollout, answer in enumerate(group):
                    stream.write(json.dumps(key | {"rollout": rollout} | answer) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--adapter")
    parser.add_argument("--no-empty-thought", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--n", type=int, default=1, help="completions sampled per prompt")
    parser.add_argument("--temperature", type=float, help="override sampling temperature (required > 0 when --n > 1)")
    parser.add_argument("--top-p", type=float, default=THINKING_TOP_P)
    parser.add_argument("--local-copy", type=Path, help="copy a checkpoint directory here first and load the copy")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    model = args.model
    if args.local_copy and Path(model).is_dir():
        model = str(shutil.copytree(model, args.local_copy))
    keys, conversations = read_prompts(args.prompts)
    groups = generate_rollouts(
        model,
        conversations,
        args.revision,
        args.no_empty_thought,
        args.thinking,
        args.adapter,
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rollouts(args.out, keys, groups)


if __name__ == "__main__":
    main()
