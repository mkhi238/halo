"""Generate answers to a prompt file with one model on one Modal GPU (vLLM, greedy, thinking off).

Run: modal run src/eval/modal_generate.py --model <hf id or /mnt/halo/checkpoints/...> --prompts <prompts.jsonl> --out <answers.jsonl>
     [--no-empty-thought]  (end the prompt at the model-turn opener, as Halo SFT renders it, not the empty thought block)
"""

import json
from pathlib import Path

import modal

VLLM_VERSION = "0.32.0"
CUDA_IMAGE = "nvidia/cuda:13.0.0-devel-ubuntu24.04"
MAX_TOKENS = 16384
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 256
EMPTY_THOUGHT = "<|channel>thought\n<channel|>"

app = modal.App("formulation-base-model-comparison")
image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}")
    .env({"HF_HOME": "/cache/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
cache = modal.Volume.from_name("formulation-hf-cache", create_if_missing=True, version=2)
runs = modal.Volume.from_name("halo-runs", version=2)


@app.function(
    image=image,
    gpu="H100",
    timeout=3 * 3600,
    volumes={"/cache": cache, "/mnt/halo": runs},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def generate(
    model: str, conversations: list[list[dict]], revision: str | None, no_empty_thought: bool = False
) -> list[dict]:
    """Greedy completions, one per conversation, with the chat template's thinking switched off."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(model=model, revision=revision, max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_NUM_SEQS)
    sampling = SamplingParams(temperature=0.0, seed=0, max_tokens=MAX_TOKENS)
    if no_empty_thought:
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
        outputs = llm.generate(prompts, sampling)
    else:
        outputs = llm.chat(conversations, sampling, chat_template_kwargs={"enable_thinking": False})
    cache.commit()
    return [
        {
            "text": output.outputs[0].text,
            "finish_reason": output.outputs[0].finish_reason,
            "completion_tokens": len(output.outputs[0].token_ids),
        }
        for output in outputs
    ]


@app.local_entrypoint()
def main(model: str, prompts: str, out: str, revision: str | None = None, no_empty_thought: bool = False) -> None:
    rows = [json.loads(line) for line in Path(prompts).read_text().splitlines()]
    output_path = Path(out)
    keys = [
        {key: row[key] for key in ("id", "problem_id", "set", "paradigm", "sample_id") if key in row} for row in rows
    ]
    if output_path.exists():
        raise FileExistsError(output_path)
    answers = generate.remote(model, [row["messages"] for row in rows], revision, no_empty_thought)
    with output_path.open("x", encoding="utf-8") as stream:
        for key, answer in zip(keys, answers, strict=True):
            stream.write(json.dumps(key | answer) + "\n")
