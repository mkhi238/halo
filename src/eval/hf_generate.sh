#!/bin/bash
# HF Jobs entry: answer a prompt file with vLLM from the code synced to the bucket; EVAL_FLAGS holds extra flags.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC2086
exec python3 -m src.eval.vllm_answers --model "$EVAL_MODEL" --prompts "$EVAL_PROMPTS" --out "$EVAL_OUT" \
    --local-copy /tmp/model $EVAL_FLAGS
