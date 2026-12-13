#!/bin/bash
# HF Jobs entry: install whitehalo and the MLflow logger, then run train_grpo_job from the code synced to the bucket.
set -euo pipefail
cd "$(dirname "$0")/../../.."
python -c "from src.posttraining.sft.sft_job import INSTALL_COMMANDS; print('\n'.join(INSTALL_COMMANDS))" | bash -e
exec python -m src.posttraining.grpo.train_grpo_job \
    --model "$GRPO_MODEL" \
    --run-name "$GRPO_RUN_NAME" \
    --init-model "$GRPO_INIT_MODEL" \
    --dataset "$GRPO_DATASET" \
    --settings "$GRPO_SETTINGS"
