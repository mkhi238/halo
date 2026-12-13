#!/bin/bash
# HF Jobs entry: install whitehalo and the MLflow logger, then run train_job from the code synced to the bucket.
set -euo pipefail
cd "$(dirname "$0")/../../.."
python -c "from src.posttraining.sft.sft_job import INSTALL_COMMANDS; print('\n'.join(INSTALL_COMMANDS))" | bash -e
exec python -m src.posttraining.sft.train_job --model "$SFT_MODEL" --run-name "$SFT_RUN_NAME" --settings "$SFT_SETTINGS"
