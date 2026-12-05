#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export HW4_DEVICE="${HW4_DEVICE:-auto}"
export PYTHONUNBUFFERED=1
mkdir -p outputs/nanolm

{
    "$PYTHON_BIN" -m nanolm.sweep --sweep nanolm/configs/sweeps/hw4_ablation.yaml \
        --set "device=$HW4_DEVICE"
    bash run_hw4_finalize.sh
} 2>&1 | tee -a outputs/nanolm/hw4_pipeline.log
