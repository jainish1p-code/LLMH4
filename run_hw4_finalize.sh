#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${HW4_DEVICE:-auto}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/outputs/nanolm/.matplotlib}"

"$python_bin" -m nanolm.hw4 plan-stack
"$python_bin" -m nanolm.sweep --sweep nanolm/configs/sweeps/hw4_stack.yaml --set "device=$device"
"$python_bin" -m nanolm.hw4 summarize-stack
for seed in 1337 42 7; do
    dir="outputs/nanolm/sweeps/hw4_stack/stack_s$seed"
    if [[ ! -s "$dir/compress.json" ]]; then
        "$python_bin" -m nanolm.compress "$dir" --bits 8 6 5 4 --compressors lzma zlib \
            --strides 0 128 --quant-stride 128 --eval-tokens 2097152 --device "$device" --save-artifacts
    fi
done
"$python_bin" -m nanolm.hw4 leaderboard
"$python_bin" -m nanolm.analyze outputs/nanolm/sweeps/hw4_ablation --baseline baseline --metric quant_val_bpb
"$python_bin" -m nanolm.analyze outputs/nanolm/sweeps/hw4_stack --baseline stack --metric quant_val_bpb
