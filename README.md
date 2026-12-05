# Homework 4 · Laptop Parameter Golf

[Final report (PDF)](HW4_report.pdf) · [Leaderboard](outputs/nanolm/hw4/leaderboard.csv) · [Final config](nanolm/configs/laptop/HW4_final.yaml)

| Final stack | Validation bpb (mean ± sample SD) | Largest artifact | Export |
|---|---:|---:|---|
| L5 + LeakyReLU² + value residual | 1.5778 ± 0.0037 | 6.1159 MB | int8, zlib, stride 128 |

The results come from 21 Jetstream2 CUDA runs. Every run used 40,960,000 training tokens and the same 2,097,152 validation targets. The repository includes the resolved configs and metrics, [paired ablations](outputs/nanolm/hw4/ablation_paired.csv), [leave-one-out comparisons](outputs/nanolm/hw4/stack_paired.csv), [compression table](outputs/nanolm/hw4/compression.csv), and plotting code.

## Reproduce the studies

Use a separate checkout with an empty `outputs/` directory for fresh training. Install `requirements.txt` in a `.venv` with a CUDA-enabled PyTorch build, then run:

```bash
.venv/bin/python -m nanolm.prepare --golf-shards 1 --dest data/golf
.venv/bin/python -m pytest nanolm/tests -q
PYTORCH_ALLOC_CONF=expandable_segments:False HW4_DEVICE=cuda bash run_hw4.sh
```

The [course tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-4--final-project--parameter-golf-on-a-laptop-parts-45) describes the assignment and L5 baseline. The final leaderboard uses three matched seeds (1337, 42, 7) and reports maximum compressed size including counted model code.
