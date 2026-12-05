"""Rank complete HW4 ablations and build a matched stack / leave-one-out sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import yaml
from scipy.stats import ttest_1samp

ROOT = Path("outputs/nanolm/sweeps")
SWEEPS = Path("nanolm/configs/sweeps")
SEEDS = (1337, 42, 7)
TRAIN_TOKENS = 40_960_000
VAL_TOKENS = 2_097_152
BYTE_CAP = 6_500_000


def load_runs(study: str, variants: list[str]) -> dict:
    result = {}
    for variant in variants:
        result[variant] = {}
        for seed in SEEDS:
            path = ROOT / study / f"{variant}_s{seed}" / "metrics.json"
            if not path.is_file():
                raise SystemExit(f"Missing completed run: {path}")
            run = json.loads(path.read_text())
            if (run["tokens_seen"], run["val_tokens"]) != (TRAIN_TOKENS, VAL_TOKENS):
                raise SystemExit(f"Unmatched training/evaluation budget in {path}")
            result[variant][seed] = run
    devices = {run["device"] for rows in result.values() for run in rows.values()}
    if len(devices) != 1:
        raise SystemExit(f"Unmatched device or precision across runs: {devices}")
    return result


def compare(result: dict, control: str) -> list[dict]:
    rows = []
    for variant, runs in result.items():
        for metric in ("val_bpb", "quant_val_bpb"):
            scores = [runs[seed][metric] for seed in SEEDS]
            diffs = [runs[seed][metric] - result[control][seed][metric] for seed in SEEDS]
            spread = stdev(diffs)
            p = (float(ttest_1samp(diffs, 0).pvalue) if spread else
                 (1.0 if mean(diffs) == 0 else None)) if variant != control else None
            rows.append({
                "variant": variant, "control": control, "metric": metric,
                "mean_bpb": mean(scores), "sample_sd": stdev(scores),
                "delta_1337": diffs[0], "delta_42": diffs[1], "delta_7": diffs[2],
                "paired_mean_delta": mean(diffs), "paired_p": p,
                "max_artifact_bytes": max(run["artifact_bytes"] for run in runs.values()),
            })
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan_stack() -> None:
    spec = yaml.safe_load((SWEEPS / "hw4_ablation.yaml").read_text())
    candidates = {run["name"]: run.get("overrides", {}) for run in spec["runs"]}
    result = load_runs(spec["name"], list(candidates))
    rows = compare(result, "baseline")
    dest = Path("outputs/nanolm/hw4")
    write_table(dest / "ablation_paired.csv", rows)
    eligible = sorted(
        (row for row in rows if row["variant"] != "baseline"
         and row["metric"] == "quant_val_bpb" and row["max_artifact_bytes"] <= BYTE_CAP),
        key=lambda row: (row["mean_bpb"], row["variant"]),
    )
    if len(eligible) < 2:
        raise SystemExit("Fewer than two single changes qualified at the shared int8 export setting.")
    selected = [row["variant"] for row in eligible[:2]]
    combined = {key: value for name in selected for key, value in candidates[name].items()}
    stack = {"name": "hw4_stack", "base": spec["base"], "seeds": list(SEEDS), "runs": [
        {"name": "stack", "overrides": combined},
        *({"name": f"without_{removed}", "overrides": {
            key: value for name in selected if name != removed for key, value in candidates[name].items()
        }} for removed in selected),
    ]}
    path = SWEEPS / "hw4_stack.yaml"
    if path.exists():
        if yaml.safe_load(path.read_text()) != stack:
            raise SystemExit(f"Existing stack plan differs from the measured selection: {path}")
    else:
        path.write_text(yaml.safe_dump(stack, sort_keys=False))
    print(f"Selected {', '.join(selected)} by mean int8 round-trip bpb. Use {path}.")


def summarize_stack() -> None:
    spec = yaml.safe_load((SWEEPS / "hw4_stack.yaml").read_text())
    variants = [row["name"] for row in spec["runs"]]
    result = load_runs(spec["name"], variants)
    singles = load_runs("hw4_ablation", ["baseline", *(v.removeprefix("without_") for v in variants[1:])])
    combined = {**result, "baseline": singles["baseline"]}
    if {r["device"] for runs in combined.values() for r in runs.values()} != {
        r["device"] for runs in singles.values() for r in runs.values()
    }:
        raise SystemExit("The stack runs must match the ablation device and precision.")
    dest = Path("outputs/nanolm/hw4")
    write_table(dest / "stack_paired.csv", compare(combined, "stack"))
    interaction = []
    for metric in ("val_bpb", "quant_val_bpb"):
        for seed in SEEDS:
            baseline = singles["baseline"][seed][metric]
            additive = baseline + sum(runs[seed][metric] - baseline
                                      for name, runs in singles.items() if name != "baseline")
            actual = result["stack"][seed][metric]
            interaction.append({"metric": metric, "seed": seed, "additive_prediction": additive,
                                "measured_stack": actual, "interaction_bpb": actual - additive})
    write_table(dest / "stack_interactions.csv", interaction)


def leaderboard() -> None:
    records = {}
    for seed in SEEDS:
        directory = ROOT / "hw4_stack" / f"stack_s{seed}"
        record = json.loads((directory / "compress.json").read_text())
        if record["eval_tokens"] != VAL_TOKENS or record["quant_stride"] != 128:
            raise SystemExit(f"Different compression evaluation protocol in {directory}")
        records[seed] = {(q["bits"], q["compressor"]): q for q in record["quant"]}
    rows = []
    for bits, compressor in sorted(set.intersection(*(set(record) for record in records.values())), reverse=True):
        paired = [records[seed][bits, compressor] for seed in SEEDS]
        bpb = [row["bpb"] for row in paired]
        rows.append({
            "bits": bits, "compressor": compressor,
            "mean_bpb": mean(bpb), "sample_sd": stdev(bpb),
            "mean_quantization_gap_bpb": mean(row["gap"] for row in paired),
            "mean_weights_bytes": mean(row["bytes"] for row in paired),
            "max_artifact_bytes": max(row["artifact_bytes"] for row in paired),
            "all_seeds_fit": all(row["artifact_bytes"] <= BYTE_CAP for row in paired),
        })
    dest = Path("outputs/nanolm/hw4")
    write_table(dest / "compression.csv", rows)
    eligible = [row for row in rows if row["all_seeds_fit"]]
    if not eligible:
        raise SystemExit("No common quantization setting fits the 6.5 MB limit for all three seeds.")
    best = min(eligible, key=lambda row: (row["mean_bpb"], row["max_artifact_bytes"]))
    stack = yaml.safe_load((SWEEPS / "hw4_stack.yaml").read_text())["runs"][0]["overrides"]
    path = Path("nanolm/configs/laptop/HW4_final.yaml")
    config = {
        "defaults": ["L5_golf_mini.yaml"], "name": "HW4_final",
        "model": {key.removeprefix("model."): value for key, value in stack.items()},
        "eval": {"sliding_stride": 128},
        "export": {"quant_bits": best["bits"], "compressor": best["compressor"]},
    }
    if path.exists() and yaml.safe_load(path.read_text()) != config:
        raise SystemExit(f"Existing final configuration differs: {path}")
    if not path.exists():
        path.write_text(yaml.safe_dump(config, sort_keys=False))
    write_table(dest / "leaderboard.csv", [{**best, "seeds": "1337,42,7", "stride": 128, "config": path}])
    print(f"Leaderboard: {best['mean_bpb']:.4f} ± {best['sample_sd']:.4f} bpb, "
          f"{best['max_artifact_bytes'] / 1e6:.4f} MB maximum, {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan-stack", "summarize-stack", "leaderboard"))
    args = parser.parse_args()
    {"plan-stack": plan_stack, "summarize-stack": summarize_stack, "leaderboard": leaderboard}[args.stage]()


if __name__ == "__main__":
    main()
