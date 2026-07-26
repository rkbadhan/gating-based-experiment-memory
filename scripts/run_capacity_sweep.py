#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gated_memory.experiment import add_oracle_gap, evaluate_policies
from gated_memory.features import TrainedGate
from gated_memory.io import load_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained retention gates across memory budgets."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test = load_episodes(args.data / "test.jsonl")
    structured_gate = TrainedGate.load(
        args.models / "structured_gate.joblib"
    )
    text_gate_path = args.models / "text_gate.joblib"
    text_gate = (
        TrainedGate.load(text_gate_path)
        if text_gate_path.exists()
        else None
    )
    shuffled_gate = TrainedGate.load(
        args.models / "shuffled_control_gate.joblib"
    )

    policy_names = [
        "random",
        "lru",
        "heuristic",
        "learned_shuffled",
        "learned_structured",
    ]
    if text_gate is not None:
        policy_names.append("learned_text")
    policy_names.append("oracle")
    summaries: list[pd.DataFrame] = []
    for capacity in args.capacities:
        _, summary = evaluate_policies(
            test,
            policy_names,
            capacity=capacity,
            seed=args.seed + capacity,
            structured_gate=structured_gate,
            text_gate=text_gate,
            shuffled_gate=shuffled_gate,
        )
        summary = add_oracle_gap(summary)
        summary.insert(0, "capacity", capacity)
        summaries.append(summary)

    combined = pd.concat(summaries, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output / "capacity_sweep.csv", index=False)

    compact = combined[
        [
            "capacity",
            "policy",
            "source_survival_accuracy",
            "oracle_gap_closed",
        ]
    ]
    lines = [
        "# Memory-capacity sweep",
        "",
        "| Capacity | Policy | Query accuracy | Oracle gap closed |",
        "| ---: | --- | ---: | ---: |",
    ]
    for _, row in compact.iterrows():
        gap = row["oracle_gap_closed"]
        gap_text = "" if pd.isna(gap) else f"{gap:.3f}"
        lines.append(
            f"| {int(row['capacity'])} | {row['policy']} | "
            f"{row['source_survival_accuracy']:.3f} | {gap_text} |"
        )
    (args.output / "capacity_sweep.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(compact.to_string(index=False))


if __name__ == "__main__":
    main()
