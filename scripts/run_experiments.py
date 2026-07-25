#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gated_memory.experiment import (
    add_oracle_gap,
    evaluate_policies,
    write_report,
)
from gated_memory.features import (
    build_training_frame,
    train_structured_gate,
    train_text_gate,
)
from gated_memory.io import load_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train retention gates and compare memory policies."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--skip-text-gate",
        action="store_true",
        help="Skip the text-plus-metadata linear gate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = load_episodes(args.data / "train.jsonl")
    validation = load_episodes(args.data / "validation.jsonl")
    test = load_episodes(args.data / "test.jsonl")

    training_frame = build_training_frame(
        train, checkpoint_stride=2, seed=args.seed
    )
    structured_gate = train_structured_gate(training_frame, seed=args.seed)
    shuffled_frame = training_frame.copy()
    shuffled_frame["target_utility"] = np.random.default_rng(
        args.seed
    ).permutation(shuffled_frame["target_utility"].to_numpy())
    shuffled_gate = train_structured_gate(
        shuffled_frame, seed=args.seed + 1
    )
    shuffled_gate.mode = "shuffled"
    text_gate = (
        None
        if args.skip_text_gate
        else train_text_gate(training_frame, seed=args.seed)
    )

    args.output.mkdir(parents=True, exist_ok=True)
    structured_gate.save(args.output / "structured_gate.joblib")
    shuffled_gate.save(args.output / "shuffled_control_gate.joblib")
    if text_gate is not None:
        text_gate.save(args.output / "text_gate.joblib")

    policy_names = [
        "random",
        "fifo",
        "lru",
        "fixed_decay",
        "heuristic",
        "learned_shuffled",
        "learned_structured",
    ]
    if text_gate is not None:
        policy_names.append("learned_text")
    policy_names.append("oracle")

    validation_per_episode, validation_summary = evaluate_policies(
        validation,
        policy_names,
        capacity=args.capacity,
        seed=args.seed,
        structured_gate=structured_gate,
        text_gate=text_gate,
        shuffled_gate=shuffled_gate,
    )
    test_per_episode, test_summary = evaluate_policies(
        test,
        policy_names,
        capacity=args.capacity,
        seed=args.seed + 31,
        structured_gate=structured_gate,
        text_gate=text_gate,
        shuffled_gate=shuffled_gate,
    )

    validation_summary = add_oracle_gap(validation_summary)
    test_summary = add_oracle_gap(test_summary)
    validation_per_episode.to_csv(
        args.output / "validation_per_episode.csv", index=False
    )
    validation_summary.to_csv(
        args.output / "validation_summary.csv", index=False
    )
    test_per_episode.to_csv(
        args.output / "test_per_episode.csv", index=False
    )
    test_summary.to_csv(args.output / "test_summary.csv", index=False)
    write_report(
        test_summary,
        args.output / "report.md",
        capacity=args.capacity,
        train_rows=len(training_frame),
    )
    run_manifest = {
        "capacity": args.capacity,
        "seed": args.seed,
        "training_episodes": len(train),
        "validation_episodes": len(validation),
        "test_episodes": len(test),
        "training_rows": len(training_frame),
        "policies": policy_names,
        "llm_used": False,
    }
    (args.output / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8"
    )
    print(test_summary.to_string(index=False))


if __name__ == "__main__":
    main()
