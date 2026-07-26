#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gated_memory.adaptive import (
    AdaptiveLearnedPolicy,
    collect_rollout_frame,
    default_behavior_builders,
    evaluate_adaptive_policies,
    summarize_adaptive_evaluation,
    train_adaptive_gate,
)
from gated_memory.generator import RELATIONS
from gated_memory.io import load_episodes
from gated_memory.policies import (
    HeuristicPolicy,
    LruPolicy,
    OraclePolicy,
    RandomPolicy,
)
from gated_memory.recurrent import NumpyLSTMDemandModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the adaptive-utility gated-memory experiment."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=5)
    parser.add_argument("--warmup-sessions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lstm-epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def _sample_combined_frame(
    frames: list[pd.DataFrame],
    limit: int,
    seed: int,
) -> pd.DataFrame:
    frame = pd.concat(frames, ignore_index=True)
    if len(frame) <= limit:
        return frame.sample(frac=1.0, random_state=seed)
    positive = frame[frame["target_utility"] > 0]
    negative = frame[frame["target_utility"] <= 0]
    positive_limit = min(len(positive), limit // 2)
    negative_limit = min(len(negative), limit - positive_limit)
    return pd.concat(
        [
            positive.sample(positive_limit, random_state=seed),
            negative.sample(negative_limit, random_state=seed),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=seed)


def _learned_builder(gate, relations, recurrent_model=None):
    return lambda episode, seed: AdaptiveLearnedPolicy(
        episode,
        gate,
        relations,
        recurrent_model=recurrent_model,
    )


def _policy_builders(
    static_gate,
    history_gate,
    lstm_gate,
    relations,
    recurrent_model,
):
    return {
        "random": lambda episode, seed: RandomPolicy(seed),
        "lru": lambda episode, seed: LruPolicy(),
        "heuristic": lambda episode, seed: HeuristicPolicy(),
        "adaptive_static": _learned_builder(static_gate, relations),
        "adaptive_history": _learned_builder(history_gate, relations),
        "adaptive_lstm": _learned_builder(
            lstm_gate, relations, recurrent_model
        ),
        "oracle": lambda episode, seed: OraclePolicy(),
    }


def _write_markdown_table(
    frame: pd.DataFrame, columns: list[str]
) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame[columns].iterrows():
        rendered = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                rendered.append("" if np.isnan(value) else f"{value:.3f}")
            else:
                rendered.append(str(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return lines


def _slice_summary(query_metrics: pd.DataFrame) -> pd.DataFrame:
    slices = {
        "all_queries": pd.Series(True, index=query_metrics.index),
        "current_user": query_metrics["question_type"].eq("current_user"),
        "long_delay_current": (
            query_metrics["question_type"].eq("current_user")
            & query_metrics["delay"].ge(11)
        ),
        "pre_shift_current": (
            query_metrics["question_type"].eq("current_user")
            & query_metrics["phase"].eq("pre_shift")
        ),
        "post_shift_current": (
            query_metrics["question_type"].eq("current_user")
            & query_metrics["phase"].eq("post_shift")
        ),
    }
    rows: list[dict[str, object]] = []
    for slice_name, mask in slices.items():
        for policy, group in query_metrics[mask].groupby("policy"):
            rows.append(
                {
                    "slice": slice_name,
                    "policy": policy,
                    "source_survival_accuracy": group["success"].mean(),
                    "queries": len(group),
                }
            )
    return pd.DataFrame(rows)


def _paired_differences(
    episode_metrics: pd.DataFrame,
    seed: int,
    samples: int = 10_000,
) -> pd.DataFrame:
    paired = episode_metrics.pivot_table(
        index=["data_seed", "persona_id"],
        columns="policy",
        values="source_survival_accuracy",
    )
    comparisons = (
        ("adaptive_history", "heuristic"),
        ("adaptive_lstm", "heuristic"),
        ("adaptive_history", "adaptive_lstm"),
        ("adaptive_history", "adaptive_static"),
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for first, second in comparisons:
        difference = (paired[first] - paired[second]).to_numpy(float)
        indices = rng.integers(
            0, len(difference), size=(samples, len(difference))
        )
        bootstrap = difference[indices].mean(axis=1)
        rows.append(
            {
                "first_policy": first,
                "second_policy": second,
                "mean_paired_difference": difference.mean(),
                "bootstrap_ci_low": np.quantile(bootstrap, 0.025),
                "bootstrap_ci_high": np.quantile(bootstrap, 0.975),
                "paired_episodes": len(difference),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    train = load_episodes(args.data / "train.jsonl")
    validation = load_episodes(args.data / "validation.jsonl")
    test_paths = sorted(args.data.glob("test_seed_*.jsonl"))
    if not test_paths:
        raise FileNotFoundError("No test_seed_*.jsonl files found")

    relations = list(RELATIONS)
    recurrent_model = NumpyLSTMDemandModel(
        relations, hidden_size=16, seed=args.seed
    )
    lstm_losses = recurrent_model.fit(
        train,
        epochs=args.lstm_epochs,
        learning_rate=0.004,
        seed=args.seed,
        validation_episodes=validation,
        patience=8,
    )
    validation_cross_entropy = recurrent_model.evaluate_cross_entropy(
        validation
    )

    base_frame = collect_rollout_frame(
        train,
        default_behavior_builders(),
        capacity=args.capacity,
        relation_order=relations,
        recurrent_model=recurrent_model,
        max_rows=110_000,
        seed=args.seed,
        warmup_sessions=args.warmup_sessions,
    )
    provisional = {
        mode: train_adaptive_gate(
            base_frame,
            mode=mode,
            hidden_size=recurrent_model.hidden_size,
            seed=args.seed + index,
            max_iter=60,
        )
        for index, mode in enumerate(
            ("adaptive_static", "adaptive_history", "adaptive_lstm")
        )
    }

    learned_behaviors = [
        _learned_builder(provisional["adaptive_static"], relations),
        _learned_builder(provisional["adaptive_history"], relations),
        _learned_builder(
            provisional["adaptive_lstm"], relations, recurrent_model
        ),
    ]
    dagger_frame = collect_rollout_frame(
        train,
        learned_behaviors,
        capacity=args.capacity,
        relation_order=relations,
        recurrent_model=recurrent_model,
        max_rows=90_000,
        seed=args.seed + 101,
        warmup_sessions=args.warmup_sessions,
    )
    combined_frame = _sample_combined_frame(
        [base_frame, dagger_frame], limit=150_000, seed=args.seed
    )
    gates = {
        mode: train_adaptive_gate(
            combined_frame,
            mode=mode,
            hidden_size=recurrent_model.hidden_size,
            seed=args.seed + 1000 + index,
            max_iter=100,
        )
        for index, mode in enumerate(
            ("adaptive_static", "adaptive_history", "adaptive_lstm")
        )
    }
    builders = _policy_builders(
        gates["adaptive_static"],
        gates["adaptive_history"],
        gates["adaptive_lstm"],
        relations,
        recurrent_model,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    recurrent_model.save(args.output / "demand_lstm.npz")
    for mode, gate in gates.items():
        gate.save(args.output / f"{mode}.joblib")

    all_episode_metrics: list[pd.DataFrame] = []
    all_query_metrics: list[pd.DataFrame] = []
    per_seed_summaries: list[pd.DataFrame] = []
    per_seed_delay: list[pd.DataFrame] = []
    for path in test_paths:
        data_seed = int(path.stem.rsplit("_", 1)[1])
        episodes = load_episodes(path)
        evaluation = evaluate_adaptive_policies(
            episodes,
            builders,
            capacity=args.capacity,
            seed=args.seed + data_seed,
            warmup_sessions=args.warmup_sessions,
            workers=args.workers,
        )
        evaluation.episode_metrics.insert(0, "data_seed", data_seed)
        evaluation.query_metrics.insert(0, "data_seed", data_seed)
        summary, delay = summarize_adaptive_evaluation(
            evaluation, seed=args.seed + data_seed
        )
        summary.insert(0, "data_seed", data_seed)
        delay.insert(0, "data_seed", data_seed)
        all_episode_metrics.append(evaluation.episode_metrics)
        all_query_metrics.append(evaluation.query_metrics)
        per_seed_summaries.append(summary)
        per_seed_delay.append(delay)

    episode_metrics = pd.concat(all_episode_metrics, ignore_index=True)
    query_metrics = pd.concat(all_query_metrics, ignore_index=True)
    per_seed_summary = pd.concat(per_seed_summaries, ignore_index=True)
    per_seed_delay_summary = pd.concat(per_seed_delay, ignore_index=True)

    combined_evaluation = type(
        "CombinedEvaluation",
        (),
        {
            "episode_metrics": episode_metrics.drop(
                columns=["data_seed"]
            ),
            "query_metrics": query_metrics.drop(columns=["data_seed"]),
        },
    )()
    combined_summary, combined_delay = summarize_adaptive_evaluation(
        combined_evaluation, seed=args.seed
    )
    slice_summary = _slice_summary(query_metrics)
    paired_differences = _paired_differences(
        episode_metrics, seed=args.seed
    )

    episode_metrics.to_csv(
        args.output / "adaptive_episode_metrics.csv", index=False
    )
    query_metrics.to_csv(
        args.output / "adaptive_query_metrics.csv", index=False
    )
    per_seed_summary.to_csv(
        args.output / "adaptive_per_seed_summary.csv", index=False
    )
    per_seed_delay_summary.to_csv(
        args.output / "adaptive_per_seed_delay.csv", index=False
    )
    combined_summary.to_csv(
        args.output / "adaptive_combined_summary.csv", index=False
    )
    combined_delay.to_csv(
        args.output / "adaptive_delay_summary.csv", index=False
    )
    slice_summary.to_csv(
        args.output / "adaptive_slice_summary.csv", index=False
    )
    paired_differences.to_csv(
        args.output / "adaptive_paired_differences.csv", index=False
    )

    adaptation = (
        query_metrics[query_metrics["sessions_from_shift"] >= 0]
        .assign(
            adaptation_window=lambda frame: frame[
                "sessions_from_shift"
            ].clip(upper=3)
        )
        .groupby(["policy", "adaptation_window"], as_index=False)
        .agg(
            source_survival_accuracy=("success", "mean"),
            queries=("success", "size"),
        )
    )
    adaptation.to_csv(
        args.output / "adaptive_shift_recovery.csv", index=False
    )

    report_columns = [
        "policy",
        "source_survival_accuracy",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "oracle_lru_gap_closed",
        "oracle_heuristic_gap_closed",
    ]
    lines = [
        "# Adaptive-utility gated memory results",
        "",
        f"- Capacity: **{args.capacity}**",
        f"- Warm-up sessions: **{args.warmup_sessions}**",
        f"- Train episodes: **{len(train)}**",
        f"- Base rollout rows: **{len(base_frame):,}**",
        f"- DAgger rollout rows: **{len(dagger_frame):,}**",
        f"- Final training rows: **{len(combined_frame):,}**",
        f"- Test generation seeds: **{', '.join(path.stem.rsplit('_', 1)[1] for path in test_paths)}**",
        f"- LSTM validation cross-entropy: **{validation_cross_entropy:.3f}**",
        "",
        "## Combined policy comparison",
        "",
        *_write_markdown_table(combined_summary, report_columns),
        "",
        "## Paired policy differences",
        "",
        *_write_markdown_table(
            paired_differences,
            [
                "first_policy",
                "second_policy",
                "mean_paired_difference",
                "bootstrap_ci_low",
                "bootstrap_ci_high",
            ],
        ),
        "",
        "## Current-fact slices",
        "",
        *_write_markdown_table(
            slice_summary[
                slice_summary["policy"].isin(
                    [
                        "lru",
                        "heuristic",
                        "adaptive_static",
                        "adaptive_history",
                        "adaptive_lstm",
                        "oracle",
                    ]
                )
            ],
            [
                "slice",
                "policy",
                "source_survival_accuracy",
                "queries",
            ],
        ),
        "",
        "## Delay-stratified results",
        "",
        *_write_markdown_table(
            combined_delay,
            [
                "policy",
                "delay_bin",
                "source_survival_accuracy",
                "queries",
            ],
        ),
        "",
        "This experiment measures required-source survival, not final LLM answer accuracy.",
    ]
    (args.output / "adaptive_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (args.output / "adaptive_run_manifest.json").write_text(
        json.dumps(
            {
                "capacity": args.capacity,
                "warmup_sessions": args.warmup_sessions,
                "seed": args.seed,
                "lstm_epochs": args.lstm_epochs,
                "lstm_train_loss_first": lstm_losses[0],
                "lstm_train_loss_last": lstm_losses[-1],
                "lstm_epochs_completed": len(lstm_losses),
                "lstm_best_epoch": recurrent_model.best_epoch,
                "lstm_validation_cross_entropy": validation_cross_entropy,
                "train_episodes": len(train),
                "validation_episodes": len(validation),
                "test_files": [path.name for path in test_paths],
                "base_rollout_rows": len(base_frame),
                "dagger_rollout_rows": len(dagger_frame),
                "final_training_rows": len(combined_frame),
                "llm_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(combined_summary.to_string(index=False))


if __name__ == "__main__":
    main()
