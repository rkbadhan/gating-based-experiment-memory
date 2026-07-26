#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gated_memory.adaptive_generator import AdaptivePersonaStreamGenerator
from gated_memory.io import save_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate adaptive-utility personal-memory data."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=240)
    parser.add_argument("--validation", type=int, default=60)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--test-seeds", type=int, nargs="+", default=[23, 29, 43]
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generator = AdaptivePersonaStreamGenerator()
    args.output.mkdir(parents=True, exist_ok=True)

    train = generator.generate_split("train", args.train, args.seed)
    validation = generator.generate_split(
        "validation", args.validation, args.seed + 1_000_003
    )
    save_episodes(args.output / "train.jsonl", train)
    save_episodes(args.output / "validation.jsonl", validation)

    manifest: dict[str, object] = {
        "generator": "AdaptivePersonaStreamGenerator",
        "llm_used": False,
        "train_seed": args.seed,
        "train": {
            "episodes": len(train),
            "events": sum(len(episode.events) for episode in train),
            "queries": sum(len(episode.queries) for episode in train),
        },
        "validation": {
            "episodes": len(validation),
            "events": sum(len(episode.events) for episode in validation),
            "queries": sum(len(episode.queries) for episode in validation),
        },
        "test_sets": [],
    }
    for test_seed in args.test_seeds:
        episodes = generator.generate_split("test", args.test, test_seed)
        filename = f"test_seed_{test_seed}.jsonl"
        save_episodes(args.output / filename, episodes)
        manifest["test_sets"].append(
            {
                "seed": test_seed,
                "file": filename,
                "episodes": len(episodes),
                "events": sum(len(episode.events) for episode in episodes),
                "queries": sum(len(episode.queries) for episode in episodes),
            }
        )

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

