#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gated_memory.generator import GeneratorConfig, PersonaStreamGenerator
from gated_memory.io import save_episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic multi-session personal-memory data."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--validation", type=int, default=60)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generator = PersonaStreamGenerator(GeneratorConfig())
    counts = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
    }
    manifest: dict[str, object] = {
        "seed": args.seed,
        "generator": "PersonaStreamGenerator",
        "llm_used": False,
        "splits": {},
    }

    for split_index, (split, count) in enumerate(counts.items()):
        episodes = generator.generate_split(
            split, count, args.seed + split_index * 1_000_003
        )
        destination = args.output / f"{split}.jsonl"
        save_episodes(destination, episodes)
        manifest["splits"][split] = {
            "episodes": len(episodes),
            "events": sum(len(episode.events) for episode in episodes),
            "queries": sum(len(episode.queries) for episode in episodes),
            "file": destination.name,
        }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

