from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .schema import Episode


def save_episodes(path: Path, episodes: Iterable[Episode]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode.to_dict(), ensure_ascii=False))
            handle.write("\n")


def load_episodes(path: Path) -> list[Episode]:
    episodes: list[Episode] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                episodes.append(Episode.from_dict(json.loads(line)))
    return episodes

