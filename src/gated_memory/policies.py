from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Protocol, Sequence

import pandas as pd

from .features import (
    TrainedGate,
    access_stats,
    discounted_future_utility,
    feature_row,
)
from .schema import Episode, MemoryEvent


@dataclass
class MemoryItem:
    event: MemoryEvent
    inserted_step: int
    last_access_step: int
    access_count: int = 0
    strength: float = 1.0


class RetentionPolicy(Protocol):
    name: str

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        ...


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        return {
            item.event.event_id: self.rng.random() for item in items
        }


class FifoPolicy:
    name = "fifo"

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        return {
            item.event.event_id: float(item.inserted_step) for item in items
        }


class LruPolicy:
    name = "lru"

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        return {
            item.event.event_id: float(item.last_access_step) for item in items
        }


class FixedDecayPolicy:
    name = "fixed_decay"

    def __init__(self, decay: float = 0.92):
        self.decay = decay

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        return {
            item.event.event_id: self.decay
            ** max(0, current_step - item.event.step)
            for item in items
        }


class HeuristicPolicy:
    name = "heuristic"

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        events = [item.event for item in items]
        results: dict[str, float] = {}
        for item in items:
            event = item.event
            same_key_newer = any(
                other.subject_id == event.subject_id
                and other.relation == event.relation
                and other.modality == "factual"
                and other.temporal_scope == "persistent"
                and other.step > event.step
                for other in events
            )
            score = 0.0
            if event.modality == "factual":
                score += 1.4
            if event.temporal_scope == "persistent":
                score += 1.2
            if event.subject_type == "user":
                score += 0.6
            if event.subject_type == "third_party":
                score += 0.2
            if event.modality == "hypothetical":
                score -= 0.6
            if event.temporal_scope in {"temporary", "ephemeral"}:
                score -= 0.8
            if same_key_newer:
                score -= 2.0
            score += 0.45 * math.log1p(item.access_count)
            score -= 0.025 * max(0, current_step - event.step)
            results[event.event_id] = score
        return results


class OraclePolicy:
    name = "oracle"

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        return {
            item.event.event_id: discounted_future_utility(
                episode, item.event.event_id, current_step
            )
            + 1e-6 * item.event.step
            for item in items
        }


class LearnedGatePolicy:
    def __init__(self, gate: TrainedGate):
        self.gate = gate
        self.name = f"learned_{gate.mode}"

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        events = [item.event for item in items]
        rows: list[dict[str, object]] = []
        for item in items:
            row = feature_row(
                item.event,
                current_step=current_step,
                visible_events=events,
                access_count=item.access_count,
                time_since_access=current_step - item.last_access_step,
            )
            rows.append(row)
        predictions = self.gate.predict(pd.DataFrame(rows))
        return {
            item.event.event_id: float(prediction)
            for item, prediction in zip(items, predictions, strict=True)
        }


def policy_factory(
    name: str,
    seed: int,
    structured_gate: TrainedGate | None = None,
    text_gate: TrainedGate | None = None,
    shuffled_gate: TrainedGate | None = None,
) -> RetentionPolicy:
    if name == "random":
        return RandomPolicy(seed)
    if name == "fifo":
        return FifoPolicy()
    if name == "lru":
        return LruPolicy()
    if name == "fixed_decay":
        return FixedDecayPolicy()
    if name == "heuristic":
        return HeuristicPolicy()
    if name == "oracle":
        return OraclePolicy()
    if name == "learned_structured" and structured_gate is not None:
        return LearnedGatePolicy(structured_gate)
    if name == "learned_text" and text_gate is not None:
        return LearnedGatePolicy(text_gate)
    if name == "learned_shuffled" and shuffled_gate is not None:
        return LearnedGatePolicy(shuffled_gate)
    raise ValueError(f"Unsupported or unavailable policy: {name}")
