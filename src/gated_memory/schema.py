from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MemoryEvent:
    """One observed conversation event plus hidden evaluation truth."""

    event_id: str
    persona_id: str
    step: int
    session_id: int
    text: str

    # Controller-visible semantic metadata in the structured experiment.
    subject_type: str
    subject_id: str
    relation: str
    relation_label: str
    modality: str
    temporal_scope: str

    # Hidden truth. Policies must not access these fields except Oracle.
    value: str
    previous_value: str | None
    supersedes_event_id: str | None
    valid_from_step: int
    valid_until_step: int | None

    def visible_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "persona_id": self.persona_id,
            "step": self.step,
            "session_id": self.session_id,
            "text": self.text,
            "subject_type": self.subject_type,
            "subject_id": self.subject_id,
            "relation": self.relation,
            "relation_label": self.relation_label,
            "modality": self.modality,
            "temporal_scope": self.temporal_scope,
        }


@dataclass(frozen=True)
class MemoryQuery:
    """A delayed question with deterministic hidden verification fields."""

    query_id: str
    persona_id: str
    at_step: int
    session_id: int
    text: str
    question_type: str
    subject_id: str
    relation: str
    expected_value: str
    required_event_id: str


@dataclass(frozen=True)
class Episode:
    persona_id: str
    split: str
    seed: int
    events: tuple[MemoryEvent, ...]
    queries: tuple[MemoryQuery, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "split": self.split,
            "seed": self.seed,
            "events": [asdict(event) for event in self.events],
            "queries": [asdict(query) for query in self.queries],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Episode":
        return cls(
            persona_id=value["persona_id"],
            split=value["split"],
            seed=int(value["seed"]),
            events=tuple(MemoryEvent(**event) for event in value["events"]),
            queries=tuple(MemoryQuery(**query) for query in value["queries"]),
            metadata=dict(value.get("metadata", {})),
        )
