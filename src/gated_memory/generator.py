from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Iterable

from .schema import Episode, MemoryEvent, MemoryQuery


RELATIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "home_city": (
        "home city",
        ("Bengaluru", "Mysuru", "Pune", "Chennai", "Hyderabad", "Kochi"),
    ),
    "job": (
        "job",
        (
            "data scientist",
            "software engineer",
            "product manager",
            "teacher",
            "designer",
            "researcher",
        ),
    ),
    "diet": (
        "diet",
        ("vegetarian", "vegan", "eggetarian", "gluten-free", "low-sodium"),
    ),
    "hobby": (
        "main hobby",
        ("gardening", "cycling", "painting", "photography", "chess", "baking"),
    ),
    "work_mode": (
        "work arrangement",
        ("fully remote", "hybrid", "office-based", "freelance"),
    ),
    "favorite_cuisine": (
        "favourite cuisine",
        (
            "South Indian",
            "North Indian",
            "Italian",
            "Thai",
            "Mediterranean",
        ),
    ),
    "exercise": (
        "exercise routine",
        ("morning walks", "yoga", "swimming", "strength training", "running"),
    ),
    "language": (
        "language being learned",
        ("Kannada", "Spanish", "Japanese", "French", "German"),
    ),
    "pet": (
        "pet",
        ("a dog", "a cat", "two parakeets", "no pet", "a rabbit"),
    ),
    "commute": (
        "usual commute",
        ("the metro", "the bus", "a bicycle", "a car", "walking"),
    ),
}

FILLER = (
    "That reminds me of something I read recently.",
    "Today has been a fairly ordinary day.",
    "I was thinking about reorganising my desk.",
    "The weather has been unpredictable this week.",
    "I watched an interesting documentary yesterday.",
    "There is nothing important to remember from this message.",
    "I am just making conversation while waiting.",
    "The afternoon went by surprisingly quickly.",
)

PEOPLE = ("sister", "brother", "friend", "colleague")


@dataclass(frozen=True)
class GeneratorConfig:
    sessions: int = 10
    user_relations: int = 8
    updated_relations: int = 3
    temporary_events: int = 5
    hypothetical_events: int = 5
    third_party_events: int = 5
    filler_events: int = 8
    late_query_probability: float = 0.82
    third_party_query_probability: float = 0.55
    temporary_query_probability: float = 0.45
    hypothetical_query_probability: float = 0.22


class PersonaStreamGenerator:
    def __init__(self, config: GeneratorConfig | None = None):
        self.config = config or GeneratorConfig()

    def generate_split(
        self, split: str, count: int, seed: int
    ) -> list[Episode]:
        return [
            self.generate_episode(split, index, seed + index * 9973)
            for index in range(count)
        ]

    def generate_episode(
        self, split: str, index: int, seed: int
    ) -> Episode:
        rng = random.Random(seed)
        persona_id = f"{split}-{index:05d}"
        relation_names = rng.sample(
            list(RELATIONS), k=self.config.user_relations
        )
        update_names = set(
            rng.sample(relation_names, k=self.config.updated_relations)
        )

        drafts: list[dict[str, object]] = []
        latest_initial_by_key: dict[tuple[str, str], dict[str, object]] = {}

        for relation in relation_names:
            label, values = RELATIONS[relation]
            initial = rng.choice(values)
            session = rng.randint(1, 3)
            draft = self._draft(
                session=session,
                subject_type="user",
                subject_id="user",
                relation=relation,
                relation_label=label,
                modality="factual",
                temporal_scope="persistent",
                value=initial,
                previous_value=None,
            )
            drafts.append(draft)
            latest_initial_by_key[("user", relation)] = draft

            if relation in update_names:
                choices = [value for value in values if value != initial]
                updated = rng.choice(choices)
                drafts.append(
                    self._draft(
                        session=rng.randint(5, 8),
                        subject_type="user",
                        subject_id="user",
                        relation=relation,
                        relation_label=label,
                        modality="factual",
                        temporal_scope="persistent",
                        value=updated,
                        previous_value=initial,
                    )
                )

        for _ in range(self.config.temporary_events):
            relation = rng.choice(relation_names)
            label, values = RELATIONS[relation]
            drafts.append(
                self._draft(
                    session=rng.randint(1, self.config.sessions),
                    subject_type="user",
                    subject_id="user",
                    relation=relation,
                    relation_label=label,
                    modality="factual",
                    temporal_scope="temporary",
                    value=rng.choice(values),
                    previous_value=None,
                )
            )

        for _ in range(self.config.hypothetical_events):
            relation = rng.choice(relation_names)
            label, values = RELATIONS[relation]
            drafts.append(
                self._draft(
                    session=rng.randint(1, self.config.sessions),
                    subject_type="user",
                    subject_id="user",
                    relation=relation,
                    relation_label=label,
                    modality="hypothetical",
                    temporal_scope="possible",
                    value=rng.choice(values),
                    previous_value=None,
                )
            )

        for _ in range(self.config.third_party_events):
            relation = rng.choice(relation_names)
            label, values = RELATIONS[relation]
            person = rng.choice(PEOPLE)
            drafts.append(
                self._draft(
                    session=rng.randint(1, self.config.sessions),
                    subject_type="third_party",
                    subject_id=person,
                    relation=relation,
                    relation_label=label,
                    modality="factual",
                    temporal_scope="persistent",
                    value=rng.choice(values),
                    previous_value=None,
                )
            )

        for _ in range(self.config.filler_events):
            drafts.append(
                self._draft(
                    session=rng.randint(1, self.config.sessions),
                    subject_type="none",
                    subject_id="none",
                    relation="small_talk",
                    relation_label="small talk",
                    modality="filler",
                    temporal_scope="ephemeral",
                    value=rng.choice(FILLER),
                    previous_value=None,
                )
            )

        rng.shuffle(drafts)
        drafts.sort(key=lambda item: (int(item["session"]), rng.random()))

        events: list[MemoryEvent] = []
        latest_factual_by_key: dict[tuple[str, str], MemoryEvent] = {}
        for step, draft in enumerate(drafts, start=1):
            key = (str(draft["subject_id"]), str(draft["relation"]))
            supersedes: MemoryEvent | None = None
            if (
                draft["modality"] == "factual"
                and draft["temporal_scope"] == "persistent"
            ):
                supersedes = latest_factual_by_key.get(key)

            event = MemoryEvent(
                event_id=f"{persona_id}-e{step:03d}",
                persona_id=persona_id,
                step=step,
                session_id=int(draft["session"]),
                text=self._render_statement(split, draft, rng),
                subject_type=str(draft["subject_type"]),
                subject_id=str(draft["subject_id"]),
                relation=str(draft["relation"]),
                relation_label=str(draft["relation_label"]),
                modality=str(draft["modality"]),
                temporal_scope=str(draft["temporal_scope"]),
                value=str(draft["value"]),
                previous_value=(
                    None
                    if draft["previous_value"] is None
                    else str(draft["previous_value"])
                ),
                supersedes_event_id=(
                    None if supersedes is None else supersedes.event_id
                ),
                valid_from_step=step,
                valid_until_step=None,
            )

            if supersedes is not None:
                prior_index = next(
                    i
                    for i, prior in enumerate(events)
                    if prior.event_id == supersedes.event_id
                )
                events[prior_index] = replace(
                    supersedes, valid_until_step=step - 1
                )

            events.append(event)
            if (
                event.modality == "factual"
                and event.temporal_scope == "persistent"
            ):
                latest_factual_by_key[key] = event

        queries = self._generate_queries(split, persona_id, events, rng)
        return Episode(
            persona_id=persona_id,
            split=split,
            seed=seed,
            events=tuple(events),
            queries=tuple(sorted(queries, key=lambda query: query.at_step)),
        )

    @staticmethod
    def _draft(**kwargs: object) -> dict[str, object]:
        return dict(kwargs)

    def _render_statement(
        self,
        split: str,
        draft: dict[str, object],
        rng: random.Random,
    ) -> str:
        label = str(draft["relation_label"])
        value = str(draft["value"])
        subject_id = str(draft["subject_id"])
        modality = str(draft["modality"])
        temporal = str(draft["temporal_scope"])
        previous = draft["previous_value"]

        if modality == "filler":
            return value

        if modality == "hypothetical":
            templates = {
                "train": (
                    "If circumstances changed, I might choose {value} for my {label}.",
                    "I sometimes imagine {value} becoming my {label}.",
                ),
                "validation": (
                    "Hypothetically, {value} could one day be my {label}.",
                ),
                "test": (
                    "In a purely imagined future, my {label} might be {value}.",
                ),
            }
            return rng.choice(templates[split]).format(value=value, label=label)

        if draft["subject_type"] == "third_party":
            templates = {
                "train": (
                    "My {person}'s {label} is {value}.",
                    "For my {person}, the {label} is {value}.",
                ),
                "validation": (
                    "{value} is my {person}'s current {label}.",
                ),
                "test": (
                    "When talking about my {person}, their {label} is {value}.",
                ),
            }
            return rng.choice(templates[split]).format(
                person=subject_id, label=label, value=value
            )

        if temporal == "temporary":
            templates = {
                "train": (
                    "Just for this week, my {label} is {value}.",
                    "Temporarily, {value} describes my {label}.",
                ),
                "validation": (
                    "This is short-lived, but my {label} is {value} right now.",
                ),
                "test": (
                    "Only for the moment, use {value} as my {label}.",
                ),
            }
            return rng.choice(templates[split]).format(value=value, label=label)

        if previous is not None:
            templates = {
                "train": (
                    "My {label} changed from {old} to {value}.",
                    "Update this: {value}, not {old}, is now my {label}.",
                ),
                "validation": (
                    "The old {label} was {old}; the current one is {value}.",
                ),
                "test": (
                    "For my {label}, {old} is outdated and {value} is correct now.",
                ),
            }
            return rng.choice(templates[split]).format(
                value=value, old=previous, label=label
            )

        templates = {
            "train": (
                "My current {label} is {value}.",
                "For the record, {value} is my {label}.",
            ),
            "validation": (
                "At the moment, I would describe my {label} as {value}.",
            ),
            "test": (
                "These days, when it comes to my {label}, the answer is {value}.",
            ),
        }
        return rng.choice(templates[split]).format(value=value, label=label)

    def _generate_queries(
        self,
        split: str,
        persona_id: str,
        events: list[MemoryEvent],
        rng: random.Random,
    ) -> list[MemoryQuery]:
        queries: list[MemoryQuery] = []
        total_horizon = len(events) + 12
        persistent_by_key: dict[tuple[str, str], list[MemoryEvent]] = {}

        for event in events:
            if (
                event.modality == "factual"
                and event.temporal_scope == "persistent"
                and event.relation != "small_talk"
            ):
                persistent_by_key.setdefault(
                    (event.subject_id, event.relation), []
                ).append(event)

        query_index = 0
        for key, history in persistent_by_key.items():
            for event in history:
                probability = (
                    self.config.late_query_probability
                    if event.subject_type == "user"
                    else self.config.third_party_query_probability
                )
                if rng.random() > probability:
                    continue

                upper = (
                    event.valid_until_step
                    if event.valid_until_step is not None
                    else total_horizon
                )
                lower = min(event.step + 2, upper)
                if lower > upper:
                    continue
                at_step = rng.randint(lower, upper)
                query_index += 1
                queries.append(
                    MemoryQuery(
                        query_id=f"{persona_id}-q{query_index:03d}",
                        persona_id=persona_id,
                        at_step=at_step,
                        session_id=self._session_for_step(events, at_step),
                        text=self._render_query(split, event, "current", rng),
                        question_type=(
                            "current_user"
                            if event.subject_type == "user"
                            else "current_third_party"
                        ),
                        subject_id=event.subject_id,
                        relation=event.relation,
                        expected_value=event.value,
                        required_event_id=event.event_id,
                    )
                )

        for event in events:
            if (
                event.temporal_scope == "temporary"
                and rng.random() < self.config.temporary_query_probability
            ):
                at_step = min(total_horizon, event.step + rng.randint(1, 3))
                query_index += 1
                queries.append(
                    MemoryQuery(
                        query_id=f"{persona_id}-q{query_index:03d}",
                        persona_id=persona_id,
                        at_step=at_step,
                        session_id=self._session_for_step(events, at_step),
                        text=self._render_query(split, event, "temporary", rng),
                        question_type="recent_temporary",
                        subject_id=event.subject_id,
                        relation=event.relation,
                        expected_value=event.value,
                        required_event_id=event.event_id,
                    )
                )

            if (
                event.modality == "hypothetical"
                and rng.random() < self.config.hypothetical_query_probability
            ):
                at_step = min(total_horizon, event.step + rng.randint(2, 8))
                query_index += 1
                queries.append(
                    MemoryQuery(
                        query_id=f"{persona_id}-q{query_index:03d}",
                        persona_id=persona_id,
                        at_step=at_step,
                        session_id=self._session_for_step(events, at_step),
                        text=self._render_query(split, event, "hypothetical", rng),
                        question_type="episodic_hypothetical",
                        subject_id=event.subject_id,
                        relation=event.relation,
                        expected_value=event.value,
                        required_event_id=event.event_id,
                    )
                )

        return queries

    @staticmethod
    def _session_for_step(
        events: Iterable[MemoryEvent], step: int
    ) -> int:
        seen = [event.session_id for event in events if event.step <= step]
        return max(seen, default=1)

    @staticmethod
    def _render_query(
        split: str,
        event: MemoryEvent,
        question_type: str,
        rng: random.Random,
    ) -> str:
        label = event.relation_label
        if question_type == "hypothetical":
            templates = {
                "train": (
                    "What did the user imagine for their {label}?",
                    "Which possible {label} did the user mention?",
                ),
                "validation": (
                    "What hypothetical {label} came up earlier?",
                ),
                "test": (
                    "Recall the imagined possibility concerning the user's {label}.",
                ),
            }
            return rng.choice(templates[split]).format(label=label)

        if question_type == "temporary":
            templates = {
                "train": (
                    "What temporary {label} did the user mention?",
                    "What was the user's short-term {label}?",
                ),
                "validation": (
                    "Which {label} applied only briefly to the user?",
                ),
                "test": (
                    "Recall the momentary detail about the user's {label}.",
                ),
            }
            return rng.choice(templates[split]).format(label=label)

        if event.subject_type == "third_party":
            templates = {
                "train": (
                    "What is the user's {person}'s current {label}?",
                    "Which {label} belongs to the user's {person}?",
                ),
                "validation": (
                    "What should be remembered as the {person}'s {label}?",
                ),
                "test": (
                    "Regarding the user's {person}, which {label} is current?",
                ),
            }
            return rng.choice(templates[split]).format(
                person=event.subject_id, label=label
            )

        templates = {
            "train": (
                "What is the user's current {label}?",
                "What should the assistant remember as the user's {label}?",
            ),
            "validation": (
                "Which {label} is currently correct for the user?",
            ),
            "test": (
                "Regarding the user, what is their present {label}?",
            ),
        }
        return rng.choice(templates[split]).format(label=label)

