from __future__ import annotations

from dataclasses import dataclass, replace
import random

from .generator import GeneratorConfig, PersonaStreamGenerator, RELATIONS
from .schema import Episode, MemoryEvent, MemoryQuery


@dataclass(frozen=True)
class AdaptiveGeneratorConfig:
    sessions: int = 12
    questions_per_session: int = 3
    shift_session_min: int = 6
    shift_session_max: int = 8
    focused_topics: int = 3
    focused_mass: float = 0.82
    exploration_probability: float = 0.18
    non_current_query_probability: float = 0.15
    refresh_sessions: tuple[int, ...] = (4, 9)


class AdaptivePersonaStreamGenerator:
    """Persona data whose future utility depends on latent, changing demand."""

    def __init__(self, config: AdaptiveGeneratorConfig | None = None):
        self.config = config or AdaptiveGeneratorConfig()
        base_config = GeneratorConfig(
            sessions=self.config.sessions,
            user_relations=len(RELATIONS),
            updated_relations=4,
            temporary_events=7,
            hypothetical_events=7,
            third_party_events=7,
            filler_events=10,
            # Base queries are discarded; these values are intentionally zero.
            late_query_probability=0.0,
            third_party_query_probability=0.0,
            temporary_query_probability=0.0,
            hypothetical_query_probability=0.0,
        )
        self.base = PersonaStreamGenerator(base_config)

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
        episode = self.base.generate_episode(split, index, seed)
        rng = random.Random(seed ^ 0x5A17C9)
        relations = list(RELATIONS)
        shift_session = rng.randint(
            self.config.shift_session_min,
            self.config.shift_session_max,
        )
        before_topics = rng.sample(relations, self.config.focused_topics)
        remaining = [
            relation for relation in relations if relation not in before_topics
        ]
        overlap = rng.choice(before_topics)
        after_topics = [overlap] + rng.sample(
            remaining, self.config.focused_topics - 1
        )
        before_weights = self._profile(relations, before_topics)
        after_weights = self._profile(relations, after_topics)

        events = self._add_balanced_refreshes(
            split=split,
            persona_id=episode.persona_id,
            events=list(episode.events),
            rng=rng,
        )
        queries = self._generate_adaptive_queries(
            split=split,
            persona_id=episode.persona_id,
            events=events,
            shift_session=shift_session,
            before_weights=before_weights,
            after_weights=after_weights,
            rng=rng,
        )
        metadata = {
            "adaptive_utility": True,
            "relation_order": relations,
            "shift_session": shift_session,
            "hidden_profile_before": before_weights,
            "hidden_profile_after": after_weights,
            "focused_topics_before": before_topics,
            "focused_topics_after": after_topics,
            "balanced_refresh_sessions": list(
                self.config.refresh_sessions
            ),
        }
        return Episode(
            persona_id=episode.persona_id,
            split=split,
            seed=episode.seed,
            events=tuple(events),
            queries=tuple(sorted(queries, key=lambda item: item.at_step)),
            metadata=metadata,
        )

    def _add_balanced_refreshes(
        self,
        split: str,
        persona_id: str,
        events: list[MemoryEvent],
        rng: random.Random,
    ) -> list[MemoryEvent]:
        """Re-present every durable relation without revealing its demand.

        The first refresh comes after two query sessions, so a controller can
        use observed demand before it must choose among relations. The second
        refresh comes after every possible profile shift, so a previously
        archived relation can re-enter memory. Every relation is refreshed,
        preventing mention frequency from leaking the hidden profile.
        """
        entries: list[dict[str, object]] = [
            {
                "session": event.session_id,
                "tie_breaker": rng.random(),
                "event": event,
                "draft": None,
            }
            for event in events
        ]
        for session in self.config.refresh_sessions:
            for relation, (label, _) in RELATIONS.items():
                candidates = [
                    event
                    for event in events
                    if event.subject_id == "user"
                    and event.relation == relation
                    and event.modality == "factual"
                    and event.temporal_scope == "persistent"
                    and event.session_id <= session
                ]
                current = max(
                    candidates,
                    key=lambda event: (event.session_id, event.step),
                    default=None,
                )
                if current is None:
                    continue
                draft = self.base._draft(
                    session=session,
                    subject_type="user",
                    subject_id="user",
                    relation=relation,
                    relation_label=label,
                    modality="factual",
                    temporal_scope="persistent",
                    value=current.value,
                    previous_value=None,
                )
                entries.append(
                    {
                        "session": session,
                        "tie_breaker": rng.random(),
                        "event": None,
                        "draft": draft,
                    }
                )

        entries.sort(
            key=lambda item: (
                int(item["session"]),
                float(item["tie_breaker"]),
            )
        )
        rebuilt: list[MemoryEvent] = []
        latest_by_key: dict[tuple[str, str], MemoryEvent] = {}
        index_by_id: dict[str, int] = {}
        for step, entry in enumerate(entries, start=1):
            original = entry["event"]
            draft = entry["draft"]
            if isinstance(original, MemoryEvent):
                visible = original
                text = original.text
                value = original.value
                previous_value = original.previous_value
            else:
                assert isinstance(draft, dict)
                visible = None
                text = self.base._render_statement(split, draft, rng)
                value = str(draft["value"])
                previous_value = None

            subject_type = (
                visible.subject_type
                if visible is not None
                else str(draft["subject_type"])
            )
            subject_id = (
                visible.subject_id
                if visible is not None
                else str(draft["subject_id"])
            )
            relation = (
                visible.relation
                if visible is not None
                else str(draft["relation"])
            )
            relation_label = (
                visible.relation_label
                if visible is not None
                else str(draft["relation_label"])
            )
            modality = (
                visible.modality
                if visible is not None
                else str(draft["modality"])
            )
            temporal_scope = (
                visible.temporal_scope
                if visible is not None
                else str(draft["temporal_scope"])
            )
            key = (subject_id, relation)
            supersedes = (
                latest_by_key.get(key)
                if modality == "factual"
                and temporal_scope == "persistent"
                else None
            )
            if supersedes is not None:
                prior_index = index_by_id[supersedes.event_id]
                rebuilt[prior_index] = replace(
                    supersedes, valid_until_step=step - 1
                )

            event = MemoryEvent(
                event_id=f"{persona_id}-e{step:03d}",
                persona_id=persona_id,
                step=step,
                session_id=int(entry["session"]),
                text=text,
                subject_type=subject_type,
                subject_id=subject_id,
                relation=relation,
                relation_label=relation_label,
                modality=modality,
                temporal_scope=temporal_scope,
                value=value,
                previous_value=previous_value,
                supersedes_event_id=(
                    None if supersedes is None else supersedes.event_id
                ),
                valid_from_step=step,
                valid_until_step=None,
            )
            index_by_id[event.event_id] = len(rebuilt)
            rebuilt.append(event)
            if modality == "factual" and temporal_scope == "persistent":
                latest_by_key[key] = event
        return rebuilt

    def _profile(
        self, relations: list[str], focused: list[str]
    ) -> dict[str, float]:
        focused_weight = self.config.focused_mass / len(focused)
        background = (1.0 - self.config.focused_mass) / (
            len(relations) - len(focused)
        )
        return {
            relation: (
                focused_weight if relation in focused else background
            )
            for relation in relations
        }

    def _generate_adaptive_queries(
        self,
        split: str,
        persona_id: str,
        events: list[MemoryEvent],
        shift_session: int,
        before_weights: dict[str, float],
        after_weights: dict[str, float],
        rng: random.Random,
    ) -> list[MemoryQuery]:
        queries: list[MemoryQuery] = []
        query_index = 0
        relations = list(RELATIONS)

        for session in range(2, self.config.sessions + 1):
            session_events = [
                event for event in events if event.session_id <= session
            ]
            if not session_events:
                continue
            session_end_step = max(event.step for event in session_events)
            profile = (
                before_weights
                if session < shift_session
                else after_weights
            )

            for _ in range(self.config.questions_per_session):
                if rng.random() < self.config.non_current_query_probability:
                    target = self._sample_non_current_event(
                        events, session, rng
                    )
                    if target is None:
                        continue
                    question_type = (
                        "recent_temporary"
                        if target.temporal_scope == "temporary"
                        else "episodic_hypothetical"
                    )
                    render_type = (
                        "temporary"
                        if target.temporal_scope == "temporary"
                        else "hypothetical"
                    )
                else:
                    if rng.random() < self.config.exploration_probability:
                        relation = rng.choice(relations)
                    else:
                        relation = rng.choices(
                            relations,
                            weights=[profile[name] for name in relations],
                            k=1,
                        )[0]
                    target = self._current_user_fact(
                        events, relation, session_end_step
                    )
                    if target is None:
                        continue
                    question_type = "current_user"
                    render_type = "current"

                query_index += 1
                queries.append(
                    MemoryQuery(
                        query_id=f"{persona_id}-aq{query_index:03d}",
                        persona_id=persona_id,
                        at_step=session_end_step,
                        session_id=session,
                        text=self.base._render_query(
                            split, target, render_type, rng
                        ),
                        question_type=question_type,
                        subject_id=target.subject_id,
                        relation=target.relation,
                        expected_value=target.value,
                        required_event_id=target.event_id,
                    )
                )
        return queries

    @staticmethod
    def _current_user_fact(
        events: list[MemoryEvent], relation: str, at_step: int
    ) -> MemoryEvent | None:
        candidates = [
            event
            for event in events
            if event.subject_id == "user"
            and event.relation == relation
            and event.modality == "factual"
            and event.temporal_scope == "persistent"
            and event.step <= at_step
            and (
                event.valid_until_step is None
                or event.valid_until_step >= at_step
            )
        ]
        return max(candidates, key=lambda event: event.step, default=None)

    @staticmethod
    def _sample_non_current_event(
        events: list[MemoryEvent],
        session: int,
        rng: random.Random,
    ) -> MemoryEvent | None:
        candidates = [
            event
            for event in events
            if event.session_id <= session
            and (
                event.temporal_scope == "temporary"
                or event.modality == "hypothetical"
            )
        ]
        return rng.choice(candidates) if candidates else None
