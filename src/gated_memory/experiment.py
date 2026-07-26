from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .features import TrainedGate, discounted_future_utility
from .policies import MemoryItem, RetentionPolicy, policy_factory
from .schema import Episode, MemoryEvent, MemoryQuery


@dataclass
class EpisodeMetrics:
    persona_id: str
    policy: str
    query_count: int
    query_successes: int
    stale_query_count: int
    archive_count: int
    false_archive_count: int
    useful_precision_sum: float
    decision_count: int

    @property
    def accuracy(self) -> float:
        return self.query_successes / max(1, self.query_count)

    @property
    def stale_query_rate(self) -> float:
        return self.stale_query_count / max(1, self.query_count)

    @property
    def false_archive_rate(self) -> float:
        return self.false_archive_count / max(1, self.archive_count)

    @property
    def active_useful_precision(self) -> float:
        return self.useful_precision_sum / max(1, self.decision_count)

    def to_dict(self) -> dict[str, object]:
        return {
            "persona_id": self.persona_id,
            "policy": self.policy,
            "query_count": self.query_count,
            "query_successes": self.query_successes,
            "source_survival_accuracy": self.accuracy,
            "stale_conflict_presence_rate": self.stale_query_rate,
            "archive_count": self.archive_count,
            "false_archive_rate": self.false_archive_rate,
            "active_useful_precision": self.active_useful_precision,
        }


class BoundedMemory:
    def __init__(
        self,
        capacity: int,
        policy: RetentionPolicy,
        episode: Episode,
        warmup_sessions: int = 0,
    ):
        self.capacity = capacity
        self.policy = policy
        self.episode = episode
        self.warmup_sessions = warmup_sessions
        self.active: list[MemoryItem] = []
        self.archived: list[MemoryItem] = []
        self.archive_log: list[dict[str, object]] = []

    def observe(self, event: MemoryEvent) -> None:
        self.active.append(
            MemoryItem(
                event=event,
                inserted_step=event.step,
                last_access_step=event.step,
            )
        )
        while (
            event.session_id > self.warmup_sessions
            and len(self.active) > self.capacity
        ):
            scores = self.policy.score(
                self.active,
                current_step=event.step,
                current_event=event,
                episode=self.episode,
            )
            for item in self.active:
                item.last_score = scores[item.event.event_id]
            victim = min(
                self.active,
                key=lambda item: (
                    item.last_score,
                    item.event.step,
                    item.event.event_id,
                ),
            )
            self.active.remove(victim)
            self.archived.append(victim)
            future_useful = discounted_future_utility(
                self.episode, victim.event.event_id, event.step
            ) > 0
            self.archive_log.append(
                {
                    "at_step": event.step,
                    "event_id": victim.event.event_id,
                    "score": victim.last_score,
                    "future_useful": future_useful,
                }
            )

    def contains(self, event_id: str) -> bool:
        return any(item.event.event_id == event_id for item in self.active)

    def access(self, event_id: str, step: int) -> None:
        for item in self.active:
            if item.event.event_id == event_id:
                item.access_count += 1
                item.last_access_step = step
                return


def _stale_conflict_present(
    query: MemoryQuery,
    active: list[MemoryItem],
    events_by_id: dict[str, MemoryEvent],
) -> bool:
    if not query.question_type.startswith("current_"):
        return False
    required = events_by_id[query.required_event_id]
    return any(
        item.event.event_id != required.event_id
        and item.event.subject_id == required.subject_id
        and item.event.relation == required.relation
        and item.event.modality == "factual"
        and item.event.temporal_scope == "persistent"
        for item in active
    )


def run_episode(
    episode: Episode,
    policy: RetentionPolicy,
    capacity: int,
) -> EpisodeMetrics:
    memory = BoundedMemory(capacity, policy, episode)
    queries_by_step: dict[int, list[MemoryQuery]] = {}
    for query in episode.queries:
        queries_by_step.setdefault(query.at_step, []).append(query)

    events_by_step = {event.step: event for event in episode.events}
    events_by_id = {event.event_id: event for event in episode.events}
    horizon = max(
        max(events_by_step, default=0),
        max(queries_by_step, default=0),
    )

    successes = 0
    stale_queries = 0
    useful_precision_sum = 0.0
    decisions = 0

    for step in range(1, horizon + 1):
        event = events_by_step.get(step)
        if event is not None:
            memory.observe(event)
            useful = sum(
                discounted_future_utility(
                    episode, item.event.event_id, step
                )
                > 0
                for item in memory.active
            )
            useful_precision_sum += useful / max(1, len(memory.active))
            decisions += 1

        for query in queries_by_step.get(step, []):
            if memory.contains(query.required_event_id):
                successes += 1
                memory.access(query.required_event_id, step)
            if _stale_conflict_present(query, memory.active, events_by_id):
                stale_queries += 1

    false_archives = sum(
        bool(record["future_useful"]) for record in memory.archive_log
    )
    return EpisodeMetrics(
        persona_id=episode.persona_id,
        policy=policy.name,
        query_count=len(episode.queries),
        query_successes=successes,
        stale_query_count=stale_queries,
        archive_count=len(memory.archive_log),
        false_archive_count=false_archives,
        useful_precision_sum=useful_precision_sum,
        decision_count=decisions,
    )


def evaluate_policies(
    episodes: Iterable[Episode],
    policy_names: list[str],
    capacity: int,
    seed: int,
    structured_gate: TrainedGate | None = None,
    text_gate: TrainedGate | None = None,
    shuffled_gate: TrainedGate | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    episodes = list(episodes)
    episode_rows: list[dict[str, object]] = []
    for policy_index, policy_name in enumerate(policy_names):
        for episode_index, episode in enumerate(episodes):
            policy = policy_factory(
                policy_name,
                seed=seed + 1_000_003 * policy_index + episode_index,
                structured_gate=structured_gate,
                text_gate=text_gate,
                shuffled_gate=shuffled_gate,
            )
            metrics = run_episode(episode, policy, capacity)
            episode_rows.append(metrics.to_dict())

    per_episode = pd.DataFrame(episode_rows)
    summary_rows: list[dict[str, object]] = []
    for policy_name, group in per_episode.groupby("policy", sort=False):
        total_queries = int(group["query_count"].sum())
        total_successes = int(group["query_successes"].sum())
        query_group = group[group["query_count"] > 0]
        archive_group = group[group["archive_count"] > 0]
        summary_rows.append(
            {
                "policy": policy_name,
                "source_survival_accuracy": total_successes
                / max(1, total_queries),
                "mean_episode_accuracy": group[
                    "source_survival_accuracy"
                ].mean(),
                "episode_accuracy_std": group[
                    "source_survival_accuracy"
                ].std(ddof=0),
                "stale_conflict_presence_rate": (
                    np.average(
                        query_group["stale_conflict_presence_rate"],
                        weights=query_group["query_count"],
                    )
                    if len(query_group)
                    else np.nan
                ),
                "false_archive_rate": (
                    np.average(
                        archive_group["false_archive_rate"],
                        weights=archive_group["archive_count"],
                    )
                    if len(archive_group)
                    else np.nan
                ),
                "active_useful_precision": group[
                    "active_useful_precision"
                ].mean(),
                "episodes": len(group),
                "queries": total_queries,
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        "source_survival_accuracy", ascending=False
    )
    return per_episode, summary


def add_oracle_gap(summary: pd.DataFrame) -> pd.DataFrame:
    output = summary.copy()
    values = output.set_index("policy")[
        "source_survival_accuracy"
    ].to_dict()
    lru = values.get("lru")
    oracle = values.get("oracle")
    output["oracle_gap_closed"] = np.nan
    if lru is None or oracle is None or oracle <= lru:
        return output
    denominator = oracle - lru
    for index, row in output.iterrows():
        if str(row["policy"]).startswith("learned_"):
            output.loc[index, "oracle_gap_closed"] = (
                float(row["source_survival_accuracy"]) - lru
            ) / denominator
    return output


def write_report(
    summary: pd.DataFrame,
    output_path: Path,
    capacity: int,
    train_rows: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = summary.set_index("policy")[
        "source_survival_accuracy"
    ].to_dict()
    oracle_gap = values.get("oracle", 0.0) - values.get("lru", 0.0)

    display_columns = [
        "policy",
        "source_survival_accuracy",
        "stale_conflict_presence_rate",
        "false_archive_rate",
        "active_useful_precision",
        "oracle_gap_closed",
    ]
    table = summary[display_columns].copy()
    header = "| " + " | ".join(display_columns) + " |"
    separator = "| " + " | ".join("---" for _ in display_columns) + " |"
    table_rows = [header, separator]
    for _, row in table.iterrows():
        rendered = []
        for column in display_columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                rendered.append("" if np.isnan(value) else f"{value:.3f}")
            else:
                rendered.append(str(value))
        table_rows.append("| " + " | ".join(rendered) + " |")

    lines = [
        "# Gated Memory POC Results",
        "",
        f"- Active memory capacity: **{capacity}**",
        f"- Gate training rows: **{train_rows:,}**",
        f"- Oracle–LRU accuracy gap: **{oracle_gap:.3f}**",
        "",
        "## Policy comparison",
        "",
        *table_rows,
        "",
        "## Interpretation",
        "",
    ]
    if oracle_gap < 0.10:
        lines.append(
            "The Oracle–LRU gap is below 0.10. Increase memory pressure, "
            "delays, or distractors before drawing conclusions about learning."
        )
    else:
        lines.append(
            "The benchmark has enough Oracle–LRU headroom to test whether a "
            "learned retention policy captures useful memory behaviour."
        )
    lines.extend(
        [
            "",
            "The primary metric is deterministic source-memory survival. "
            "No LLM judge is involved.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
