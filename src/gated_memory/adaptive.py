from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .experiment import BoundedMemory, EpisodeMetrics
from .features import (
    STRUCTURED_CATEGORICAL,
    STRUCTURED_NUMERIC,
    TrainedGate,
    discounted_future_utility,
    feature_row,
)
from .policies import (
    HeuristicPolicy,
    LruPolicy,
    MemoryItem,
    RandomPolicy,
    RetentionPolicy,
)
from .recurrent import NumpyLSTMDemandModel
from .schema import Episode, MemoryEvent, MemoryQuery


HISTORY_COLUMNS = (
    "history_relation_count",
    "history_relation_share",
    "history_relation_fast",
    "history_relation_slow",
    "sessions_since_relation_query",
    "history_total_queries",
    "history_topic_momentum",
)


def recurrent_columns(hidden_size: int) -> tuple[str, ...]:
    # The hidden state is used internally by the LSTM to produce this
    # calibrated demand estimate. Feeding every hidden coordinate into the
    # downstream MLP made the small-data POC needlessly prone to overfitting.
    del hidden_size
    return ("lstm_demand_for_relation",)


class EpisodeHistory:
    def __init__(
        self,
        episode: Episode,
        relation_order: Sequence[str],
        recurrent_model: NumpyLSTMDemandModel | None = None,
    ):
        self.episode = episode
        self.relation_order = list(relation_order)
        self.index = {
            relation: index
            for index, relation in enumerate(self.relation_order)
        }
        self.max_session = max(
            max((event.session_id for event in episode.events), default=1),
            max((query.session_id for query in episode.queries), default=1),
        )
        self.session_counts = np.zeros(
            (self.max_session + 1, len(self.relation_order)), dtype=float
        )
        for query in episode.queries:
            relation_index = self.index.get(query.relation)
            if relation_index is not None:
                self.session_counts[query.session_id, relation_index] += 1.0
        self.recurrent_contexts = (
            recurrent_model.contexts_before_sessions(episode)
            if recurrent_model is not None
            else {}
        )

    def visible_features(
        self, session: int, relation: str
    ) -> dict[str, float]:
        relation_index = self.index.get(relation)
        if relation_index is None:
            return {column: 0.0 for column in HISTORY_COLUMNS}

        prior = self.session_counts[1:session]
        relation_counts = (
            prior[:, relation_index] if len(prior) else np.zeros(0)
        )
        total_queries = float(prior.sum())
        relation_total = float(relation_counts.sum())
        fast = 0.0
        slow = 0.0
        for count in relation_counts:
            fast = 0.55 * fast + float(count)
            slow = 0.88 * slow + float(count)
        seen_sessions = np.flatnonzero(relation_counts > 0)
        since = (
            float(session - (int(seen_sessions[-1]) + 1))
            if len(seen_sessions)
            else float(session)
        )
        return {
            "history_relation_count": relation_total,
            "history_relation_share": relation_total
            / max(1.0, total_queries),
            "history_relation_fast": fast,
            "history_relation_slow": slow,
            "sessions_since_relation_query": since,
            "history_total_queries": total_queries,
            "history_topic_momentum": fast - 0.35 * slow,
        }

    def recurrent_features(
        self, session: int, relation: str, hidden_size: int
    ) -> dict[str, float]:
        hidden, demand = self.recurrent_contexts.get(
            session,
            (np.zeros(hidden_size), np.ones(len(self.relation_order))
             / len(self.relation_order)),
        )
        relation_index = self.index.get(relation)
        del hidden_size
        return {
            "lstm_demand_for_relation": (
                float(demand[relation_index])
                if relation_index is not None
                else 0.0
            )
        }


def adaptive_feature_row(
    item: MemoryItem,
    current_event: MemoryEvent,
    active_items: Sequence[MemoryItem],
    history: EpisodeHistory,
    recurrent_model: NumpyLSTMDemandModel | None,
) -> dict[str, object]:
    row = feature_row(
        item.event,
        current_step=current_event.step,
        visible_events=[active.event for active in active_items],
        access_count=item.access_count,
        time_since_access=current_event.step - item.last_access_step,
    )
    row.update(
        history.visible_features(
            current_event.session_id, item.event.relation
        )
    )
    if recurrent_model is not None:
        row.update(
            history.recurrent_features(
                current_event.session_id,
                item.event.relation,
                recurrent_model.hidden_size,
            )
        )
    return row


class AdaptiveLearnedPolicy:
    def __init__(
        self,
        episode: Episode,
        gate: TrainedGate,
        relation_order: Sequence[str],
        recurrent_model: NumpyLSTMDemandModel | None = None,
    ):
        self.episode = episode
        self.gate = gate
        self.name = gate.mode
        self.recurrent_model = recurrent_model
        self.history = EpisodeHistory(
            episode, relation_order, recurrent_model
        )

    def score(
        self,
        items: Sequence[MemoryItem],
        current_step: int,
        current_event: MemoryEvent,
        episode: Episode,
    ) -> dict[str, float]:
        frame = pd.DataFrame(
            [
                adaptive_feature_row(
                    item,
                    current_event,
                    items,
                    self.history,
                    self.recurrent_model,
                )
                for item in items
            ]
        )
        predictions = self.gate.predict(frame)
        return {
            item.event.event_id: float(prediction)
            for item, prediction in zip(items, predictions, strict=True)
        }


def _trim_with_policy(
    active: list[MemoryItem],
    archived: list[MemoryItem],
    capacity: int,
    policy: RetentionPolicy,
    event: MemoryEvent,
    episode: Episode,
) -> None:
    while len(active) > capacity:
        scores = policy.score(
            active,
            current_step=event.step,
            current_event=event,
            episode=episode,
        )
        victim = min(
            active,
            key=lambda item: (
                scores[item.event.event_id],
                item.event.step,
                item.event.event_id,
            ),
        )
        active.remove(victim)
        archived.append(victim)


def collect_rollout_frame(
    episodes: Iterable[Episode],
    policy_builders: Sequence[
        Callable[[Episode, int], RetentionPolicy]
    ],
    capacity: int,
    relation_order: Sequence[str],
    recurrent_model: NumpyLSTMDemandModel | None = None,
    max_rows: int | None = 200_000,
    seed: int = 17,
    warmup_sessions: int = 3,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for policy_index, build_policy in enumerate(policy_builders):
        for episode_index, episode in enumerate(episodes):
            policy = build_policy(
                episode, seed + policy_index * 1_000_003 + episode_index
            )
            history = EpisodeHistory(
                episode, relation_order, recurrent_model
            )
            active: list[MemoryItem] = []
            archived: list[MemoryItem] = []
            queries_by_step: dict[int, list[MemoryQuery]] = {}
            for query in episode.queries:
                queries_by_step.setdefault(query.at_step, []).append(query)

            for event in episode.events:
                active.append(
                    MemoryItem(
                        event=event,
                        inserted_step=event.step,
                        last_access_step=event.step,
                    )
                )
                while (
                    event.session_id > warmup_sessions
                    and len(active) > capacity
                ):
                    for item in active:
                        row = adaptive_feature_row(
                            item,
                            event,
                            active,
                            history,
                            recurrent_model,
                        )
                        row["target_utility"] = discounted_future_utility(
                            episode, item.event.event_id, event.step
                        )
                        row["behavior_policy"] = policy.name
                        rows.append(row)
                    _trim_with_policy(
                        active,
                        archived,
                        len(active) - 1,
                        policy,
                        event,
                        episode,
                    )

                for query in queries_by_step.get(event.step, []):
                    for item in active:
                        if item.event.event_id == query.required_event_id:
                            item.access_count += 1
                            item.last_access_step = event.step
                            break

    frame = pd.DataFrame(rows)
    if max_rows is not None and len(frame) > max_rows:
        positive = frame[frame["target_utility"] > 0]
        negative = frame[frame["target_utility"] <= 0]
        positive_limit = min(len(positive), max_rows // 2)
        negative_limit = min(len(negative), max_rows - positive_limit)
        frame = pd.concat(
            [
                positive.sample(positive_limit, random_state=seed),
                negative.sample(negative_limit, random_state=seed),
            ],
            ignore_index=True,
        ).sample(frac=1.0, random_state=seed)
    return frame.reset_index(drop=True)


def train_adaptive_gate(
    frame: pd.DataFrame,
    mode: str,
    hidden_size: int = 16,
    seed: int = 17,
    max_iter: int = 100,
) -> TrainedGate:
    if mode == "adaptive_static":
        numeric = list(STRUCTURED_NUMERIC)
    elif mode == "adaptive_history":
        numeric = list(STRUCTURED_NUMERIC) + list(HISTORY_COLUMNS)
    elif mode == "adaptive_lstm":
        numeric = (
            list(STRUCTURED_NUMERIC)
            + list(HISTORY_COLUMNS)
            + list(recurrent_columns(hidden_size))
        )
    else:
        raise ValueError(f"Unknown adaptive gate mode: {mode}")

    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(STRUCTURED_CATEGORICAL),
            ),
        ]
    )
    model = MLPRegressor(
        hidden_layer_sizes=(48, 16),
        activation="relu",
        alpha=0.003,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=12,
        random_state=seed,
    )
    pipeline = Pipeline([("features", preprocess), ("model", model)])
    pipeline.fit(frame, frame["target_utility"])
    return TrainedGate(mode=mode, pipeline=pipeline)


def default_behavior_builders() -> list[
    Callable[[Episode, int], RetentionPolicy]
]:
    return [
        lambda episode, seed: RandomPolicy(seed),
        lambda episode, seed: LruPolicy(),
        lambda episode, seed: HeuristicPolicy(),
    ]


@dataclass
class DetailedEvaluation:
    episode_metrics: pd.DataFrame
    query_metrics: pd.DataFrame


def run_episode_detailed(
    episode: Episode,
    policy: RetentionPolicy,
    capacity: int,
    warmup_sessions: int = 3,
) -> tuple[EpisodeMetrics, list[dict[str, object]]]:
    memory = BoundedMemory(
        capacity, policy, episode, warmup_sessions=warmup_sessions
    )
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
    stale_count = 0
    useful_precision_sum = 0.0
    decisions = 0
    query_rows: list[dict[str, object]] = []
    shift_session = int(episode.metadata.get("shift_session", 10**9))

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
            success = memory.contains(query.required_event_id)
            if success:
                successes += 1
                memory.access(query.required_event_id, step)
            required = events_by_id[query.required_event_id]
            stale = (
                query.question_type.startswith("current_")
                and any(
                    item.event.event_id != required.event_id
                    and item.event.subject_id == required.subject_id
                    and item.event.relation == required.relation
                    and item.event.modality == "factual"
                    and item.event.temporal_scope == "persistent"
                    for item in memory.active
                )
            )
            stale_count += int(stale)
            delay = max(0, query.at_step - required.step)
            query_rows.append(
                {
                    "persona_id": episode.persona_id,
                    "policy": policy.name,
                    "query_id": query.query_id,
                    "success": int(success),
                    "delay": delay,
                    "delay_bin": delay_bin(delay),
                    "question_type": query.question_type,
                    "query_session": query.session_id,
                    "shift_session": shift_session,
                    "phase": (
                        "pre_shift"
                        if query.session_id < shift_session
                        else "post_shift"
                    ),
                    "sessions_from_shift": query.session_id - shift_session,
                }
            )

    false_archives = sum(
        bool(record["future_useful"]) for record in memory.archive_log
    )
    metrics = EpisodeMetrics(
        persona_id=episode.persona_id,
        policy=policy.name,
        query_count=len(episode.queries),
        query_successes=successes,
        stale_query_count=stale_count,
        archive_count=len(memory.archive_log),
        false_archive_count=false_archives,
        useful_precision_sum=useful_precision_sum,
        decision_count=decisions,
    )
    return metrics, query_rows


def delay_bin(delay: int) -> str:
    if delay <= 2:
        return "0-2"
    if delay <= 5:
        return "3-5"
    if delay <= 10:
        return "6-10"
    return "11+"


def evaluate_adaptive_policies(
    episodes: Iterable[Episode],
    policy_builders: dict[
        str, Callable[[Episode, int], RetentionPolicy]
    ],
    capacity: int,
    seed: int,
    warmup_sessions: int = 3,
    workers: int = 1,
) -> DetailedEvaluation:
    episodes = list(episodes)
    episode_rows: list[dict[str, object]] = []
    query_rows: list[dict[str, object]] = []
    tasks = [
        (policy_index, name, builder, episode_index, episode)
        for policy_index, (name, builder) in enumerate(
            policy_builders.items()
        )
        for episode_index, episode in enumerate(episodes)
    ]

    def evaluate_one(task):
        policy_index, name, builder, episode_index, episode = task
        policy = builder(
            episode,
            seed + policy_index * 1_000_003 + episode_index,
        )
        policy.name = name
        return run_episode_detailed(
            episode,
            policy,
            capacity,
            warmup_sessions=warmup_sessions,
        )

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = executor.map(evaluate_one, tasks)
            for metrics, details in results:
                episode_rows.append(metrics.to_dict())
                query_rows.extend(details)
    else:
        for task in tasks:
            metrics, details = evaluate_one(task)
            episode_rows.append(metrics.to_dict())
            query_rows.extend(details)
    return DetailedEvaluation(
        episode_metrics=pd.DataFrame(episode_rows),
        query_metrics=pd.DataFrame(query_rows),
    )


def bootstrap_accuracy_ci(
    values: np.ndarray,
    seed: int,
    samples: int = 2000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def summarize_adaptive_evaluation(
    evaluation: DetailedEvaluation,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    episode_frame = evaluation.episode_metrics
    query_frame = evaluation.query_metrics
    summary_rows: list[dict[str, object]] = []
    for policy, group in episode_frame.groupby("policy", sort=False):
        query_group = query_frame[query_frame["policy"] == policy]
        accuracy = float(query_group["success"].mean())
        low, high = bootstrap_accuracy_ci(
            group["source_survival_accuracy"].to_numpy(float),
            seed=seed + sum(ord(character) for character in policy),
        )
        summary_rows.append(
            {
                "policy": policy,
                "source_survival_accuracy": accuracy,
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "mean_episode_accuracy": group[
                    "source_survival_accuracy"
                ].mean(),
                "false_archive_rate": np.average(
                    group.loc[
                        group["archive_count"] > 0, "false_archive_rate"
                    ],
                    weights=group.loc[
                        group["archive_count"] > 0, "archive_count"
                    ],
                ),
                "episodes": len(group),
                "queries": len(query_group),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        "source_survival_accuracy", ascending=False
    )
    values = summary.set_index("policy")[
        "source_survival_accuracy"
    ].to_dict()
    oracle = values.get("oracle")
    lru = values.get("lru")
    heuristic = values.get("heuristic")
    summary["oracle_lru_gap_closed"] = np.nan
    summary["oracle_heuristic_gap_closed"] = np.nan
    if oracle is not None and lru is not None and oracle > lru:
        learned = summary["policy"].str.startswith("adaptive_")
        summary.loc[learned, "oracle_lru_gap_closed"] = (
            summary.loc[learned, "source_survival_accuracy"] - lru
        ) / (oracle - lru)
    if (
        oracle is not None
        and heuristic is not None
        and oracle > heuristic
    ):
        learned = summary["policy"].str.startswith("adaptive_")
        summary.loc[learned, "oracle_heuristic_gap_closed"] = (
            summary.loc[learned, "source_survival_accuracy"] - heuristic
        ) / (oracle - heuristic)

    delay_summary = (
        query_frame.groupby(["policy", "delay_bin"], as_index=False)
        .agg(
            source_survival_accuracy=("success", "mean"),
            queries=("success", "size"),
        )
    )
    delay_summary["delay_bin"] = pd.Categorical(
        delay_summary["delay_bin"],
        categories=["0-2", "3-5", "6-10", "11+"],
        ordered=True,
    )
    return summary, delay_summary.sort_values(["policy", "delay_bin"])
