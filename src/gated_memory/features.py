from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from .schema import Episode, MemoryEvent


STRUCTURED_NUMERIC = (
    "age",
    "age_squared",
    "created_fraction",
    "current_fraction",
    "access_count",
    "time_since_access",
    "same_key_count",
    "newer_same_key_count",
    "is_latest_same_key",
)

STRUCTURED_CATEGORICAL = (
    "subject_type",
    "relation",
    "modality",
    "temporal_scope",
)

TEXT_NUMERIC = (
    "age",
    "age_squared",
    "created_fraction",
    "current_fraction",
    "access_count",
    "time_since_access",
)


def discounted_future_utility(
    episode: Episode,
    event_id: str,
    current_step: int,
    horizon_scale: float = 10.0,
) -> float:
    utility = 0.0
    for query in episode.queries:
        if (
            query.required_event_id == event_id
            and query.at_step >= current_step
        ):
            delay = query.at_step - current_step
            utility += math.exp(-delay / horizon_scale)
    return 1.0 - math.exp(-utility)


def access_stats(
    episode: Episode, event_id: str, current_step: int, created_step: int
) -> tuple[int, int]:
    prior_accesses = [
        query.at_step
        for query in episode.queries
        if query.required_event_id == event_id
        and query.at_step < current_step
    ]
    if not prior_accesses:
        return 0, current_step - created_step
    return len(prior_accesses), current_step - max(prior_accesses)


def feature_row(
    event: MemoryEvent,
    current_step: int,
    visible_events: Sequence[MemoryEvent],
    access_count: int,
    time_since_access: int,
) -> dict[str, object]:
    same_key = [
        other
        for other in visible_events
        if other.subject_id == event.subject_id
        and other.relation == event.relation
        and other.modality == "factual"
        and other.temporal_scope == "persistent"
    ]
    newer_same_key = [
        other for other in same_key if other.step > event.step
    ]
    latest_step = max((other.step for other in same_key), default=event.step)
    max_step = max((other.step for other in visible_events), default=1)
    age = max(0, current_step - event.step)

    return {
        "event_id": event.event_id,
        "text": event.text,
        "age": float(age),
        "age_squared": float(age * age) / 100.0,
        "created_fraction": event.step / max(1.0, max_step),
        "current_fraction": current_step / max(1.0, max_step),
        "access_count": float(access_count),
        "time_since_access": float(max(0, time_since_access)),
        "same_key_count": float(len(same_key)),
        "newer_same_key_count": float(len(newer_same_key)),
        "is_latest_same_key": float(event.step == latest_step),
        "subject_type": event.subject_type,
        "relation": event.relation,
        "modality": event.modality,
        "temporal_scope": event.temporal_scope,
    }


def build_training_frame(
    episodes: Iterable[Episode],
    checkpoint_stride: int = 2,
    max_rows: int | None = 180_000,
    seed: int = 17,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for episode in episodes:
        for checkpoint in episode.events:
            if checkpoint.step % checkpoint_stride != 0:
                continue
            visible = [
                event
                for event in episode.events
                if event.step <= checkpoint.step
            ]
            for event in visible:
                count, since = access_stats(
                    episode, event.event_id, checkpoint.step, event.step
                )
                row = feature_row(
                    event,
                    current_step=checkpoint.step,
                    visible_events=visible,
                    access_count=count,
                    time_since_access=since,
                )
                row["target_utility"] = discounted_future_utility(
                    episode, event.event_id, checkpoint.step
                )
                rows.append(row)

    frame = pd.DataFrame(rows)
    if max_rows is not None and len(frame) > max_rows:
        positives = frame[frame["target_utility"] > 0]
        negatives = frame[frame["target_utility"] <= 0]
        positive_limit = min(len(positives), max_rows // 2)
        negative_limit = max_rows - positive_limit
        positives = positives.sample(
            n=positive_limit, random_state=seed
        )
        negatives = negatives.sample(
            n=min(len(negatives), negative_limit), random_state=seed
        )
        frame = (
            pd.concat([positives, negatives], ignore_index=True)
            .sample(frac=1.0, random_state=seed)
            .reset_index(drop=True)
        )
    return frame


@dataclass
class TrainedGate:
    mode: str
    pipeline: Pipeline

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        values = np.asarray(self.pipeline.predict(frame), dtype=float)
        return np.clip(values, 0.0, 1.0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"mode": self.mode, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: Path) -> "TrainedGate":
        payload = joblib.load(path)
        return cls(mode=payload["mode"], pipeline=payload["pipeline"])


def train_structured_gate(
    frame: pd.DataFrame, seed: int = 17
) -> TrainedGate:
    preprocess = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(STRUCTURED_NUMERIC),
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(STRUCTURED_CATEGORICAL),
            ),
        ],
        remainder="drop",
    )
    model = MLPRegressor(
        hidden_layer_sizes=(48, 16),
        activation="relu",
        alpha=0.002,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=180,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=12,
        random_state=seed,
    )
    pipeline = Pipeline([("features", preprocess), ("model", model)])
    pipeline.fit(frame, frame["target_utility"])
    return TrainedGate(mode="structured", pipeline=pipeline)


def train_text_gate(frame: pd.DataFrame, seed: int = 17) -> TrainedGate:
    preprocess = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=2500,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
                "text",
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler(with_mean=False)),
                    ]
                ),
                list(TEXT_NUMERIC),
            ),
        ],
        remainder="drop",
    )
    model = SGDRegressor(
        loss="huber",
        penalty="elasticnet",
        alpha=0.0002,
        l1_ratio=0.05,
        max_iter=1500,
        tol=1e-4,
        random_state=seed,
        average=True,
    )
    pipeline = Pipeline([("features", preprocess), ("model", model)])
    pipeline.fit(frame, frame["target_utility"])
    return TrainedGate(mode="text", pipeline=pipeline)

