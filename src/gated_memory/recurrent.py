from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import Episode


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-value))


def _softmax(value: np.ndarray) -> np.ndarray:
    shifted = value - np.max(value)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


@dataclass
class DemandSequence:
    inputs: np.ndarray
    targets: np.ndarray
    mask: np.ndarray


class NumpyLSTMDemandModel:
    """Small LSTM that predicts future query demand from query history."""

    def __init__(
        self,
        relation_order: list[str],
        hidden_size: int = 16,
        seed: int = 17,
    ):
        self.relation_order = list(relation_order)
        self.input_size = len(relation_order)
        self.output_size = len(relation_order)
        self.hidden_size = hidden_size
        self.rng = np.random.default_rng(seed)
        joined = hidden_size + self.input_size
        recurrent_scale = np.sqrt(2.0 / (joined + hidden_size))
        output_scale = np.sqrt(2.0 / (hidden_size + self.output_size))
        self.params = {
            gate: self.rng.normal(
                0.0, recurrent_scale, size=(hidden_size, joined)
            )
            for gate in ("Wf", "Wi", "Wo", "Wg")
        }
        self.params.update(
            {
                "bf": np.ones(hidden_size) * 0.7,
                "bi": np.zeros(hidden_size),
                "bo": np.zeros(hidden_size),
                "bg": np.zeros(hidden_size),
                "Wy": self.rng.normal(
                    0.0,
                    output_scale,
                    size=(self.output_size, hidden_size),
                ),
                "by": np.zeros(self.output_size),
            }
        )

    def episode_sequence(
        self, episode: Episode, future_sessions: int = 2
    ) -> DemandSequence:
        sessions = max(
            max((event.session_id for event in episode.events), default=1),
            max((query.session_id for query in episode.queries), default=1),
        )
        relation_to_index = {
            relation: index
            for index, relation in enumerate(self.relation_order)
        }
        counts = np.zeros((sessions, self.input_size), dtype=float)
        for query in episode.queries:
            index = relation_to_index.get(query.relation)
            if index is not None and 1 <= query.session_id <= sessions:
                counts[query.session_id - 1, index] += 1.0

        inputs = counts.copy()
        row_sums = inputs.sum(axis=1, keepdims=True)
        inputs = np.divide(
            inputs,
            row_sums,
            out=np.zeros_like(inputs),
            where=row_sums > 0,
        )

        targets = np.zeros_like(inputs)
        mask = np.zeros(sessions, dtype=float)
        for session_index in range(sessions):
            start = session_index + 1
            end = min(sessions, start + future_sessions)
            future = counts[start:end].sum(axis=0)
            total = future.sum()
            if total > 0:
                targets[session_index] = future / total
                mask[session_index] = 1.0
        return DemandSequence(inputs=inputs, targets=targets, mask=mask)

    def _forward(
        self,
        inputs: np.ndarray,
    ) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
        h = np.zeros(self.hidden_size, dtype=float)
        c = np.zeros(self.hidden_size, dtype=float)
        caches: list[dict[str, np.ndarray]] = []
        outputs = np.zeros((len(inputs), self.output_size), dtype=float)

        for index, x in enumerate(inputs):
            h_previous = h
            c_previous = c
            joined = np.concatenate([h_previous, x])
            forget = _sigmoid(
                self.params["Wf"] @ joined + self.params["bf"]
            )
            write = _sigmoid(
                self.params["Wi"] @ joined + self.params["bi"]
            )
            output = _sigmoid(
                self.params["Wo"] @ joined + self.params["bo"]
            )
            candidate = np.tanh(
                self.params["Wg"] @ joined + self.params["bg"]
            )
            c = forget * c_previous + write * candidate
            h = output * np.tanh(c)
            probability = _softmax(
                self.params["Wy"] @ h + self.params["by"]
            )
            outputs[index] = probability
            caches.append(
                {
                    "x": x,
                    "joined": joined,
                    "h_previous": h_previous,
                    "c_previous": c_previous,
                    "forget": forget,
                    "write": write,
                    "output": output,
                    "candidate": candidate,
                    "c": c,
                    "h": h,
                    "probability": probability,
                }
            )
        return caches, outputs

    def _loss_and_gradients(
        self, sequence: DemandSequence
    ) -> tuple[float, dict[str, np.ndarray]]:
        caches, _ = self._forward(sequence.inputs)
        gradients = {
            name: np.zeros_like(value) for name, value in self.params.items()
        }
        valid = max(1.0, float(sequence.mask.sum()))
        loss = 0.0
        dh_next = np.zeros(self.hidden_size)
        dc_next = np.zeros(self.hidden_size)

        for index in reversed(range(len(caches))):
            cache = caches[index]
            probability = cache["probability"]
            target = sequence.targets[index]
            if sequence.mask[index] > 0:
                loss -= float(np.sum(target * np.log(probability + 1e-12)))
                dlogits = (probability - target) / valid
            else:
                dlogits = np.zeros_like(probability)

            gradients["Wy"] += np.outer(dlogits, cache["h"])
            gradients["by"] += dlogits
            dh = self.params["Wy"].T @ dlogits + dh_next

            tanh_c = np.tanh(cache["c"])
            doutput = dh * tanh_c
            doutput_pre = (
                doutput * cache["output"] * (1.0 - cache["output"])
            )
            dc = (
                dh * cache["output"] * (1.0 - tanh_c * tanh_c)
                + dc_next
            )
            dforget = dc * cache["c_previous"]
            dwrite = dc * cache["candidate"]
            dcandidate = dc * cache["write"]
            dforget_pre = (
                dforget * cache["forget"] * (1.0 - cache["forget"])
            )
            dwrite_pre = (
                dwrite * cache["write"] * (1.0 - cache["write"])
            )
            doutput_pre = np.asarray(doutput_pre)
            dcandidate_pre = (
                dcandidate * (1.0 - cache["candidate"] ** 2)
            )

            for weight, bias, derivative in (
                ("Wf", "bf", dforget_pre),
                ("Wi", "bi", dwrite_pre),
                ("Wo", "bo", doutput_pre),
                ("Wg", "bg", dcandidate_pre),
            ):
                gradients[weight] += np.outer(
                    derivative, cache["joined"]
                )
                gradients[bias] += derivative

            djoined = (
                self.params["Wf"].T @ dforget_pre
                + self.params["Wi"].T @ dwrite_pre
                + self.params["Wo"].T @ doutput_pre
                + self.params["Wg"].T @ dcandidate_pre
            )
            dh_next = djoined[: self.hidden_size]
            dc_next = dc * cache["forget"]

        return loss / valid, gradients

    def fit(
        self,
        episodes: Iterable[Episode],
        epochs: int = 45,
        learning_rate: float = 0.004,
        clip_norm: float = 5.0,
        seed: int = 17,
        validation_episodes: Iterable[Episode] | None = None,
        patience: int = 8,
    ) -> list[float]:
        episodes = list(episodes)
        sequences = [self.episode_sequence(episode) for episode in episodes]
        validation_episodes = (
            None
            if validation_episodes is None
            else list(validation_episodes)
        )
        first_moment = {
            name: np.zeros_like(value) for name, value in self.params.items()
        }
        second_moment = {
            name: np.zeros_like(value) for name, value in self.params.items()
        }
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        step = 0
        rng = np.random.default_rng(seed)
        losses: list[float] = []
        self.validation_losses: list[float] = []
        self.best_epoch = 0
        best_validation = float("inf")
        best_params: dict[str, np.ndarray] | None = None
        epochs_without_improvement = 0

        for epoch in range(epochs):
            order = rng.permutation(len(sequences))
            epoch_loss = 0.0
            for sequence_index in order:
                loss, gradients = self._loss_and_gradients(
                    sequences[sequence_index]
                )
                epoch_loss += loss
                norm = np.sqrt(
                    sum(float(np.sum(value * value)) for value in gradients.values())
                )
                if norm > clip_norm:
                    scale = clip_norm / (norm + 1e-12)
                    gradients = {
                        name: value * scale
                        for name, value in gradients.items()
                    }

                step += 1
                for name, gradient in gradients.items():
                    first_moment[name] = (
                        beta1 * first_moment[name]
                        + (1.0 - beta1) * gradient
                    )
                    second_moment[name] = (
                        beta2 * second_moment[name]
                        + (1.0 - beta2) * gradient * gradient
                    )
                    m_hat = first_moment[name] / (1.0 - beta1**step)
                    v_hat = second_moment[name] / (1.0 - beta2**step)
                    self.params[name] -= (
                        learning_rate
                        * m_hat
                        / (np.sqrt(v_hat) + epsilon)
                    )
            losses.append(epoch_loss / max(1, len(sequences)))
            if validation_episodes is not None:
                validation_loss = self.evaluate_cross_entropy(
                    validation_episodes
                )
                self.validation_losses.append(validation_loss)
                if validation_loss < best_validation - 1e-4:
                    best_validation = validation_loss
                    best_params = {
                        name: value.copy()
                        for name, value in self.params.items()
                    }
                    self.best_epoch = epoch + 1
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break
        if best_params is not None:
            self.params = best_params
        return losses

    def contexts_before_sessions(
        self, episode: Episode
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        sequence = self.episode_sequence(episode)
        h = np.zeros(self.hidden_size)
        c = np.zeros(self.hidden_size)
        contexts: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for session_index, x in enumerate(sequence.inputs, start=1):
            demand = _softmax(
                self.params["Wy"] @ h + self.params["by"]
            )
            contexts[session_index] = (h.copy(), demand.copy())
            joined = np.concatenate([h, x])
            forget = _sigmoid(
                self.params["Wf"] @ joined + self.params["bf"]
            )
            write = _sigmoid(
                self.params["Wi"] @ joined + self.params["bi"]
            )
            output = _sigmoid(
                self.params["Wo"] @ joined + self.params["bo"]
            )
            candidate = np.tanh(
                self.params["Wg"] @ joined + self.params["bg"]
            )
            c = forget * c + write * candidate
            h = output * np.tanh(c)
        return contexts

    def evaluate_cross_entropy(self, episodes: Iterable[Episode]) -> float:
        losses = [
            self._loss_and_gradients(self.episode_sequence(episode))[0]
            for episode in episodes
        ]
        return float(np.mean(losses)) if losses else float("nan")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "relation_order": self.relation_order,
            "hidden_size": self.hidden_size,
        }
        np.savez_compressed(
            path,
            metadata=np.array(json.dumps(payload)),
            **self.params,
        )

    @classmethod
    def load(cls, path: Path) -> "NumpyLSTMDemandModel":
        archive = np.load(path, allow_pickle=False)
        metadata = json.loads(str(archive["metadata"]))
        model = cls(
            relation_order=list(metadata["relation_order"]),
            hidden_size=int(metadata["hidden_size"]),
        )
        model.params = {
            name: np.asarray(archive[name])
            for name in (
                "Wf",
                "Wi",
                "Wo",
                "Wg",
                "bf",
                "bi",
                "bo",
                "bg",
                "Wy",
                "by",
            )
        }
        return model
