from __future__ import annotations

import unittest

from gated_memory.experiment import run_episode
from gated_memory.features import discounted_future_utility
from gated_memory.features import feature_row
from gated_memory.adaptive import EpisodeHistory, recurrent_columns
from gated_memory.adaptive_generator import AdaptivePersonaStreamGenerator
from gated_memory.generator import GeneratorConfig, PersonaStreamGenerator
from gated_memory.policies import LruPolicy, OraclePolicy


def make_episode():
    generator = PersonaStreamGenerator(GeneratorConfig())
    return generator.generate_episode("train", index=0, seed=1234)


class PocTests(unittest.TestCase):
    def test_generator_is_deterministic(self):
        generator = PersonaStreamGenerator(GeneratorConfig())
        first = generator.generate_episode("train", index=0, seed=55)
        second = generator.generate_episode("train", index=0, seed=55)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_hidden_and_visible_fields_are_separated(self):
        episode = make_episode()
        visible = episode.events[0].visible_dict()
        self.assertNotIn("value", visible)
        self.assertNotIn("valid_until_step", visible)
        self.assertNotIn("supersedes_event_id", visible)

    def test_queries_point_to_existing_events(self):
        episode = make_episode()
        event_ids = {event.event_id for event in episode.events}
        self.assertTrue(episode.queries)
        self.assertTrue(
            all(
                query.required_event_id in event_ids
                for query in episode.queries
            )
        )

    def test_controller_features_exclude_hidden_truth(self):
        episode = make_episode()
        event = episode.events[0]
        row = feature_row(
            event,
            current_step=event.step,
            visible_events=[event],
            access_count=0,
            time_since_access=0,
        )
        hidden = {
            "value",
            "previous_value",
            "supersedes_event_id",
            "valid_until_step",
            "target_utility",
        }
        self.assertTrue(hidden.isdisjoint(row))

    def test_oracle_utility_is_nonzero_for_required_memory(self):
        episode = make_episode()
        query = episode.queries[0]
        event = next(
            event
            for event in episode.events
            if event.event_id == query.required_event_id
        )
        self.assertGreater(
            discounted_future_utility(episode, event.event_id, event.step),
            0,
        )

    def test_episode_runner_produces_bounded_accuracy(self):
        episode = make_episode()
        lru = run_episode(episode, LruPolicy(), capacity=10)
        oracle = run_episode(episode, OraclePolicy(), capacity=10)
        self.assertGreaterEqual(lru.accuracy, 0.0)
        self.assertLessEqual(lru.accuracy, 1.0)
        self.assertGreaterEqual(oracle.accuracy, 0.0)
        self.assertLessEqual(oracle.accuracy, 1.0)
        self.assertGreater(lru.archive_count, 0)
        self.assertGreater(oracle.archive_count, 0)

    def test_adaptive_generator_has_balanced_refreshes(self):
        episode = AdaptivePersonaStreamGenerator().generate_episode(
            "train", index=0, seed=123
        )
        refresh_sessions = episode.metadata["balanced_refresh_sessions"]
        for session in refresh_sessions:
            refreshed = {
                event.relation
                for event in episode.events
                if event.session_id == session
                and event.subject_id == "user"
                and event.modality == "factual"
                and event.temporal_scope == "persistent"
            }
            self.assertEqual(len(refreshed), 10)

    def test_adaptive_queries_reference_rebuilt_events(self):
        episode = AdaptivePersonaStreamGenerator().generate_episode(
            "test", index=0, seed=321
        )
        event_ids = {event.event_id for event in episode.events}
        self.assertTrue(
            all(
                query.required_event_id in event_ids
                for query in episode.queries
            )
        )

    def test_history_features_only_use_prior_sessions(self):
        episode = AdaptivePersonaStreamGenerator().generate_episode(
            "train", index=0, seed=456
        )
        history = EpisodeHistory(
            episode, episode.metadata["relation_order"]
        )
        relation = episode.metadata["focused_topics_before"][0]
        before = history.visible_features(2, relation)
        self.assertEqual(before["history_total_queries"], 0.0)

    def test_lstm_ablation_exposes_only_demand_score(self):
        self.assertEqual(
            recurrent_columns(hidden_size=16),
            ("lstm_demand_for_relation",),
        )


if __name__ == "__main__":
    unittest.main()
