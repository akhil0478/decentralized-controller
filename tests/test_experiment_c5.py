"""C5 exact-layout selection, time encoding, replay exposure and authorization."""

from __future__ import annotations

import random
import unittest
from collections import Counter

from src.planner.baselines import configuration_key
from src.planner.c5_dataset import (
    HORIZON,
    OBSTACLE_GROUP_COUNTS,
    select_layouts,
)
from src.planner.curriculum import SPLITS, Layout, enumerate_states, exact_reverse_graph
from src.planner.expert_dataset import make_records, sample_layout_pools

try:
    import torch

    from src.planner.experiment_c5 import open_only, require_progression_permission
    from src.planner.imitation_v2 import example_from_record
    from src.planner.neural_v2 import AgentPolicyValueCNN, collate_states, encode_state
    from src.planner.training_v2 import groups, mastery_metrics, rollout_batch, training_schedule
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class C5LayoutTests(unittest.TestCase):
    def test_stable_group_partitions_preserve_original_and_open_coverage(self):
        pools = sample_layout_pools(3, 19)
        original = {
            s: [
                pools["open", s][-1],
                next(x for x in pools["obstacles", s] if len(x.obstacles) == 2),
            ]
            for s in SPLITS
        }
        chosen = select_layouts(original, pools, 19)
        self.assertEqual(chosen, select_layouts(original, pools, 19))
        seen = {}
        for split, layouts in chosen.items():
            self.assertTrue(set(original[split]).issubset(set(layouts)))
            self.assertEqual(len(layouts), len(set(layouts)))
            groups_by_count = Counter()
            for layout in layouts:
                if layout.group_id not in seen:
                    groups_by_count[len(layout.obstacles)] += 1
                self.assertEqual(seen.setdefault(layout.group_id, split), split)
            self.assertEqual(groups_by_count[0], len({x.group_id for x in pools["open", split]}))
            for count in (1, 2):
                self.assertEqual(groups_by_count[count], OBSTACLE_GROUP_COUNTS[split])
        with self.assertRaises(ValueError):
            select_layouts(
                {**original, "test": [*original["test"], original["train"][0]]}, pools, 19
            )


@unittest.skipIf(torch is None, "Install requirements-ml.txt for C5 ML tests")
class C5TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @staticmethod
    def examples(layout, level, horizons=(0, HORIZON)):
        graph = exact_reverse_graph(enumerate_states(layout, 1, 1))
        return [
            example_from_record(row, "train")
            for state in graph.states.values()
            for row in make_records(
                state,
                graph.label(configuration_key(state)),
                horizons,
                layout=layout,
                level=level,
                split="train",
                seed=19,
                episode_id=None,
                origin="exhaustive",
            )
        ]

    def test_progression_requires_explicit_override(self):
        failed = {"historical_c1_c4_mastery_gate": False}
        with self.assertRaisesRegex(ValueError, "allow-unmastered-c4"):
            require_progression_permission(failed, False)
        require_progression_permission(failed, True)
        require_progression_permission({"historical_c1_c4_mastery_gate": True}, False)

    def test_rollout_time_encoding_matches_fresh_encoding(self):
        samples = self.examples(Layout(3, (1, 1), (3, 3), frozenset({(2, 2)})), "C5")[:12]
        self.assertEqual(samples[0].encoded.remaining_steps, 0)
        naive = collate_states([encode_state(e.state, 37) for e in samples])
        cached = rollout_batch(samples, 37)
        for field in (
            "policy_grids",
            "global_grids",
            "features",
            "positions",
            "goal_reached",
            "remaining_steps",
        ):
            torch.testing.assert_close(
                getattr(naive, field), getattr(cached, field), rtol=0, atol=0
            )
        self.assertEqual(samples[0].encoded.remaining_steps, 0)
        self.assertEqual(samples[0].encoded.features[-1].item(), 0)

    def test_open_phase_and_replay_do_not_include_obstructed_current_rows(self):
        previous = self.examples(Layout(2, (1, 1), (2, 2), frozenset()), "C1")
        open_rows = self.examples(Layout(3, (1, 1), (3, 3), frozenset()), "C5")
        obstructed = self.examples(Layout(3, (1, 1), (3, 3), frozenset({(2, 2)})), "C5")
        prepared = open_only(groups(previous + open_rows + obstructed))
        schedule, count, replay = training_schedule(prepared, "C5", 8, random.Random(19), 0.3)
        self.assertEqual(count, len(open_rows))
        self.assertEqual(replay, round(len(open_rows) * 0.3 / 0.7))
        for key, indices in schedule:
            for index in indices:
                e = prepared[key].examples[index]
                self.assertTrue(e.level != "C5" or not e.state.obstacles)

    def test_c5_rollout_has_all_roots_at_h48_and_no_illegal_proposals(self):
        samples = self.examples(Layout(3, (1, 1), (3, 3), frozenset()), "C5")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = AgentPolicyValueCNN()
        result = mastery_metrics(model, samples, horizon=HORIZON)
        joint = mastery_metrics(model, samples, horizon=HORIZON, decoder="joint")
        expected = sum(e.policy_enabled and e.encoded.remaining_steps == HORIZON for e in samples)
        self.assertGreater(expected, 0)
        self.assertEqual(result["solvable_nonterminal_states"], expected)
        self.assertEqual(result["horizon"], HORIZON)
        self.assertEqual(result["illegal_joint_actions"], 0)
        self.assertEqual(joint["completed"], result["completed"])
        self.assertEqual(joint["optimal_completions"], result["optimal_completions"])
        self.assertEqual(mastery_metrics(model, samples)["solvable_nonterminal_states"], 0)
        with self.assertRaises(ValueError):
            mastery_metrics(model, samples, horizon=0)
