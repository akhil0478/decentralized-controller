"""Regression coverage for C6 physical graph certification and weighted rollout."""

from __future__ import annotations

import unittest

from src.planner.c6_dataset import (
    HORIZON,
    HORIZONS,
    certify_equivalence,
    observation_key,
    select_layouts,
)
from src.planner.curriculum import SPLITS, Layout, enumerate_states, exact_reverse_graph
from src.planner.expert_dataset import make_records, sample_layout_pools

try:
    import torch

    from src.planner.experiment_c6 import open_only, representatives, require_progression_permission
    from src.planner.imitation_v2 import example_from_record
    from src.planner.neural_v2 import AgentPolicyValueCNN
    from src.planner.training_v2 import groups, mastery_metrics
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class C6GraphTests(unittest.TestCase):
    def test_preserve_original_and_cover_obstacle_counts(self):
        pools = sample_layout_pools(3, 19)
        original = {s: [pools["open", s][-1]] for s in SPLITS}
        selected = select_layouts(original, pools, 19)
        self.assertEqual(selected, select_layouts(original, pools, 19))
        seen = {}
        for split, layouts in selected.items():
            self.assertTrue(set(original[split]).issubset(layouts))
            self.assertEqual({len(x.obstacles) for x in layouts}, set(range(4)))
            for layout in layouts:
                self.assertEqual(seen.setdefault(layout.group_id, split), split)

    def test_class_graph_preserves_legal_action_and_label_structure(self):
        layout = Layout(3, (1, 1), (3, 3), frozenset({(2, 1), (2, 2), (3, 2)}))
        graph = exact_reverse_graph(enumerate_states(layout, 2, 2))
        reps, keys = certify_equivalence(graph)
        self.assertLess(len(reps), len(graph.states))
        self.assertEqual(set(keys), set(graph.states))
        self.assertEqual(set(reps), set(keys.values()))
        # Corrupt one non-representative distance; certification must fail.
        key = next(
            k
            for k, identity in keys.items()
            if reps[identity] != k and k in graph.distances and graph.distances[k] > 0
        )
        graph.distances[key] += 1
        with self.assertRaises((ValueError, AssertionError)):
            certify_equivalence(graph)


@unittest.skipIf(torch is None, "Install requirements-ml.txt for C6 ML tests")
class C6TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.layout = Layout(3, (1, 1), (3, 3), frozenset({(2, 1), (2, 2), (3, 2)}))
        cls.graph = exact_reverse_graph(enumerate_states(cls.layout, 2, 2))
        cls.reps, cls.keys = certify_equivalence(cls.graph)
        cache = {}
        cls.examples = [
            example_from_record(row, "train", cache)
            for key, state in cls.graph.states.items()
            for row in make_records(
                state,
                cls.graph.label(key),
                HORIZONS if cls.reps[cls.keys[key]] == key else (HORIZON,),
                layout=cls.layout,
                level="C6",
                split="train",
                seed=19,
                episode_id=None,
                origin="exhaustive",
            )
        ]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_authorization(self):
        failed = {
            "historical_c1_c4_mastery_gate": False,
            "c5_selected_layout_gate": True,
            "global_c5_mastery_confirmed": False,
        }
        with self.assertRaisesRegex(ValueError, "allow-unmastered-c5"):
            require_progression_permission(failed, False)
        require_progression_permission(failed, True)

    def test_representative_coverage_and_open_filter(self):
        reps = representatives(self.examples)
        self.assertEqual(len(reps), len(self.reps) * len(HORIZONS))
        self.assertEqual(open_only(groups(reps)), {})
        with self.assertRaises(ValueError):
            representatives([e for e in reps if e.encoded.remaining_steps != 0])

    def test_weighted_rollouts_match_physical_counts(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = AgentPolicyValueCNN()
        for decoder in ("independent", "joint"):
            physical = mastery_metrics(model, self.examples, decoder, horizon=HORIZON)
            weighted = mastery_metrics(
                model, self.examples, decoder, horizon=HORIZON, equivalence_key=observation_key
            )
            for key, v in physical.items():
                if key == "failure_examples":
                    continue
                if isinstance(v, float):
                    self.assertAlmostEqual(weighted[key], v, places=10, msg=key)
                else:
                    self.assertEqual(weighted[key], v, key)
