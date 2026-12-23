"""C4 exploratory authorization and exhaustive partition accounting."""

from __future__ import annotations

import unittest

from src.planner.baselines import configuration_key
from src.planner.curriculum import Layout, enumerate_states, exact_reverse_graph
from src.planner.expert_dataset import make_records

try:
    import torch

    from src.planner.experiment_c4 import (
        combine_rollouts,
        mastery_passed,
        require_progression_permission,
    )
    from src.planner.imitation_v2 import example_from_record
    from src.planner.neural_v2 import AgentPolicyValueCNN
    from src.planner.training_v2 import mastery_metrics
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install requirements-ml.txt for C4 tests")
class C4ExperimentTests(unittest.TestCase):
    def test_failed_source_gate_requires_explicit_permission(self):
        failed = {"historical_mastery_gate": False}
        with self.assertRaisesRegex(ValueError, "allow-unmastered-c3"):
            require_progression_permission(failed, False)
        require_progression_permission(failed, True)
        require_progression_permission({"historical_mastery_gate": True}, False)

    def test_mastery_gate_rejects_illegal_or_incomplete_execution(self):
        m = {
            "solvable_nonterminal_states": 100,
            "success_rate": 1.0,
            "optimal_completion_rate": 0.95,
            "illegal_joint_actions": 0,
        }
        self.assertTrue(mastery_passed(m))
        self.assertFalse(mastery_passed({**m, "illegal_joint_actions": 1}))
        self.assertFalse(mastery_passed({**m, "success_rate": 0.99}))
        self.assertFalse(mastery_passed({**m, "optimal_completion_rate": 0.94}))

    def test_disjoint_rollouts_aggregate_like_full_universe(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(19)
                model = AgentPolicyValueCNN()
            parts = []
            for destination in ((2, 2), (1, 2)):
                layout = Layout(2, (1, 1), destination, frozenset())
                graph = exact_reverse_graph(enumerate_states(layout, 2, 2))
                rows = [
                    example_from_record(row, "train")
                    for s in graph.states.values()
                    for row in make_records(
                        s,
                        graph.label(configuration_key(s)),
                        (16,),
                        layout=layout,
                        level="C4",
                        split="train",
                        seed=19,
                        episode_id=None,
                        origin="exhaustive",
                    )
                ]
                parts.append(rows)
            for decoder in ("independent", "joint"):
                combined = combine_rollouts(
                    [mastery_metrics(model, e, decoder=decoder) for e in parts]
                )
                expected = mastery_metrics(model, sum(parts, []), decoder=decoder)
                for k in (
                    "solvable_nonterminal_states",
                    "completed",
                    "optimal_completions",
                    "illegal_joint_actions",
                    "attempted_joint_actions",
                    "failures",
                    "illegal_joint_reasons",
                    "success_rate",
                    "optimal_completion_rate",
                ):
                    self.assertEqual(combined[k], expected[k], k)
                for k in (
                    "first_optimal_rate",
                    "mean_successful_steps",
                    "mean_excess_successful_steps",
                ):
                    if expected[k] is None:
                        self.assertIsNone(combined[k])
                    else:
                        self.assertAlmostEqual(combined[k], expected[k], places=12)
        finally:
            torch.set_num_threads(previous)


if __name__ == "__main__":
    unittest.main()
