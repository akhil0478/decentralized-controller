"""Regression tests for expert supervision, masks, replay and mastery gates."""

from __future__ import annotations

import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.planner.actions import Action, legal_actions
from src.planner.baselines import configuration_key
from src.planner.curriculum import Label, Layout, enumerate_states, exact_reverse_graph
from src.planner.expert_dataset import generate_dataset, make_records
from src.planner.state import make_initial_state

try:
    import torch

    from src.planner.imitation_v2 import (
        argmax_joint,
        example_from_record,
        legal_actions_for_state,
        load_level,
        make_split_plan,
        masked_log_probabilities,
        masked_logits,
        pack_examples,
        policy_loss,
        supervised_losses,
    )
    from src.planner.neural_v2 import ACTION_INDEX, PolicyValueOutput
    from src.planner.training_v2 import (
        balanced_diagnostic_metrics,
        gate,
        groups,
        mastery_metrics,
        training_schedule,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install requirements-ml.txt for supervised CNN tests")
class ImitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.layout = Layout(2, (1, 1), (2, 2), frozenset())
        cls.graph = exact_reverse_graph(enumerate_states(cls.layout, 2, 1))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def examples(self, state, label, horizons=(16,)):
        return [
            example_from_record(row, "train")
            for row in make_records(
                state,
                label,
                horizons,
                layout=Layout.from_state(state),
                level="C3" if len(state.agents) == 2 else "C1",
                split="train",
                seed=19,
                episode_id=None,
                origin="exhaustive",
            )
        ]

    def competition(self):
        state = make_initial_state(
            grid_size=2,
            source=(1, 1),
            destination=(2, 2),
            agent_positions=((1, 2), (2, 1)),
            block_count=1,
        )
        label = self.graph.label(configuration_key(state))
        return self.examples(state, label)[0]

    def test_mask_keeps_logits_and_zeroes_illegal_gradients(self):
        logits = torch.tensor([[1.0, 700.0, -2.0, 5.0, 900.0, -200.0, 8.0]], requires_grad=True)
        mask = torch.tensor([[True, False, True, True, False, False, True]])
        masked = masked_logits(logits, mask)
        self.assertTrue(torch.equal(masked[mask], logits[mask]))
        self.assertTrue(torch.isneginf(masked[~mask]).all())
        lp = masked_log_probabilities(logits, mask)
        self.assertTrue(torch.equal(lp.exp()[~mask], torch.zeros(3)))
        self.assertAlmostEqual(lp.exp().sum().item(), 1.0, places=6)
        (-lp[0, 0]).backward()
        self.assertTrue(torch.equal(logits.grad[~mask], torch.zeros(3)))
        self.assertGreater(logits.grad[mask].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            masked_logits(logits.detach(), torch.zeros_like(mask))

    def test_following_moves_are_supported_by_complete_joint_masks(self):
        state = make_initial_state(
            grid_size=3,
            source=(1, 3),
            destination=(3, 3),
            agent_positions=((1, 1), (2, 1)),
            block_count=1,
        )
        self.assertNotIn(Action("RIGHT"), legal_actions(state, 1))
        legal = legal_actions_for_state(state)
        right = ACTION_INDEX["RIGHT"]
        self.assertIn((right, right), legal.tuples)
        self.assertTrue(legal.mask[0, right])

    def test_competing_pickups_legal_marginals_but_illegal_joint(self):
        e = self.competition()
        pickup = ACTION_INDEX["PICKUP"]
        self.assertTrue(e.legal.mask[:, pickup].all())
        self.assertNotIn((pickup, pickup), e.legal.tuples)
        logits = torch.zeros((2, 7))
        logits[:, pickup] = 10
        lp = masked_log_probabilities(logits, e.legal.mask)
        self.assertEqual(argmax_joint(lp, e.legal, "independent"), (pickup, pickup))
        self.assertIn(argmax_joint(lp, e.legal, "joint"), e.legal.tuples)

    def test_losses_match_manual_calculation_and_ignore_illegal_logits(self):
        e = self.competition()
        self.assertTrue(e.complete)
        self.assertGreater(len(e.optimal), 1)
        batch = pack_examples([e])
        self.assertTrue(torch.allclose(batch.soft.sum(-1), torch.ones((1, 2))))
        self.assertAlmostEqual(batch.joint_targets.sum().item(), 1.0, places=6)
        logits = torch.arange(14, dtype=torch.float32).reshape(1, 2, 7).requires_grad_()
        lp = masked_log_probabilities(logits, batch.mask)
        manual_hard = -sum(lp[0, i, a] for i, a in enumerate(e.selected)) / 2
        manual_soft = -sum(
            sum(lp[0, i, a] for i, a in enumerate(opt)) / 2 for opt in e.optimal
        ) / len(e.optimal)
        scores = torch.stack([sum(lp[0, i, a] for i, a in enumerate(j)) for j in e.legal.tuples])
        manual_joint = (
            -(
                sum(scores[e.legal.tuples.index(j)] for j in e.optimal) / len(e.optimal)
                - torch.logsumexp(scores, 0)
            )
            / 2
        )
        for mode, expected in (
            ("hard", manual_hard),
            ("soft", manual_soft),
            ("joint", manual_joint),
        ):
            logits.grad = None
            loss, count = policy_loss(logits, batch, mode)
            self.assertEqual(count, 1)
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertEqual(logits.grad[~batch.mask].count_nonzero().item(), 0)

    def test_terminal_timeout_and_unknown_use_only_known_raw_values(self):
        e = self.competition()
        label = self.graph.label(configuration_key(e.state))
        before_deadline = self.examples(e.state, label, (0,))[0]
        terminal_state = next(s for s in self.graph.states.values() if s.goal_reached)
        terminal = self.examples(terminal_state, Label("SOLVED_OPTIMAL", 0, (), True), (0,))[0]
        unknown = self.examples(e.state, Label("BUDGET_EXCEEDED", None, (), False))[0]
        batch = pack_examples([e, before_deadline, terminal, unknown])
        logits = torch.zeros((4, 2, 7), requires_grad=True)
        raw = torch.tensor([0.5, 0.25, 0.5, 0.9], requires_grad=True)
        overrides = torch.tensor([0.5, 0.0, 1.0, 0.9])
        total, policy, value, np, nv = supervised_losses(
            PolicyValueOutput(logits, raw, overrides), batch, "hard", 1.0
        )
        self.assertEqual((np, nv), (1, 3))
        expected = ((0.5 - e.value_target) ** 2 + 0.25**2 + 0.5**2) / 3
        self.assertAlmostEqual(value.item(), expected, places=6)
        torch.testing.assert_close(total, policy + value)
        total.backward()
        self.assertEqual(logits.grad[1:].count_nonzero().item(), 0)
        self.assertEqual(raw.grad[-1].item(), 0)
        self.assertNotEqual(raw.grad[1].item(), 0)
        self.assertNotEqual(raw.grad[2].item(), 0)

    def test_incomplete_optimal_sets_are_rejected_for_soft_and_joint(self):
        e = replace(self.competition(), complete=False)
        batch = pack_examples([e])
        logits = torch.zeros((1, 2, 7))
        self.assertTrue(torch.isfinite(policy_loss(logits, batch, "hard")[0]))
        for mode in ("soft", "joint"):
            with self.assertRaisesRegex(ValueError, "complete optimal"):
                policy_loss(logits, batch, mode)

    def test_balanced_diagnostics_are_seeded_and_report_strata(self):
        class Uniform(torch.nn.Module):
            def forward(self, encoded):
                b, n = encoded.policy_grids.shape[:2]
                return PolicyValueOutput(torch.zeros(b, n, 7), torch.zeros(b), torch.zeros(b))

        examples = [self.examples(s, self.graph.label(k))[0] for k, s in self.graph.states.items()]
        model = Uniform()
        a = balanced_diagnostic_metrics(model, examples)
        b = balanced_diagnostic_metrics(model, list(reversed(examples)))
        self.assertEqual(a, b)
        self.assertGreater(a["competition"]["examples_per_stratum"], 0)
        self.assertIsNone(a["PICKUP"]["balanced_accuracy"])
        for x in a.values():
            self.assertEqual(
                x["examples_per_stratum"], min(x["negative_population"], x["positive_population"])
            )

    def test_replay_is_seeded_and_bounded_by_configured_ratio(self):
        e = self.competition()
        data = groups([replace(e, level="C3")] * 70 + [replace(e, level="C2")] * 10)
        a, current, replay = training_schedule(data, "C3", 16, random.Random(19), 0.3)
        b, _, _ = training_schedule(data, "C3", 16, random.Random(19), 0.3)
        self.assertEqual(a, b)
        self.assertEqual((current, replay), (70, 30))
        self.assertEqual(sum(len(indices) for _, indices in a), 100)
        self.assertTrue(all(len(indices) <= 16 for _, indices in a))

    def test_mastery_does_not_repair_independent_illegal_actions(self):
        class PickupFirst(torch.nn.Module):
            def forward(self, encoded):
                n, agents = encoded.policy_grids.shape[:2]
                logits = torch.zeros(n, agents, 7)
                logits[..., ACTION_INDEX["PICKUP"]] = 9
                values = torch.zeros(n)
                return PolicyValueOutput(logits, values, values)

        examples = [self.examples(s, self.graph.label(k))[0] for k, s in self.graph.states.items()]
        metrics = mastery_metrics(PickupFirst(), examples)
        self.assertGreater(metrics["illegal_joint_actions"], 0)
        self.assertGreater(metrics["failures"]["illegal_independent_joint"], 0)
        self.assertFalse(gate(metrics))
        joint_metrics = mastery_metrics(PickupFirst(), examples, decoder="joint")
        self.assertEqual(joint_metrics["illegal_joint_actions"], 0)

    def test_corrected_split_is_group_disjoint_and_dataset_immutable(self):
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "dataset"
            generate_dataset(data, levels=("C1",), seed=19)
            manifest = (data / "manifest.json").read_bytes()
            plan = make_split_plan(data)
            self.assertEqual(len(plan["changes"]), 2)
            self.assertEqual(plan, make_split_plan(data))
            splits = load_level(data, "C1", plan)
            groups_by_split = {name: {e.group for e in es} for name, es in splits.items()}
            self.assertEqual(
                sum(map(len, groups_by_split.values())), len(set.union(*groups_by_split.values()))
            )
            self.assertTrue(all(any(e.policy_enabled for e in es) for es in splits.values()))
            self.assertEqual(sum(map(len, splits.values())), 2880)
            self.assertEqual((data / "manifest.json").read_bytes(), manifest)


if __name__ == "__main__":
    unittest.main()
