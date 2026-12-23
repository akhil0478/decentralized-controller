"""Mathematical and integration regressions for unconditional optimal joint mass."""

from __future__ import annotations

import itertools
import math
import unittest
from dataclasses import replace

from src.planner.baselines import configuration_key
from src.planner.curriculum import Label, Layout, enumerate_states, exact_reverse_graph
from src.planner.expert_dataset import make_records
from src.planner.state import make_initial_state

try:
    import torch

    from src.planner.c3_objective_diagnostics import logit_geometry
    from src.planner.experiment_c3 import probability_metrics
    from src.planner.imitation_v2 import (
        example_from_record,
        masked_log_probabilities,
        masked_logits,
        optimal_joint_probability_loss,
        pack_examples,
        policy_loss,
        supervised_losses,
    )
    from src.planner.neural_v2 import ACTION_INDEX, AgentPolicyValueCNN, PolicyValueOutput
    from src.planner.training_v2 import groups, train_one_epoch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install requirements-ml.txt for optimal joint tests")
class OptimalJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.layout = Layout(2, (1, 1), (2, 2), frozenset())
        cls.graph = exact_reverse_graph(enumerate_states(cls.layout, 2, 1))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def competition(self, a=0.5, b=0.5):
        pick, wait = ACTION_INDEX["PICKUP"], ACTION_INDEX["WAIT"]
        mask = torch.zeros(2, 7, dtype=torch.bool)
        mask[:, [pick, wait]] = True
        logits = torch.zeros(2, 7, dtype=torch.float64)
        logits[:, pick] = torch.tensor([math.log(a), math.log(b)], dtype=logits.dtype)
        logits[:, wait] = torch.tensor([math.log1p(-a), math.log1p(-b)], dtype=logits.dtype)
        logits.requires_grad_()
        targets = torch.tensor([[pick, wait], [wait, pick]])
        return logits, mask, targets

    def example(self, state, label, horizon=16):
        row = next(
            make_records(
                state,
                label,
                (horizon,),
                layout=self.layout,
                level="C3",
                split="train",
                seed=19,
                episode_id=None,
                origin="exhaustive",
            )
        )
        return example_from_record(row, "train")

    def real_example(self):
        state = make_initial_state(
            grid_size=2,
            source=(1, 1),
            destination=(2, 2),
            agent_positions=((1, 2), (2, 1)),
            block_count=1,
        )
        return self.example(state, self.graph.label(configuration_key(state)))

    def test_single_agent_equivalence_single_and_multiple_targets(self):
        logits = torch.arange(7, dtype=torch.float64).reshape(1, 7)
        mask = torch.tensor([[True, False, False, True, True, False, True]])
        lp = masked_log_probabilities(logits, mask)
        for targets in ([[3]], [[0], [3], [6]]):
            actual = optimal_joint_probability_loss(logits, mask, torch.tensor(targets))
            expected = -torch.log(lp[0, [a[0] for a in targets]].exp().sum())
            torch.testing.assert_close(actual, expected)
        expected = torch.nn.functional.cross_entropy(masked_logits(logits, mask), torch.tensor([3]))
        torch.testing.assert_close(
            optimal_joint_probability_loss(logits, mask, torch.tensor([[3]])), expected
        )

    def test_uniform_competing_pickup(self):
        logits, mask, targets = self.competition()
        loss = optimal_joint_probability_loss(logits, mask, targets)
        self.assertAlmostEqual(loss.item(), -math.log(0.5), places=12)
        loss.backward()
        # Symmetric stationary point, not a guarantee of convergence.
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_projected_hessian_detects_uniform_pickup_saddle(self):
        logits, mask, targets = self.competition()
        result = logit_geometry(logits, mask, tuple(map(tuple, targets.tolist())))
        self.assertEqual(result["projected_dimensions"], 2)
        self.assertAlmostEqual(result["projected_gradient_norm"], 0.0, places=12)
        self.assertAlmostEqual(result["minimum_eigenvalue"], -0.5, places=12)
        self.assertAlmostEqual(result["maximum_eigenvalue"], 0.5, places=12)
        self.assertTrue(result["strict_saddle_evidence"])

    def test_complementary_predictions(self):
        logits, mask, targets = self.competition(0.99, 0.01)
        self.assertAlmostEqual(
            optimal_joint_probability_loss(logits, mask, targets).item(),
            -math.log(0.9802),
            places=12,
        )

    def test_incompatible_competing_predictions(self):
        logits, mask, targets = self.competition(0.99, 0.99)
        loss = optimal_joint_probability_loss(logits, mask, targets)
        self.assertAlmostEqual(loss.item(), -math.log(0.0198), places=12)
        self.assertGreater(loss.item(), 3.9)

    def test_cross_agent_gradient_dependency(self):
        grads = []
        for p in (0.99, 0.01):
            logits, mask, targets = self.competition(0.5, p)
            optimal_joint_probability_loss(logits, mask, targets).backward()
            grads.append(logits.grad[0, ACTION_INDEX["PICKUP"]].item())
        self.assertGreater(grads[0], 0)
        self.assertLess(grads[1], 0)

    def test_mask_unchanged_and_illegal_gradient_zero(self):
        logits, mask, targets = self.competition(0.8, 0.2)
        ml = masked_logits(logits, mask)
        self.assertTrue(torch.equal(ml[mask], logits[mask]))
        self.assertTrue(torch.isneginf(ml[~mask]).all())
        self.assertTrue((masked_log_probabilities(logits, mask).exp()[~mask] == 0).all())
        optimal_joint_probability_loss(logits, mask, targets).backward()
        self.assertTrue((logits.grad[~mask] == 0).all())

    def test_no_legal_joint_renormalization(self):
        logits, mask, targets = self.competition(0.9, 0.9)
        actual = optimal_joint_probability_loss(logits, mask, targets).item()
        self.assertAlmostEqual(actual, -math.log(0.18), places=12)
        self.assertNotAlmostEqual(actual, -math.log(0.18 / 0.19))

    def test_brute_force_multiple_agents_and_padded_targets(self):
        generator = torch.Generator().manual_seed(19)
        for n in (2, 3):
            logits = torch.randn(
                2, n, 7, generator=generator, dtype=torch.float64, requires_grad=True
            )
            mask = torch.rand(2, n, 7, generator=generator) > 0.5
            mask[..., 0] = mask[..., 1] = True
            targets = torch.full((2, 4, n), -999, dtype=torch.long)
            valid = torch.zeros((2, 4), dtype=torch.bool)
            expected = []
            probs = masked_log_probabilities(logits, mask).exp()
            for b, count in enumerate((2, 3)):
                choices = list(
                    itertools.product(*(mask[b, i].nonzero().flatten().tolist() for i in range(n)))
                )[:count]
                targets[b, :count] = torch.tensor(choices)
                valid[b, :count] = True
                expected.append(
                    -math.log(
                        sum(
                            math.prod(probs[b, i, a].item() for i, a in enumerate(j))
                            for j in choices
                        )
                    )
                )
            loss = optimal_joint_probability_loss(logits, mask, targets, valid)
            self.assertAlmostEqual(loss.item(), sum(expected) / 2, places=12)
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertTrue((logits.grad[~mask] == 0).all())

    def test_extreme_logits_stay_finite(self):
        logits, mask, targets = self.competition()
        with torch.no_grad():
            logits[:, ACTION_INDEX["PICKUP"]] = 10000.0
            logits[:, ACTION_INDEX["WAIT"]] = -10000.0
        loss = optimal_joint_probability_loss(logits, mask, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_permutation_invariance(self):
        logits, mask, targets = self.competition(0.2, 0.6)
        perm = torch.tensor([1, 0])
        torch.testing.assert_close(
            optimal_joint_probability_loss(logits, mask, targets),
            optimal_joint_probability_loss(logits[perm], mask[perm], targets[:, perm]),
        )

    def test_value_only_and_mixed_batch(self):
        e = self.real_example()
        terminal_state = next(s for s in self.graph.states.values() if s.goal_reached)
        terminal = self.example(terminal_state, Label("SOLVED_OPTIMAL", 0, (), True), 0)
        timeout = self.example(e.state, self.graph.label(configuration_key(e.state)), 0)
        unknown = self.example(e.state, Label("BUDGET_EXCEEDED", None, (), False))
        for items in ([terminal, timeout, unknown], [e, terminal, timeout, unknown]):
            b = pack_examples(items)
            logits = torch.zeros(len(items), 2, 7, requires_grad=True)
            raw = torch.full((len(items),), 0.5, requires_grad=True)
            total, p, v, np, nv = supervised_losses(
                PolicyValueOutput(logits, raw, raw), b, "optimal_joint", 1.0
            )
            self.assertEqual(np, int(len(items) == 4))
            self.assertEqual(nv, len(items) - 1)
            self.assertTrue(torch.isfinite(total))
            if not np:
                self.assertEqual(p.item(), 0.0)
            total.backward()
            self.assertTrue((logits.grad[-3:] == 0).all())
            self.assertEqual(raw.grad[-1].item(), 0.0)
            self.assertGreater(v.item(), 0.0)

    def test_shared_cnn_policy_and_value_gradients(self):
        torch.manual_seed(19)
        b = pack_examples([self.real_example()])
        model = AgentPolicyValueCNN()
        out = model(b.encoded)
        p, _ = policy_loss(out.policy_logits, b, "optimal_joint")
        p.backward(retain_graph=True)
        for module in (model.policy_head, model.convolutions):
            self.assertGreater(
                sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None),
                0.0,
            )
        model.zero_grad(set_to_none=True)
        total, *_ = supervised_losses(out, b, "optimal_joint", 1.0)
        total.backward()
        self.assertGreater(
            sum(p.grad.abs().sum().item() for p in model.value_head.parameters()), 0.0
        )

    def test_malformed_targets_fail_explicitly(self):
        logits, mask, targets = self.competition()
        for bad in (
            targets[:0],
            torch.cat([targets, targets[:1]]),
            torch.tensor([[99, 0]]),
            torch.tensor([[ACTION_INDEX["UP"], ACTION_INDEX["WAIT"]]]),
            targets.float(),
        ):
            with self.assertRaises(ValueError):
                optimal_joint_probability_loss(logits, mask, bad)
        with self.assertRaises(ValueError):
            optimal_joint_probability_loss(logits, torch.zeros_like(mask), targets)
        e = self.real_example()
        pick = ACTION_INDEX["PICKUP"]
        self.assertNotIn((pick, pick), e.legal.tuples)
        with self.assertRaisesRegex(ValueError, "illegal optimal"):
            pack_examples([replace(e, optimal=(e.selected, (pick, pick)))])
        with self.assertRaisesRegex(ValueError, "complete optimal"):
            policy_loss(
                torch.zeros(1, 2, 7), pack_examples([replace(e, complete=False)]), "optimal_joint"
            )

    def test_probability_decomposition_and_gradient_instrumentation(self):
        import random

        torch.manual_seed(19)
        model = AgentPolicyValueCNN()
        prepared = groups([self.real_example()])
        before = probability_metrics(model, prepared)
        self.assertAlmostEqual(
            sum(v["mean"] for v in before["probabilities"].values()), 1.0, places=6
        )
        self.assertAlmostEqual(
            before["optimal_joint_loss"],
            -math.log(before["probabilities"]["optimal"]["mean"]),
            places=6,
        )
        copy = AgentPolicyValueCNN()
        copy.load_state_dict(model.state_dict())
        for m, diag in ((model, True), (copy, False)):
            history = train_one_epoch(
                m,
                torch.optim.Adam(m.parameters(), lr=0.002),
                prepared,
                "C3",
                128,
                random.Random(19),
                0.3,
                "soft",
                1.0,
                collect_gradients=diag,
            )
            if diag:
                self.assertGreater(history["gradient_diagnostics"]["policy_gradient_norm"], 0.0)
                self.assertGreater(
                    history["gradient_diagnostics"]["weighted_value_gradient_norm"], 0.0
                )
        for p, q in zip(model.parameters(), copy.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
