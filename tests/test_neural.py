from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.planner.actions import Action
from src.planner.constraints import joint_action_legal
from src.planner.mcts import search_mcts
from src.planner.search import legal_joint_actions
from src.planner.state import make_initial_state
from src.planner.transition import transition

try:
    import torch

    from src.planner.neural import (
        ACTION_INDEX,
        NeuralEvaluator,
        NeuralPlanner,
        PolicyValueCNN,
        action_masks,
        encode_state,
        load_checkpoint,
        save_checkpoint,
    )
    from src.planner.training import (
        Demonstration,
        encode_examples,
        generate_demonstrations,
        model_metrics,
        train_model,
        training_examples,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

ROOT = Path(__file__).resolve().parents[1]


class PolicyHookTests(unittest.TestCase):
    def test_search_normalizes_external_priors_and_preserves_observers(self):
        state = make_initial_state(agent_positions=((2, 2),), grid_size=3, block_count=1)
        samples = []
        result = search_mcts(
            state,
            simulations=8,
            mode="puct",
            on_progress=samples.append,
            policy_prior=lambda state, actions: list(range(1, len(actions) + 1)),
        )
        total = sum(range(1, len(result.statistics) + 1))
        for index, statistics in enumerate(result.statistics, 1):
            self.assertAlmostEqual(statistics.prior, index / total)
        self.assertEqual(sum(item.visits for item in samples[-1].root_actions), 8)
        self.assertTrue(joint_action_legal(state, result.actions)[0])

    def test_invalid_prior_vectors_are_rejected(self):
        state = make_initial_state(agent_positions=((2, 2),), grid_size=3)
        providers = (
            lambda state, actions: [],
            lambda state, actions: [0.0] * len(actions),
            lambda state, actions: [-1.0] * len(actions),
            lambda state, actions: [float("nan")] * len(actions),
        )
        for provider in providers:
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                search_mcts(state, simulations=1, policy_prior=provider)


@unittest.skipIf(torch is None, "Install requirements-ml.txt to test the shared CNN")
class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(7)
        self.state = make_initial_state(
            agent_positions=((2, 2), (1, 1)),
            grid_size=3,
            block_count=1,
            source=(1, 2),
            destination=(3, 2),
        )

    def test_encoding_coordinates_inventory_and_time(self):
        encoded = encode_state(self.state, 16)
        self.assertEqual(tuple(encoded.grid.shape), (5, 3, 3))
        self.assertEqual(encoded.grid[1, 1, 0].item(), 1)
        self.assertEqual(encoded.grid[2, 1, 2].item(), 1)
        self.assertEqual(encoded.positions.tolist(), [[1, 1], [0, 0]])
        self.assertEqual(encoded.features.tolist(), [1.0, 0.0, 0.5, 0.25])
        carrying = transition(self.state, {1: Action("PICKUP"), 2: Action("WAIT")})
        self.assertEqual(encode_state(carrying, 15).grid[4, 1, 1].item(), 1)

    def test_model_supports_different_grid_and_agent_counts(self):
        model = PolicyValueCNN(channels=8)
        for state in (self.state, make_initial_state(grid_size=5, block_count=3)):
            encoded = encode_state(state, 32)
            logits, value = model(
                encoded.grid[None], encoded.features[None], encoded.positions[None]
            )
            self.assertEqual(tuple(logits.shape), (1, len(state.agents), 7))
            self.assertEqual(tuple(value.shape), (1,))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(0 <= value.item() <= 1)

    def test_legal_masks_allow_following_a_departing_agent(self):
        state = make_initial_state(agent_positions=((1, 1), (2, 1)), grid_size=4)
        candidates = legal_joint_actions(state)
        mask = action_masks((1, 2), candidates)
        self.assertTrue(mask[0, ACTION_INDEX["RIGHT"]])
        self.assertFalse(mask[0, ACTION_INDEX["DROP"]])

    def test_predictions_are_cached_and_illegal_logits_are_masked(self):
        model = PolicyValueCNN(channels=8)
        with torch.no_grad():
            model.policy_head[-1].bias[ACTION_INDEX["DROP"]] = 1000
        evaluator = NeuralEvaluator(model, episode_end=16)
        with patch.object(model, "forward", wraps=model.forward) as forward:
            weights = evaluator.priors(self.state, legal_joint_actions(self.state))
            evaluator.value(self.state)
            self.assertEqual(forward.call_count, 1)
        self.assertTrue(all(value >= 0 for value in weights))
        self.assertGreater(sum(weights), 0)
        self.assertEqual(evaluator.predict(self.state)[0][1][ACTION_INDEX["DROP"]], -torch.inf)

    def test_checkpoint_round_trip_and_independent_copies(self):
        model = PolicyValueCNN(channels=8).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, metadata={"seed": 7})
            first, payload = load_checkpoint(path)
            second, _ = load_checkpoint(path)
            self.assertEqual(payload["metadata"], {"seed": 7})
            encoded = encode_state(self.state, 16)
            inputs = (encoded.grid[None], encoded.features[None], encoded.positions[None])
            self.assertTrue(torch.equal(model(*inputs)[0], first(*inputs)[0]))
            self.assertTrue(torch.equal(first(*inputs)[1], second(*inputs)[1]))
            self.assertNotEqual(
                next(first.parameters()).data_ptr(), next(second.parameters()).data_ptr()
            )
            payload["actions"] = list(reversed(payload["actions"]))
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_terminal_values_and_neural_planner_legality(self):
        model = PolicyValueCNN(channels=8)
        evaluator = NeuralEvaluator(model, episode_end=0)
        self.assertEqual(evaluator.value(self.state), 0)
        self.assertEqual(evaluator.value(make_initial_state(block_count=0)), 1)
        planner = NeuralPlanner(model, episode_end=16, simulations=8)
        result = planner(self.state)
        self.assertTrue(joint_action_legal(self.state, result.actions)[0])
        self.assertEqual(transition(self.state, result.actions), result.next_state)

    def test_seeded_demonstrations_have_disjoint_layouts(self):
        demonstrations = generate_demonstrations(4, seed=17)
        self.assertEqual(demonstrations, generate_demonstrations(4, seed=17))
        layouts = {
            (
                item.initial_state.source,
                item.initial_state.destination,
                item.initial_state.obstacles,
            )
            for item in demonstrations
        }
        self.assertEqual(len(layouts), 4)
        examples = training_examples(demonstrations)
        self.assertTrue(any(example.value == 0 for example in examples))
        self.assertTrue(any(example.value > 0 for example in examples))

    def test_tiny_batch_can_be_overfit(self):
        demonstration = Demonstration(
            self.state,
            [
                {1: Action("PICKUP"), 2: Action("WAIT")},
                {1: Action("DROP"), 2: Action("WAIT")},
            ],
        )
        examples = training_examples([demonstration])
        model = PolicyValueCNN(channels=8)
        tensors = encode_examples(examples)
        initial = model_metrics(model, tensors)
        train_model(model, examples, examples, epochs=300, learning_rate=0.01)
        final = model_metrics(model, tensors)
        self.assertLess(final["loss"], initial["loss"] * 0.1)
        self.assertGreater(final["policy_accuracy"], 0.99)
        self.assertLess(final["value_mse"], 0.01)

    def test_training_and_inference_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "model.pt")
            training = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.planner.training",
                    "--epochs",
                    "2",
                    "--train-scenarios",
                    "2",
                    "--validation-scenarios",
                    "1",
                    "--test-scenarios",
                    "1",
                    "--eval-simulations",
                    "2",
                    "--checkpoint",
                    checkpoint,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            report = json.loads(training.stdout)
            self.assertEqual(report["expert"], "astar")
            self.assertEqual(report["split_scenarios"], [2, 1, 1])
            self.assertEqual(report["planning"]["cnn_puct"]["scenarios"], 1)
            inference = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.planner.main",
                    "--planner",
                    "cnn-puct",
                    "--checkpoint",
                    checkpoint,
                    "--grid-size",
                    "3",
                    "--blocks",
                    "1",
                    "--max-steps",
                    "1",
                    "--simulations",
                    "2",
                    "--json",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertIn(inference.returncode, (0, 1), inference.stderr)
            self.assertEqual(json.loads(inference.stdout)["executed_steps"], 1)
            original = Path(checkpoint).read_bytes()
            refused = subprocess.run(
                [sys.executable, "-m", "src.planner.training", "--checkpoint", checkpoint],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(refused.returncode, 2)
            self.assertIn("refusing to overwrite", refused.stderr)
            self.assertEqual(Path(checkpoint).read_bytes(), original)

    def test_malformed_checkpoint_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.pt"
            path.touch()
            with self.assertRaises(ValueError):
                load_checkpoint(path)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.planner.main",
                    "--planner",
                    "cnn-puct",
                    "--checkpoint",
                    str(path),
                    "--json",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
