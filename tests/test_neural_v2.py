"""Architecture/encoding tests; no training or dependency on ignored output data."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.planner.actions import Action, all_actions
from src.planner.curriculum import Label, Layout
from src.planner.distance_fields import distance_fields
from src.planner.expert_dataset import decode_state, make_records
from src.planner.state import AgentState, make_initial_state
from src.planner.transition import transition

try:
    import torch

    from src.planner.neural import PolicyValueCNN
    from src.planner.neural import load_checkpoint as load_v1
    from src.planner.neural import save_checkpoint as save_v1
    from src.planner.neural_v2 import (
        ACTION_KINDS,
        FEATURE_SCALES,
        AgentPolicyValueCNN,
        architecture_metadata,
        collate_states,
        encode_for_agent,
        encode_state,
        load_checkpoint,
        save_checkpoint,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install requirements-ml.txt to test V2 CNN")
class V2NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(19)
        self.initial = make_initial_state(
            grid_size=3,
            source=(1, 2),
            destination=(3, 2),
            obstacles=frozenset({(2, 1)}),
            agent_positions=((2, 2), (1, 1)),
            block_count=2,
        )
        self.carrying = transition(self.initial, {1: Action("PICKUP"), 2: Action("WAIT")})
        self.delivered = transition(self.carrying, {1: Action("DROP"), 2: Action("WAIT")})

    def test_all_nine_channels_including_empty_and_carrying_ego(self):
        encoded = encode_state(self.carrying, 16)
        self.assertEqual(encoded.agent_ids, (1, 2))
        self.assertEqual(encoded.positions.tolist(), [[1, 1], [0, 0]])
        self.assertEqual(tuple(encoded.policy_grids.shape), (2, 9, 3, 3))
        self.assertEqual(tuple(encoded.global_grid.shape), (9, 3, 3))
        grid = encoded.global_grid
        self.assertEqual(grid[0, 0, 1].item(), 1)
        self.assertEqual(grid[1, 1, 0].item(), 1)
        self.assertEqual(grid[2, 1, 2].item(), 1)
        self.assertEqual(grid[3, 0, 0].item(), 1)
        self.assertEqual(grid[4, 1, 1].item(), 1)
        self.assertEqual(grid[3:5].sum().item(), 2)
        self.assertEqual(grid[7:].count_nonzero().item(), 0)
        self.assertEqual(encoded.policy_grids[0, 8, 1, 1].item(), 1)
        self.assertEqual(encoded.policy_grids[0, 7].sum().item(), 0)
        self.assertEqual(encoded.policy_grids[1, 7, 0, 0].item(), 1)
        self.assertEqual(encoded.policy_grids[1, 8].sum().item(), 0)
        torch.testing.assert_close(
            encoded.policy_grids[:, :7], grid[None, :7].expand(2, -1, -1, -1)
        )
        torch.testing.assert_close(encode_for_agent(self.carrying, 2, 16), encoded.policy_grids[1])
        with self.assertRaises(KeyError):
            encode_for_agent(self.carrying, 99, 16)

    def test_finite_distances_include_unreachable_and_zero(self):
        state = make_initial_state(
            grid_size=4,
            source=(1, 4),
            destination=(4, 1),
            agent_positions=((1, 1),),
            obstacles=frozenset({(1, 2), (2, 1)}),
            block_count=1,
        )
        grid = encode_state(state, 16).global_grid
        self.assertTrue(torch.isfinite(grid).all())
        self.assertEqual(grid[5, 0, 0].item(), -1)
        self.assertEqual(grid[6, 0, 0].item(), -1)
        self.assertEqual(grid[5, 2, 0].item(), 0)  # adjacent to source
        self.assertEqual(grid[6, 0, 2].item(), 0)  # adjacent to destination
        source, destination, _ = distance_fields(state)
        for channel, field in ((5, source), (6, destination)):
            for y in range(1, 5):
                for x in range(1, 5):
                    expected = field[(x, y)] / 15 if (x, y) in field else -1
                    self.assertAlmostEqual(grid[channel, y - 1, x - 1].item(), expected, places=6)

    def test_global_counts_time_and_fixed_normalization(self):
        for state, expected in (
            (self.initial, [3, 2, 2, 2, 0, 0, 128]),
            (self.carrying, [3, 2, 2, 1, 1, 0, 128]),
            (self.delivered, [3, 2, 2, 1, 0, 1, 128]),
        ):
            torch.testing.assert_close(
                encode_state(state, 128).features,
                torch.tensor(
                    [x / scale for x, scale in zip(expected, FEATURE_SCALES, strict=True)]
                ),
            )
        self.assertEqual(encode_state(self.initial, 128).features[-1].item(), 2)
        one = make_initial_state(grid_size=3, block_count=1)
        four = make_initial_state(grid_size=3, block_count=4)
        self.assertNotEqual(
            encode_state(one, 16).features[2].item(), encode_state(four, 16).features[2].item()
        )
        for invalid in (-1, 1.2, True):
            with self.assertRaises(ValueError):
                encode_state(self.initial, invalid)

    def test_same_model_supports_variable_grids_agents_and_inventory(self):
        model = AgentPolicyValueCNN()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 28_808)
        for size, n, blocks in ((2, 1, 0), (2, 2, 3), (3, 3, 1), (5, 1, 4), (5, 4, 7), (7, 2, 2)):
            with self.subTest(size=size, n=n, blocks=blocks):
                cells = [(x, y) for x in range(1, size + 1) for y in range(1, size + 1)]
                state = make_initial_state(
                    grid_size=size, block_count=blocks, agent_positions=tuple(cells[:n])
                )
                batch = collate_states([encode_state(state, 8), encode_state(state, 32)])
                output = model(batch)
                self.assertEqual(tuple(output.policy_logits.shape), (2, n, 7))
                self.assertEqual(tuple(output.raw_values.shape), (2,))
                self.assertEqual(tuple(output.values.shape), (2,))
                self.assertTrue(torch.isfinite(output.policy_logits).all())
                self.assertTrue(torch.isfinite(output.raw_values).all())
                self.assertTrue(((output.raw_values >= 0) & (output.raw_values <= 1)).all())

    def test_batch_rejects_mixed_shapes_without_padding(self):
        a = encode_state(self.initial, 8)
        b = encode_state(make_initial_state(grid_size=2, agent_positions=((1, 1), (2, 2))), 8)
        c = encode_state(make_initial_state(grid_size=3, agent_positions=((1, 1),)), 8)
        for group in ([], [a, b], [a, c]):
            with self.assertRaises(ValueError):
                collate_states(group)
        batch = collate_states([a, encode_state(self.carrying, 7)]).to("cpu")
        self.assertEqual(batch.agent_ids, ((1, 2), (1, 2)))
        self.assertEqual(batch.remaining_steps.tolist(), [8, 7])

    def test_logits_are_raw_unmasked_not_probabilities(self):
        model = AgentPolicyValueCNN()
        self.assertEqual(ACTION_KINDS, tuple(a.kind for a in all_actions()))
        expected = torch.tensor([-4.0, -2.0, 0.0, 2.0, 3.0, 5.0, 8.0])
        with torch.no_grad():
            model.policy_head[-1].weight.zero_()
            model.policy_head[-1].bias.copy_(expected)
        output = model(collate_states([encode_state(self.initial, 16)]))
        torch.testing.assert_close(output.policy_logits[0], expected.expand(2, -1), atol=0, rtol=0)

    def test_id_renumbering_reorders_policies_but_does_not_change_predictions(self):
        model = AgentPolicyValueCNN().eval()
        # Renaming the two empty agents changes sorted row order, not any features.
        original = self.initial
        renamed = original.with_updates(
            agents=(
                AgentState(20, original.agents[0].position),
                AgentState(-1, original.agents[1].position),
            )
        )
        a = encode_state(original, 16)
        b = encode_state(renamed, 16)
        self.assertEqual(b.agent_ids, (-1, 20))
        torch.testing.assert_close(a.policy_grids.flip(0), b.policy_grids)
        torch.testing.assert_close(a.global_grid, b.global_grid)
        with torch.inference_mode():
            aa = model(collate_states([a]))
            bb = model(collate_states([b]))
        torch.testing.assert_close(aa.policy_logits.flip(1), bb.policy_logits)
        torch.testing.assert_close(aa.raw_values, bb.raw_values)

    def test_value_has_no_dependence_on_ego_and_shared_policy_matches_single_view(self):
        model = AgentPolicyValueCNN().eval()
        encode = encode_state(self.carrying, 16)
        batch = collate_states([encode])
        changed = batch.policy_grids.clone()
        changed[:, :, 7:] = changed[:, :, 7:].flip(1)
        contaminated_global = batch.global_grids.clone()
        contaminated_global[:, 7:] = 1
        with torch.inference_mode():
            all_agents = model(batch)
            altered = model(replace(batch, policy_grids=changed, global_grids=contaminated_global))
            torch.testing.assert_close(all_agents.raw_values, altered.raw_values, rtol=0, atol=0)
            for i in range(2):
                # The global state/count is still the same; evaluate only one ego row.
                single = replace(
                    encode,
                    policy_grids=encode.policy_grids[i : i + 1],
                    positions=encode.positions[i : i + 1],
                    agent_ids=(encode.agent_ids[i],),
                )
                output = model(collate_states([single]))
                torch.testing.assert_close(
                    output.policy_logits[:, 0], all_agents.policy_logits[:, i]
                )
                torch.testing.assert_close(output.raw_values, all_agents.raw_values)

    def test_terminal_values_exact_and_raw_head_remains_trainable(self):
        goal = make_initial_state(
            grid_size=3,
            agent_positions=((2, 2), (1, 1)),
            source=(1, 2),
            destination=(3, 2),
            block_count=0,
        )
        model = AgentPolicyValueCNN()
        batch = collate_states(
            [
                encode_state(goal, 0),
                encode_state(goal, 8),
                encode_state(self.initial, 0),
                encode_state(self.initial, 8),
            ]
        )
        output = model(batch)
        torch.testing.assert_close(output.values[:3], torch.tensor([1.0, 1.0, 0.0]), atol=0, rtol=0)
        self.assertEqual(output.values[-1].item(), output.raw_values[-1].item())
        self.assertTrue(((output.raw_values > 0) & (output.raw_values < 1)).all())
        self.assertTrue(output.raw_values.requires_grad)

    def test_gradients_reach_every_shared_layer_and_both_heads(self):
        model = AgentPolicyValueCNN()
        batch = collate_states([encode_state(self.carrying, 16), encode_state(self.delivered, 3)])
        output = model(batch)
        # Both individual policy outputs have access to the same convolution weights.
        shared = model.convolutions[0].weight
        for i in range(2):
            (gradient,) = torch.autograd.grad(
                output.policy_logits[:, i].square().sum(), shared, retain_graph=True
            )
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        loss = output.policy_logits.square().mean() + (output.raw_values - 0.9).square().mean()
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_dataset_record_to_model_uses_state_and_remaining_budget_only(self):
        state = self.carrying
        record = next(
            make_records(
                state,
                Label("SOLVED_OPTIMAL", 4, ({1: Action("DROP"), 2: Action("WAIT")},), False),
                (2,),
                layout=Layout.from_state(state),
                level="C6",
                split="train",
                seed=19,
                episode_id="unit_test",
                origin="initial",
            )
        )
        self.assertFalse(record["policy_target_enabled"])
        self.assertEqual(record["value_target"], 0)
        decoded = decode_state(record)
        encoded = encode_state(decoded, record["remaining_time"])
        reference = encode_state(state, 2)
        torch.testing.assert_close(encoded.policy_grids, reference.policy_grids)
        torch.testing.assert_close(encoded.features, reference.features)
        self.assertEqual(encoded.agent_ids, tuple(record["agent_ids"]))

    def test_checkpoint_version_roundtrip_refuses_overwrite_and_preserves_rng(self):
        model = AgentPolicyValueCNN(channels=8, hidden_size=12).eval()
        batch = collate_states([encode_state(self.carrying, 16)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v2.pt"
            save_checkpoint(path, model, metadata={"training_status": "untrained"})
            before = path.read_bytes()
            rng = torch.random.get_rng_state().clone()
            restored, payload = load_checkpoint(path)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertEqual(restored.channels, 8)
            self.assertEqual(restored.hidden_size, 12)
            self.assertFalse(restored.training)
            self.assertEqual(payload["encoding_version"], 2)
            self.assertEqual(payload["architecture_version"], 1)
            for key, value in architecture_metadata().items():
                self.assertEqual(payload[key], value)
            with torch.inference_mode():
                expected, actual = model(batch), restored(batch)
            torch.testing.assert_close(expected.policy_logits, actual.policy_logits, rtol=0, atol=0)
            torch.testing.assert_close(expected.raw_values, actual.raw_values, rtol=0, atol=0)
            torch.testing.assert_close(expected.values, actual.values, rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, model)
            self.assertEqual(path.read_bytes(), before)

    def test_cross_version_and_corrupt_checkpoints_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            v1, v2 = directory / "v1.pt", directory / "v2.pt"
            save_v1(v1, PolicyValueCNN(channels=4))
            save_checkpoint(v2, AgentPolicyValueCNN(channels=4))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_checkpoint(v1)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_v1(v2)
            for key, value in (
                ("encoding_version", 1),
                ("grid_channels", []),
                ("feature_scales", []),
            ):
                payload = torch.load(v2, weights_only=True)
                payload[key] = value
                bad = directory / f"bad-{key}.pt"
                torch.save(payload, bad)
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    load_checkpoint(bad)
            payload = torch.load(v2, weights_only=True)
            payload["state_dict"]["convolutions.0.weight"].fill_(float("nan"))
            torch.save(payload, directory / "nan.pt")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                load_checkpoint(directory / "nan.pt")
            (directory / "empty.pt").touch()
            with self.assertRaisesRegex(ValueError, "Cannot decode"):
                load_checkpoint(directory / "empty.pt")


if __name__ == "__main__":
    unittest.main()
