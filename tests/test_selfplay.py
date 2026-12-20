from __future__ import annotations

import unittest

from src.planner.actions import Action
from src.planner.mcts import ActionStatistics
from src.planner.state import make_initial_state
from src.planner.transition import transition

try:
    import torch

    from src.planner.neural import ACTION_INDEX, PolicyValueCNN
    from src.planner.selfplay import (
        Decision,
        examples_from_episode,
        losses,
        make_scenarios,
        marginal_targets,
        pack,
        play_episode,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install requirements-ml.txt to test self-play")
class SelfPlayTests(unittest.TestCase):
    def test_marginal_targets(self):

        state = make_initial_state(
            grid_size=3,
            agent_positions=((1, 1), (3, 3)),
            source=(1, 3),
            destination=(3, 1),
        )

        first = {
            1: Action("RIGHT"),
            2: Action("WAIT"),
        }

        second = {
            1: Action("DOWN"),
            2: Action("WAIT"),
        }

        statistics = (
            ActionStatistics(first, 3, 0.0, 0.5),
            ActionStatistics(second, 1, 0.0, 0.5),
        )

        decision = Decision(
            state,
            8,
            statistics,
            first,
            first,
        )

        target = marginal_targets(
            decision,
            (1, 2),
        )

        torch.testing.assert_close(
            target.sum(dim=-1),
            torch.ones(2),
        )

        self.assertAlmostEqual(
            target[0, ACTION_INDEX["RIGHT"]].item(),
            0.75,
        )

        self.assertAlmostEqual(
            target[0, ACTION_INDEX["DOWN"]].item(),
            0.25,
        )

        self.assertAlmostEqual(
            target[1, ACTION_INDEX["WAIT"]].item(),
            1.0,
        )

    def test_successful_episode_and_gradients(self):

        initial = make_initial_state(
            grid_size=4,
            agent_positions=((2, 1),),
            source=(1, 1),
            destination=(3, 1),
            block_count=1,
        )

        episode = play_episode(
            initial,
            None,
            horizon=4,
            simulations=64,
            max_depth=4,
            discount=0.99,
        )

        self.assertTrue(episode.final_state.goal_reached)

        state = initial

        for decision in episode.decisions:
            self.assertEqual(
                decision.state,
                state,
            )

            state = transition(
                state,
                decision.executed_action,
            )

        self.assertEqual(
            state,
            episode.final_state,
        )

        examples = examples_from_episode(
            episode,
            0.99,
        )

        self.assertAlmostEqual(
            examples[0].value,
            0.99 ** len(examples),
        )

        self.assertAlmostEqual(
            examples[-1].value,
            0.99,
        )

        model = PolicyValueCNN(channels=4)

        batch = pack(examples)

        components = losses(
            model,
            batch,
            torch.arange(len(examples)),
        )

        self.assertTrue(torch.isfinite(torch.stack(components)).all())

        total_loss = sum(components)

        total_loss.backward()

        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        )

    def test_failed_episode_value(self):

        initial = make_scenarios(
            1,
            seed=19,
        )[0]

        episode = play_episode(
            initial,
            None,
            horizon=1,
            simulations=4,
            max_depth=1,
            discount=0.99,
        )

        self.assertFalse(episode.final_state.goal_reached)

        examples = examples_from_episode(
            episode,
            0.99,
        )

        self.assertEqual(
            [example.value for example in examples],
            [0.0],
        )


if __name__ == "__main__":
    unittest.main()
