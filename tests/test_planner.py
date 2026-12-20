from __future__ import annotations

import unittest
from dataclasses import replace

from src.planner.actions import Action
from src.planner.constraints import joint_action_legal
from src.planner.coordinator import CoordinationResult
from src.planner.evaluator import evaluate
from src.planner.search import legal_joint_actions
from src.planner.simulator import run
from src.planner.state import make_initial_state
from src.planner.transition import transition


class JointActionTests(unittest.TestCase):
    def test_all_returned_actions_are_legal(self):
        state = make_initial_state()

        for actions in legal_joint_actions(state):
            legal, reason = joint_action_legal(state, actions)
            self.assertTrue(legal, reason)

    def test_default_joint_action_count(self):
        state = make_initial_state()

        self.assertEqual(
            len(legal_joint_actions(state)),
            45,
        )

    def test_collision_is_excluded(self):
        state = make_initial_state(
            agent_positions=((1, 1), (2, 1)),
            grid_size=4,
            block_count=1,
        )

        collision = {
            1: Action("RIGHT"),
            2: Action("WAIT"),
        }

        self.assertNotIn(
            collision,
            legal_joint_actions(state),
        )

    def test_cell_swap_is_excluded(self):
        state = make_initial_state(
            agent_positions=((1, 1), (2, 1)),
            grid_size=4,
            block_count=1,
        )

        swap = {
            1: Action("RIGHT"),
            2: Action("LEFT"),
        }

        self.assertNotIn(
            swap,
            legal_joint_actions(state),
        )

    def test_following_is_allowed(self):
        state = make_initial_state(
            agent_positions=((1, 1), (2, 1)),
            grid_size=4,
            block_count=1,
        )

        follow = {
            1: Action("RIGHT"),
            2: Action("RIGHT"),
        }

        self.assertIn(
            follow,
            legal_joint_actions(state),
        )

    def test_simultaneous_pickup_conflict(self):
        state = make_initial_state(
            agent_positions=((1, 3), (2, 4)),
            grid_size=4,
            block_count=1,
        )

        double_pickup = {
            1: Action("PICKUP"),
            2: Action("PICKUP"),
        }

        self.assertNotIn(
            double_pickup,
            legal_joint_actions(state),
        )

    def test_all_wait_is_available(self):
        state = make_initial_state()

        wait = {agent.agent_id: Action("WAIT") for agent in state.agents}

        self.assertIn(
            wait,
            legal_joint_actions(state),
        )

    def test_all_legal_actions_are_executable(self):
        state = make_initial_state()

        for actions in legal_joint_actions(state):
            next_state = transition(state, actions)

            self.assertEqual(
                next_state.timestep,
                state.timestep + 1,
            )

            self.assertEqual(
                len(next_state.blocks),
                len(state.blocks),
            )

            self.assertEqual(
                len(next_state.agents),
                len(state.agents),
            )


def wait_planner(state):

    actions = {agent.agent_id: Action("WAIT") for agent in state.agents}

    next_state = transition(state, actions)

    return CoordinationResult(
        actions=actions,
        decisions=(),
        priority=tuple(actions),
        next_state=next_state,
        score=evaluate(next_state),
        accepted=True,
        rejection_reason=None,
        communication_events=(),
    )


class PlannerInterfaceTests(unittest.TestCase):
    def test_custom_planner_cannot_fabricate_a_successor(self):
        initial = make_initial_state(grid_size=3, block_count=1)

        def forged(state):
            return replace(wait_planner(state), next_state=make_initial_state(block_count=0))

        result = run(initial, planner=forged, max_steps=1)
        self.assertFalse(result.success)
        self.assertEqual(result.final_state, initial)
        self.assertEqual(result.states, (initial,))
        self.assertEqual(result.termination_reason, "rejected")
        self.assertIn("authoritative transition", result.steps[0].result.rejection_reason)

    def test_custom_planner_cannot_execute_an_illegal_joint_action(self):
        initial = make_initial_state(agent_positions=((1, 1), (2, 1)), grid_size=3, block_count=1)
        for actions in (
            {1: Action("RIGHT"), 2: Action("WAIT")},
            {1: Action("RIGHT"), 2: Action("LEFT")},
            {1: Action("UP"), 2: Action("WAIT")},
            {1: Action("WAIT")},
            {1: Action("DROP"), 2: Action("WAIT")},
            {1: "WAIT", 2: Action("WAIT")},
        ):
            with self.subTest(actions=actions):
                result = run(
                    initial, planner=lambda state: replace(wait_planner(state), actions=actions)
                )
                self.assertEqual(result.termination_reason, "rejected")
                self.assertEqual(result.states, (initial,))
                self.assertFalse(result.steps[0].result.accepted)

    def test_custom_planner_is_used(self):
        state = make_initial_state()

        result = run(
            state,
            planner=wait_planner,
        )

        self.assertEqual(
            result.termination_reason,
            "stalled",
        )

        self.assertEqual(len(result.steps), 1)

    def test_stall_termination_can_be_disabled(self):
        state = make_initial_state()

        result = run(
            state,
            max_steps=5,
            planner=wait_planner,
            stop_on_stall_or_cycle=False,
        )

        self.assertEqual(
            result.termination_reason,
            "step_limit",
        )

        self.assertEqual(len(result.steps), 5)

        self.assertEqual(
            result.final_state.timestep,
            state.timestep + 5,
        )


if __name__ == "__main__":
    unittest.main()
