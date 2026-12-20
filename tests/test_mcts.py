from __future__ import annotations

import unittest
from functools import partial

from src.planner.actions import Action
from src.planner.baselines import breadth_first_plan
from src.planner.constraints import joint_action_legal
from src.planner.coordinator import movement_cost
from src.planner.evaluator import evaluate
from src.planner.mcts import heuristic_value, plan_mcts, search_mcts
from src.planner.simulator import run
from src.planner.state import make_initial_state
from src.planner.transition import transition


def tiny_state():
    return make_initial_state(
        agent_positions=((2, 2), (1, 1)),
        source=(1, 2),
        destination=(3, 2),
        grid_size=3,
        block_count=1,
    )


class SearchTests(unittest.TestCase):
    def test_bfs_finds_two_step_solution(self):
        state = tiny_state()
        path = breadth_first_plan(state)
        self.assertIsNotNone(path)
        self.assertEqual(len(path), 2)

        for actions in path:
            state = transition(state, actions)

        self.assertTrue(state.goal_reached)

    def test_bfs_reports_unreachable(self):
        state = make_initial_state(
            agent_positions=((1, 1),),
            grid_size=3,
            block_count=1,
            obstacles=frozenset({(1, 2), (2, 1)}),
        )
        self.assertIsNone(breadth_first_plan(state))

    def test_bfs_budget_is_distinct_from_unreachable(self):
        with self.assertRaises(RuntimeError):
            breadth_first_plan(tiny_state(), max_states=1)

    def test_root_statistics_and_determinism(self):
        state = tiny_state()

        for mode in ("uct", "puct"):
            with self.subTest(mode=mode):
                result = search_mcts(state, simulations=256, mode=mode)

                self.assertEqual(result.root_visits, 256)
                self.assertEqual(sum(item.visits for item in result.statistics), 256)
                self.assertAlmostEqual(sum(item.prior for item in result.statistics), 1.0)
                self.assertTrue(joint_action_legal(state, result.actions)[0])
                self.assertEqual(
                    result,
                    search_mcts(state, simulations=256, mode=mode),
                )

    def test_terminal_backup_is_discounted_once(self):
        state = transition(
            tiny_state(),
            {1: Action("PICKUP"), 2: Action("WAIT")},
        )
        result = search_mcts(state, simulations=128, discount=0.9)

        drop = next(item for item in result.statistics if item.actions[1].kind == "DROP")

        self.assertAlmostEqual(drop.mean_value, 0.9)
        self.assertEqual(result.actions[1].kind, "DROP")

    def test_deadline_terminal_values_and_movement_cost(self):
        initial = tiny_state()
        for mode in ("uct", "puct"):
            with self.subTest(mode=mode):

                def unexpected_leaf(state):
                    self.fail(f"Leaf value must not evaluate deadline state {state}")

                search = search_mcts(
                    initial,
                    mode=mode,
                    simulations=128,
                    episode_end=initial.timestep + 1,
                    leaf_value=unexpected_leaf,
                )
                self.assertTrue(all(edge.mean_value == 0 for edge in search.statistics))
                carrying = transition(initial, {1: Action("PICKUP"), 2: Action("WAIT")})
                search = search_mcts(
                    carrying,
                    mode=mode,
                    simulations=128,
                    discount=0.9,
                    episode_end=carrying.timestep + 1,
                    leaf_value=unexpected_leaf,
                )
                self.assertEqual(search.actions[1].kind, "DROP")
                self.assertAlmostEqual(max(x.mean_value for x in search.statistics), 0.9)
                result = plan_mcts(initial, mode=mode, simulations=1)
                self.assertEqual(
                    result.score, evaluate(result.next_state, movement_cost(result.actions))
                )

    def test_both_modes_complete_tiny_task(self):
        for mode in ("uct", "puct"):
            with self.subTest(mode=mode):
                result = run(
                    tiny_state(),
                    max_steps=10,
                    planner=partial(plan_mcts, mode=mode, simulations=512),
                    stop_on_stall_or_cycle=False,
                )

                self.assertTrue(result.success)
                self.assertEqual(len(result.steps), 2)

                for step in result.steps:
                    self.assertEqual(
                        transition(step.before, step.result.actions),
                        step.result.next_state,
                    )

    def test_heuristic_handles_completed_and_unreachable_states(self):
        self.assertEqual(
            heuristic_value(make_initial_state(block_count=0)),
            1.0,
        )
        state = make_initial_state(
            agent_positions=((1, 1),),
            grid_size=3,
            obstacles=frozenset({(1, 2), (2, 1)}),
            block_count=1,
        )
        self.assertEqual(heuristic_value(state), 0.0)

    def test_invalid_search_parameters(self):
        for kwargs in (
            {"simulations": 0},
            {"max_depth": 0},
            {"mode": "other"},
            {"discount": 0},
            {"discount": 1.1},
            {"exploration": -1},
            {"leaf_value": lambda state: float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                search_mcts(tiny_state(), **kwargs)

    def test_obstacle_detour_matches_exact_solution(self):
        state = make_initial_state(
            agent_positions=((1, 1),),
            grid_size=4,
            block_count=1,
            obstacles=frozenset({(1, 2), (2, 2), (3, 2)}),
        )
        exact = breadth_first_plan(state)
        self.assertEqual(len(exact), 14)

        for mode in ("uct", "puct"):
            with self.subTest(mode=mode):
                result = run(
                    state,
                    max_steps=50,
                    planner=partial(
                        plan_mcts,
                        mode=mode,
                        simulations=1024,
                        max_depth=24,
                    ),
                    stop_on_stall_or_cycle=False,
                )

                self.assertTrue(result.success)
                self.assertEqual(len(result.steps), len(exact))

    def test_two_agent_corridor_completes(self):
        state = make_initial_state(
            agent_positions=((2, 3), (4, 3)),
            source=(1, 3),
            destination=(5, 3),
            grid_size=5,
            block_count=2,
            obstacles=frozenset(
                (x, y) for x in range(1, 6) for y in range(1, 6) if y != 3 and (x, y) != (3, 2)
            ),
        )
        exact = breadth_first_plan(state)
        self.assertEqual(len(exact), 8)

        for mode in ("uct", "puct"):
            with self.subTest(mode=mode):
                result = run(
                    state,
                    max_steps=50,
                    planner=partial(
                        plan_mcts,
                        mode=mode,
                        simulations=1024,
                        max_depth=24,
                    ),
                    stop_on_stall_or_cycle=False,
                )

                self.assertTrue(result.success)
                self.assertGreaterEqual(len(result.steps), len(exact))


if __name__ == "__main__":
    unittest.main()
