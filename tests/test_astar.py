from __future__ import annotations

import math
import unittest
from collections import deque
from itertools import combinations, permutations

from src.planner.actions import Action
from src.planner.baselines import (
    AStarBudgetExceeded,
    admissible_heuristic,
    astar_plan,
    breadth_first_plan,
    configuration_key,
)
from src.planner.distance_fields import distance_fields
from src.planner.search import legal_joint_actions
from src.planner.state import AgentState, BlockState, BlockStatus, WorldState, make_initial_state
from src.planner.transition import transition


def small_layout_states(source, destination, obstacles, agents, blocks):
    """All valid 2x2 configurations, retaining block IDs, owners and stack order."""
    cells = [(x, y) for x in (1, 2) for y in (1, 2) if (x, y) not in obstacles]
    ids = tuple(range(1, blocks + 1))
    for positions in permutations(cells, agents):
        for delivered in range(blocks + 1):
            for carrying in range(min(agents, blocks - delivered) + 1):
                for carriers in combinations(range(agents), carrying):
                    for allocated in permutations(ids, delivered + carrying):
                        owners = dict(zip(carriers, allocated[delivered:], strict=True))
                        assignment = {block: agent + 1 for agent, block in owners.items()}
                        levels = {block: i + 1 for i, block in enumerate(allocated[:delivered])}
                        yield WorldState(
                            agents=tuple(
                                AgentState(i + 1, position, carrying=owners.get(i))
                                for i, position in enumerate(positions)
                            ),
                            blocks=tuple(
                                BlockState(block, BlockStatus.STACKED, stack_level=levels[block])
                                if block in levels
                                else BlockState(
                                    block, BlockStatus.CARRIED, carrier=assignment[block]
                                )
                                if block in assignment
                                else BlockState(block)
                                for block in ids
                            ),
                            stack_height=delivered,
                            grid_size=2,
                            source=source,
                            destination=destination,
                            obstacles=obstacles,
                        )


def reverse_distances(states):
    """Independent exact distances from forward transitions, not the A* heuristic."""
    by_key = {configuration_key(state): state for state in states}
    reverse = {key: [] for key in by_key}
    distances = {}
    for key, state in by_key.items():
        if state.goal_reached:
            distances[key] = 0
            continue
        for actions in legal_joint_actions(state):
            successor = configuration_key(transition(state, actions))
            reverse[successor].append(key)
    queue = deque(distances)
    while queue:
        key = queue.popleft()
        for previous in reverse[key]:
            if previous not in distances:
                distances[previous] = distances[key] + 1
                queue.append(previous)
    return by_key, distances


class AStarTests(unittest.TestCase):
    def assert_optimal(self, state, expected=None):
        exact = breadth_first_plan(state, max_states=30_000)
        progress = []
        actual = astar_plan(state, max_states=30_000, on_progress=progress.append)
        self.assertEqual(actual is None, exact is None)
        if exact is None:
            self.assertEqual(progress[-1].status, "PROVEN_UNSOLVABLE")
            return
        self.assertEqual(len(actual), len(exact))
        if expected is not None:
            self.assertEqual(len(actual), expected)
        self.assertLessEqual(admissible_heuristic(state), len(exact))
        self.assertEqual(actual, astar_plan(state, max_states=30_000))
        self.assertEqual(progress[-1].status, "SOLVED_OPTIMAL")
        for actions in actual:
            state = transition(state, actions)
        self.assertTrue(state.goal_reached)

    def test_distance_fields_use_service_cells_not_manhattan_to_target(self):
        state = make_initial_state(
            grid_size=4,
            block_count=1,
            agent_positions=((1, 1),),
            obstacles=frozenset({(1, 2), (2, 2), (3, 2)}),
        )
        source, destination, transfer = distance_fields(state)
        self.assertEqual(source[(1, 1)], 8)
        self.assertEqual(destination[(1, 1)], 2)
        self.assertEqual(transfer, 4)
        self.assertNotIn((1, 2), source)
        with self.assertRaises(TypeError):
            source[(1, 1)] = 0
        self.assert_optimal(state, 14)

    def test_multiblock_parallel_and_congested_corridor(self):
        state = make_initial_state(
            grid_size=5,
            block_count=2,
            agent_positions=((2, 3), (4, 3)),
            source=(1, 3),
            destination=(5, 3),
            obstacles=frozenset(
                (x, y) for x in range(1, 6) for y in range(1, 6) if y != 3 and (x, y) != (3, 2)
            ),
        )
        self.assert_optimal(state, 8)
        carrying = transition(state, {1: Action("PICKUP"), 2: Action("WAIT")})
        self.assert_optimal(carrying)

    def test_wall_detour_and_two_blocks(self):
        for starts, expected in (((2, 5), (1, 4)), 8), (((1, 4), (4, 1)), 14):
            with self.subTest(starts=starts):
                state = make_initial_state(
                    grid_size=5,
                    block_count=2,
                    source=(1, 5),
                    destination=(5, 1),
                    obstacles=frozenset({(3, 2), (3, 3), (3, 4)}),
                    agent_positions=starts,
                )
                self.assert_optimal(state, expected)

    def test_terminal_unreachable_and_budget_are_distinct(self):
        done = make_initial_state(block_count=0)
        self.assertEqual(astar_plan(done, max_states=1), [])
        blocked = make_initial_state(
            grid_size=3,
            block_count=1,
            agent_positions=((1, 1),),
            obstacles=frozenset({(1, 2), (2, 1)}),
        )
        self.assertTrue(math.isinf(admissible_heuristic(blocked)))
        self.assert_optimal(blocked)
        progress = []
        with self.assertRaises(AStarBudgetExceeded):
            astar_plan(
                make_initial_state(grid_size=3, block_count=1),
                max_states=1,
                on_progress=progress.append,
            )
        self.assertEqual(progress[-1].status, "BUDGET_EXCEEDED")
        self.assertEqual(progress[-1].discovered, 1)
        for invalid in (0, True, 1.5):
            with self.assertRaises(ValueError):
                astar_plan(done, max_states=invalid)

    def test_joint_congestion_requires_search_to_prove_unreachable(self):
        state = make_initial_state(
            grid_size=2,
            agent_positions=((1, 1), (2, 1)),
            source=(1, 1),
            destination=(2, 1),
            obstacles=frozenset({(1, 2), (2, 2)}),
            block_count=1,
        )
        self.assertTrue(math.isfinite(admissible_heuristic(state)))
        self.assertIsNone(astar_plan(state))
        self.assert_optimal(state)

    def test_pickup_is_optional_in_joint_search(self):
        state = make_initial_state(grid_size=2, block_count=1, agent_positions=((1, 1), (2, 2)))
        legal = legal_joint_actions(state)
        self.assertIn({1: Action("PICKUP"), 2: Action("WAIT")}, legal)
        self.assertIn({1: Action("WAIT"), 2: Action("WAIT")}, legal)
        self.assertIn({1: Action("DOWN"), 2: Action("UP")}, legal)

    def test_forcing_available_pickup_can_make_solution_longer(self):
        state = make_initial_state(
            grid_size=3,
            block_count=1,
            agent_positions=((1, 3), (2, 1)),
            source=(2, 3),
            destination=(1, 1),
            obstacles=frozenset({(1, 2), (3, 3)}),
        )
        self.assert_optimal(state, 4)
        forced = []
        for actions in legal_joint_actions(state):
            if any(action.kind == "PICKUP" for action in actions.values()):
                rest = breadth_first_plan(transition(state, actions))
                if rest is not None:
                    forced.append(1 + len(rest))
        self.assertEqual(min(forced), 5)

    def test_exhaustive_2x2_astar_against_reverse_graph(self):
        cells = [(1, 1), (1, 2), (2, 1), (2, 2)]
        checked = solvable = 0
        for source, destination in permutations(cells, 2):
            others = [p for p in cells if p not in (source, destination)]
            for obstacle_count in range(3):
                for obstacle_tuple in combinations(others, obstacle_count):
                    obstacles = frozenset(obstacle_tuple)
                    for agents in (1, 2):
                        for blocks in range(4):
                            states = small_layout_states(
                                source, destination, obstacles, agents, blocks
                            )
                            by_key, exact = reverse_distances(states)
                            for key, state in by_key.items():
                                h = admissible_heuristic(state)
                                self.assertGreaterEqual(h, 0)
                                if key in exact:
                                    self.assertLessEqual(h, exact[key], state)
                                    solvable += 1
                                if state.goal_reached:
                                    self.assertEqual(h, 0)
                                plan = astar_plan(state)
                                self.assertEqual(
                                    None if plan is None else len(plan), exact.get(key)
                                )
                                if plan is not None:
                                    final = state
                                    for actions in plan:
                                        final = transition(final, actions)
                                    self.assertTrue(final.goal_reached)
                                checked += 1
        self.assertEqual(checked, 30_672)
        self.assertEqual(solvable, 28_912)


if __name__ == "__main__":
    unittest.main()
