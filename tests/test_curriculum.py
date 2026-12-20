from __future__ import annotations

import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.planner.actions import Action
from src.planner.baselines import astar_plan, breadth_first_plan, configuration_key
from src.planner.curriculum import (
    LEVELS,
    SPLITS,
    Label,
    Layout,
    enumerate_layouts,
    enumerate_states,
    exact_reverse_graph,
    layout_partitions,
    random_state,
    recovery_states,
    solve_episode,
)
from src.planner.expert_dataset import (
    DISCOUNT,
    SMALL_HORIZONS,
    decode_state,
    generate_dataset,
    iter_rows,
    make_records,
    merge_record,
    resolve_known_labels,
    state_payload,
    targets,
    verify_dataset,
)
from src.planner.search import legal_joint_actions
from src.planner.state import make_initial_state
from src.planner.transition import transition


class CurriculumTests(unittest.TestCase):
    def test_exhaustive_state_counts(self):
        layouts = list(enumerate_layouts(2, (0, 1, 2)))
        self.assertEqual(len(layouts), 48)
        counts = {}
        for level in ("C1", "C2", "C3", "C4"):
            _, (agents,), blocks = LEVELS[level]
            counts[level] = sum(
                1
                for layout in layouts
                for block_count in blocks
                for _ in enumerate_states(layout, agents, block_count)
            )
        self.assertEqual(counts, {"C1": 576, "C2": 5760, "C3": 1560, "C4": 22776})
        self.assertEqual(sum(counts.values()), 30672)

    def test_exact_graph_includes_all_optimal_actions_not_only_first(self):
        layout = Layout(2, (1, 2), (2, 1), frozenset())
        graph = exact_reverse_graph(enumerate_states(layout, 2, 1))
        ties = 0
        for key, state in graph.states.items():
            label = graph.label(key)
            plan = breadth_first_plan(state)
            self.assertEqual(label.distance, None if plan is None else len(plan))
            self.assertTrue(label.complete_action_set)
            if not plan:
                self.assertFalse(label.optimal_actions)
                continue
            # Independent BFS for every legal successor verifies the FULL set.
            optimal = []
            for actions in legal_joint_actions(state):
                suffix = breadth_first_plan(transition(state, actions))
                if suffix is not None and len(suffix) + 1 == len(plan):
                    optimal.append(actions)
            self.assertEqual(tuple(optimal), label.optimal_actions)
            ties += len(optimal) > 1
        self.assertGreater(ties, 0)

    def test_reverse_graph_does_not_reverse_impossible_physical_actions(self):
        layout = Layout(2, (1, 1), (2, 1), frozenset({(1, 2), (2, 2)}))
        graph = exact_reverse_graph(enumerate_states(layout, 2, 1))
        initial = make_initial_state(
            grid_size=2,
            source=layout.source,
            destination=layout.destination,
            obstacles=layout.obstacles,
            agent_positions=((1, 1), (2, 1)),
            block_count=1,
        )
        self.assertEqual(graph.label(configuration_key(initial)).status, "PROVEN_UNSOLVABLE")
        self.assertTrue(any(graph.label(key).distance == 0 for key in graph.states))

    def test_symmetry_groups_never_split(self):
        layout = Layout(3, (1, 1), (3, 2), frozenset({(2, 1), (2, 2)}))
        mirror = Layout(3, (3, 1), (1, 2), frozenset({(2, 1), (2, 2)}))
        self.assertNotEqual(layout.layout_id, mirror.layout_id)
        self.assertEqual(layout.group_id, mirror.group_id)
        layouts = list(enumerate_layouts(3, (2,)))
        mapping = layout_partitions(layouts, 19)
        self.assertEqual(set(mapping.values()), set(SPLITS))
        self.assertEqual(mapping[layout.group_id], mapping[mirror.group_id])
        self.assertEqual(mapping, layout_partitions(list(reversed(layouts)), 19))

    def test_targets_are_horizon_aware_and_budget_unknown(self):
        label = Label("SOLVED_OPTIMAL", 3, ({1: Action("WAIT")},), False)
        self.assertEqual(targets(label, 2), (0.0, False))
        self.assertEqual(targets(label, 3), (DISCOUNT**3, True))
        self.assertEqual(targets(label, 100), (DISCOUNT**3, True))
        self.assertEqual(targets(Label("SOLVED_OPTIMAL", 0, (), True), 0), (1.0, False))
        self.assertEqual(targets(Label("PROVEN_UNSOLVABLE", None, (), True), 16), (0.0, False))
        self.assertEqual(targets(Label("BUDGET_EXCEEDED", None, (), False), 16), (None, False))

    def test_partial_roundtrip_and_time_independence(self):
        layout = Layout(2, (1, 2), (2, 1), frozenset())
        state = next(
            s
            for s in enumerate_states(layout, 2, 3)
            if s.stack_height == 1 and all(a.has_block for a in s.agents)
        )
        self.assertEqual(decode_state(state_payload(state)), state)
        self.assertEqual(state_payload(state), state_payload(state.with_updates(timestep=42)))
        self.assertEqual(state_payload(state)["carried_block_count"], 2)
        self.assertEqual(state_payload(state)["source_block_count"], 0)

    def test_sampled_suffixes_and_recovery(self):
        layout = Layout(3, (2, 3), (1, 1), frozenset({(1, 2), (3, 3)}))
        initial = make_initial_state(
            grid_size=3,
            source=layout.source,
            destination=layout.destination,
            obstacles=layout.obstacles,
            agent_positions=((1, 3), (2, 1)),
            block_count=1,
        )
        expert = solve_episode(initial, 30000)
        self.assertEqual(expert.status, "SOLVED_OPTIMAL")
        self.assertEqual(len(expert.plan), 4)
        for state, label in expert.labels():
            self.assertEqual(len(astar_plan(state)), label.distance)
            self.assertEqual(label.complete_action_set, state.goal_reached)
        probes = list(recovery_states(expert, random.Random(7)))
        self.assertIn("alternative_pickup", {probe.origin for probe in probes})
        self.assertIn("congestion", {probe.origin for probe in probes})
        for probe in probes:
            self.assertEqual(Layout.from_state(probe.state), layout)
            self.assertEqual(probe.state.timestep, 0)
            solved = solve_episode(probe.state, 30000)
            if probe.origin == "alternative_pickup":
                self.assertGreaterEqual(len(solved.plan), probe.optimal_next_distance)
        for seed in range(10):
            partial = random_state(layout, 2, 1, random.Random(seed), partial=True)
            self.assertTrue(any(a.has_block for a in partial.agents))

    def test_budget_record_is_not_supervised_and_exact_proof_can_promote(self):
        initial = make_initial_state(grid_size=3, block_count=1, agent_positions=((1, 1),))
        layout = Layout.from_state(initial)
        unknown = solve_episode(initial, 1)
        self.assertEqual(unknown.status, "BUDGET_EXCEEDED")
        _, label = next(unknown.labels())
        kwargs = dict(layout=layout, level="C5", split="train", seed=19, origin="initial")
        rows = list(make_records(initial, label, (0, 32), episode_id="unknown", **kwargs))
        self.assertTrue(all(row["value_target"] is None for row in rows))
        self.assertFalse(any(row["policy_target_enabled"] for row in rows))
        self.assertTrue(all(not row["value_target_enabled"] for row in rows))
        records = {}
        for row in rows:
            merge_record(records, row)
        known = solve_episode(initial, 30000)
        _, label = next(known.labels())
        for row in make_records(initial, label, (4,), episode_id="proof", **kwargs):
            merge_record(records, row)
        resolve_known_labels(records)
        promoted = [row for row in records.values() if row["remaining_time"] == 32][0]
        self.assertEqual(promoted["teacher_status"], "SOLVED_OPTIMAL")
        self.assertEqual(promoted["episode_id"], "unknown")
        self.assertEqual(promoted["label_episode_id"], "proof")
        self.assertTrue(promoted["policy_target_enabled"])
        self.assertTrue(math.isclose(promoted["value_target"], DISCOUNT**label.distance))

    def test_dataset_generation_is_reproducible_and_verifiable(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "one", Path(directory) / "two"
            # Force budget exhaustion in the sampled pilot to exercise unknown labels.
            settings = dict(levels=("C1", "C5"), seed=19, max_states=1)
            first = generate_dataset(a, **settings)
            second = generate_dataset(b, **settings)
            self.assertEqual(first, second)
            self.assertEqual(first["levels"]["C1"]["astar_crosschecked_states"], 576)
            self.assertGreater(first["levels"]["C5"]["attempt_statuses"]["BUDGET_EXCEEDED"], 0)
            result = verify_dataset(a)
            self.assertGreaterEqual(result["verified_records"], 576 * len(SMALL_HORIZONS))
            for name in first["files"]:
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            status = Counter(
                row["teacher_status"]
                for split in SPLITS
                for row in iter_rows(a / "C5" / f"{split}.jsonl.gz")
            )
            self.assertGreater(status["BUDGET_EXCEEDED"], 0)
            with self.assertRaises(FileExistsError):
                generate_dataset(a, **settings)
            with (a / "C1" / "train.jsonl.gz").open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_dataset(a)


if __name__ == "__main__":
    unittest.main()
