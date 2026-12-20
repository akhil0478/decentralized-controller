"""Exact curriculum teachers; no neural dependencies or training side effects."""

from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, permutations
from typing import Literal

from .actions import Action, manhattan
from .baselines import AStarBudgetExceeded, astar_plan, configuration_key
from .coordinator import CoordinationResult, movement_cost
from .evaluator import evaluate
from .search import legal_joint_actions
from .simulator import run
from .state import AgentState, BlockState, BlockStatus, Position, WorldState
from .transition import transition

JointAction = dict[int, Action]
TeacherStatus = Literal["SOLVED_OPTIMAL", "PROVEN_UNSOLVABLE", "BUDGET_EXCEEDED"]
SPLITS = ("train", "validation", "test")
LEVELS = {
    "C1": (2, (1,), (0, 1)),
    "C2": (2, (1,), (2, 3)),
    "C3": (2, (2,), (0, 1)),
    "C4": (2, (2,), (2, 3)),
    "C5": (3, (1,), (1, 2, 3)),
    "C6": (3, (2,), (1, 2, 3)),
    "C7": (3, (3,), (1, 2, 3)),
    "C8": (4, (1, 2, 3), (1, 2, 3, 4)),
    "C9": (5, (1, 2, 3), (1, 2, 3, 4)),
}


def stable_id(value) -> str:
    """Stable across processes and hash seeds."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class Layout:
    grid_size: int
    source: Position
    destination: Position
    obstacles: frozenset[Position]

    @cached_property
    def cells(self) -> tuple[Position, ...]:
        return tuple(
            (x, y)
            for x in range(1, self.grid_size + 1)
            for y in range(1, self.grid_size + 1)
            if (x, y) not in self.obstacles
        )

    @classmethod
    def from_state(cls, state: WorldState) -> Layout:
        return cls(state.grid_size, state.source, state.destination, state.obstacles)

    @property
    def key(self) -> tuple:
        return self.grid_size, self.source, self.destination, tuple(sorted(self.obstacles))

    @cached_property
    def layout_id(self) -> str:
        return stable_id(self.key)

    @cached_property
    def group_id(self) -> str:
        """All eight dihedral transforms share a group; service roles remain distinct."""
        n = self.grid_size

        def transform(p: Position, swap: bool, rx: bool, ry: bool) -> Position:
            x, y = p[::-1] if swap else p
            return (n + 1 - x if rx else x, n + 1 - y if ry else y)

        variants = []
        for swap in (False, True):
            for rx in (False, True):
                for ry in (False, True):
                    variants.append(
                        (
                            n,
                            transform(self.source, swap, rx, ry),
                            transform(self.destination, swap, rx, ry),
                            tuple(sorted(transform(p, swap, rx, ry) for p in self.obstacles)),
                        )
                    )
        return stable_id(min(variants))


def enumerate_layouts(grid_size: int, obstacle_counts: Sequence[int]) -> Iterator[Layout]:
    cells = tuple((x, y) for x in range(1, grid_size + 1) for y in range(1, grid_size + 1))
    for source, destination in permutations(cells, 2):
        available = tuple(p for p in cells if p not in (source, destination))
        for count in obstacle_counts:
            for obstacles in combinations(available, count):
                yield Layout(grid_size, source, destination, frozenset(obstacles))


def enumerate_states(layout: Layout, agent_count: int, block_count: int) -> Iterator[WorldState]:
    """All placements, ownership assignments and stack orders with consecutive IDs.

    Absolute time and previous velocity are fixed to zero because neither changes
    the current transition rules. Block IDs and stack order are NOT collapsed.
    """
    ids = tuple(range(1, block_count + 1))
    for positions in permutations(layout.cells, agent_count):
        for delivered in range(block_count + 1):
            for carrying in range(min(agent_count, block_count - delivered) + 1):
                for carriers in combinations(range(agent_count), carrying):
                    for allocated in permutations(ids, delivered + carrying):
                        owners = dict(zip(carriers, allocated[delivered:], strict=True))
                        by_id = {block: agent + 1 for agent, block in owners.items()}
                        levels = {block: i + 1 for i, block in enumerate(allocated[:delivered])}
                        yield WorldState(
                            agents=tuple(
                                AgentState(i + 1, position, carrying=owners.get(i))
                                for i, position in enumerate(positions)
                            ),
                            blocks=tuple(
                                BlockState(block, BlockStatus.STACKED, stack_level=levels[block])
                                if block in levels
                                else BlockState(block, BlockStatus.CARRIED, carrier=by_id[block])
                                if block in by_id
                                else BlockState(block)
                                for block in ids
                            ),
                            stack_height=delivered,
                            grid_size=layout.grid_size,
                            source=layout.source,
                            destination=layout.destination,
                            obstacles=layout.obstacles,
                        )


def layout_partitions(layouts: Sequence[Layout], seed: int) -> dict[str, str]:
    """Assign whole symmetry groups; guarantee nonempty holdouts per finite pool."""
    groups = sorted({layout.group_id for layout in layouts}, key=lambda g: stable_id([seed, g]))
    if len(groups) < 3:
        raise ValueError("At least three layout groups are needed for held-out partitions")
    n_holdout = max(1, len(groups) * 15 // 100)
    train_end = len(groups) - 2 * n_holdout
    return {
        group: ("train" if i < train_end else "validation" if i < train_end + n_holdout else "test")
        for i, group in enumerate(groups)
    }


@dataclass(frozen=True)
class Label:
    status: TeacherStatus
    distance: int | None
    optimal_actions: tuple[JointAction, ...]
    complete_action_set: bool


@dataclass
class ExactGraph:
    states: dict[tuple, WorldState]
    edges: dict[tuple, list[tuple[JointAction, tuple]]]
    distances: dict[tuple, int]

    def label(self, key: tuple) -> Label:
        d = self.distances.get(key)
        if d is None:
            return Label("PROVEN_UNSOLVABLE", None, (), True)
        optimal = tuple(
            action for action, child in self.edges[key] if self.distances.get(child) == d - 1
        )
        if bool(optimal) != (d > 0):
            raise AssertionError("Exact graph lost an optimal continuation")
        return Label("SOLVED_OPTIMAL", d, optimal, True)


def exact_reverse_graph(states: Iterator[WorldState]) -> ExactGraph:
    """Build reverse edges from real forward transitions, stopping at goals."""
    by_key = {}
    for state in states:
        key = configuration_key(state)
        if key in by_key:
            raise AssertionError("Duplicate enumerated configuration")
        by_key[key] = state
    edges = {key: [] for key in by_key}
    reverse = {key: [] for key in by_key}
    distances = {}
    for key, state in by_key.items():
        if state.goal_reached:
            distances[key] = 0
            continue
        for actions in legal_joint_actions(state):
            child = configuration_key(transition(state, actions))
            if child not in by_key:
                raise AssertionError("Enumerated universe is not closed under transitions")
            edges[key].append((actions, child))
            reverse[child].append(key)
    queue = deque(distances)
    while queue:
        current = queue.popleft()
        for parent in reverse[current]:
            if parent not in distances:
                distances[parent] = distances[current] + 1
                queue.append(parent)
    return ExactGraph(by_key, edges, distances)


def replay_expert(state: WorldState, plan: Sequence[JointAction]) -> tuple[WorldState, ...]:
    """Replay the entire expert path through the independently checking simulator."""
    pending = iter(plan)

    def planner(current):
        actions = next(pending)
        successor = transition(current, actions)
        return CoordinationResult(
            actions=actions,
            decisions=(),
            priority=tuple(sorted(actions)),
            next_state=successor,
            score=evaluate(successor, movement_cost(actions)),
            accepted=True,
            rejection_reason=None,
            communication_events=(),
        )

    result = run(state, max_steps=len(plan), planner=planner, stop_on_stall_or_cycle=False)
    if not result.success or len(result.steps) != len(plan):
        raise AssertionError("Expert trajectory failed authoritative replay")
    return result.states


@dataclass(frozen=True)
class ExpertEpisode:
    initial: WorldState
    status: TeacherStatus
    plan: tuple[JointAction, ...] | None
    states: tuple[WorldState, ...]
    expanded: int
    discovered: int
    generated: int

    def labels(self) -> Iterator[tuple[WorldState, Label]]:
        if self.plan is None:
            yield self.initial, Label(self.status, None, (), self.status == "PROVEN_UNSOLVABLE")
            return
        for i, state in enumerate(self.states):
            d = len(self.plan) - i
            yield state, Label("SOLVED_OPTIMAL", d, (self.plan[i],) if d else (), d == 0)


def solve_episode(state: WorldState, max_states: int) -> ExpertEpisode:
    progress = []
    try:
        result = astar_plan(state, max_states=max_states, on_progress=progress.append)
    except AStarBudgetExceeded:
        status = "BUDGET_EXCEEDED"
        result = None
    else:
        status = "PROVEN_UNSOLVABLE" if result is None else "SOLVED_OPTIMAL"
    final = progress[-1]
    plan = None if result is None else tuple(result)
    states = () if plan is None else replay_expert(state, plan)
    return ExpertEpisode(
        state, status, plan, states, final.expanded, final.discovered, final.generated
    )


def random_state(
    layout: Layout, agent_count: int, block_count: int, rng: random.Random, *, partial=False
) -> WorldState:
    """Generate valid initial or partial states with resource ownership intact."""
    positions = rng.sample(layout.cells, agent_count)
    if partial and block_count:
        delivered = rng.randrange(block_count)  # include unfinished tasks only
        carrying = rng.randint(int(delivered == 0), min(agent_count, block_count - delivered))
    else:
        delivered = carrying = 0
    ids = rng.sample(range(1, block_count + 1), delivered + carrying)
    carriers = rng.sample(range(agent_count), carrying)
    owners = dict(zip(carriers, ids[delivered:], strict=True))
    by_id = {block: agent + 1 for agent, block in owners.items()}
    levels = {block: i + 1 for i, block in enumerate(ids[:delivered])}
    return WorldState(
        agents=tuple(AgentState(i + 1, p, carrying=owners.get(i)) for i, p in enumerate(positions)),
        blocks=tuple(
            BlockState(block, BlockStatus.STACKED, stack_level=levels[block])
            if block in levels
            else BlockState(block, BlockStatus.CARRIED, carrier=by_id[block])
            if block in by_id
            else BlockState(block)
            for block in range(1, block_count + 1)
        ),
        stack_height=delivered,
        grid_size=layout.grid_size,
        source=layout.source,
        destination=layout.destination,
        obstacles=layout.obstacles,
    )


def reset_snapshot(state: WorldState) -> WorldState:
    """A new episode from a legal task configuration; clock/velocity do not matter."""
    return state.with_updates(
        timestep=0,
        agents=tuple(AgentState(a.agent_id, a.position, carrying=a.carrying) for a in state.agents),
    )


@dataclass(frozen=True)
class RecoveryProbe:
    origin: str
    state: WorldState
    parent_step: int | None = None
    alternative_action: JointAction | None = None
    optimal_next_distance: int | None = None


def recovery_states(episode: ExpertEpisode, rng: random.Random) -> Iterator[RecoveryProbe]:
    """Recovery probes: legal random walk, partial states, and alternate legal choices."""
    initial = episode.initial
    layout = Layout.from_state(initial)
    yield RecoveryProbe(
        "random_partial",
        random_state(layout, len(initial.agents), len(initial.blocks), rng, partial=True),
    )
    state = initial
    for _ in range(3):
        if state.goal_reached:
            break
        state = transition(state, rng.choice(legal_joint_actions(state)))
    yield RecoveryProbe("random_legal_walk", reset_snapshot(state))
    if len(initial.agents) > 1:
        # Cluster the agents around the source without violating occupancy.
        cells = list(layout.cells)
        rng.shuffle(cells)
        cells.sort(key=lambda p: manhattan(p, layout.source))
        clustered = initial.with_updates(
            agents=tuple(
                AgentState(agent.agent_id, cell, carrying=agent.carrying)
                for agent, cell in zip(initial.agents, cells[: len(initial.agents)], strict=True)
            )
        )
        yield RecoveryProbe("congestion", clustered)

    if not episode.plan:
        return
    indices = list(range(len(episode.plan)))
    rng.shuffle(indices)
    perturbation_found = False
    pickup_found = False
    for i in indices:
        before = episode.states[i]
        chosen = episode.plan[i]
        alternatives = [
            action
            for action in legal_joint_actions(before)
            if action != chosen
            and configuration_key(transition(before, action))
            != configuration_key(episode.states[i + 1])
        ]
        if not alternatives:
            continue
        if not perturbation_found:
            action = rng.choice(alternatives)
            yield RecoveryProbe(
                "expert_perturbation",
                reset_snapshot(transition(before, action)),
                i,
                action,
                len(episode.plan) - i - 1,
            )
            perturbation_found = True
        if not pickup_found:
            pickups = [
                action
                for action in alternatives
                if any(a.kind == "PICKUP" and chosen[j].kind != "PICKUP" for j, a in action.items())
            ]
            if pickups:
                action = rng.choice(pickups)
                # The alternative pickup may also be optimal; measure, do not assume.
                yield RecoveryProbe(
                    "alternative_pickup",
                    reset_snapshot(transition(before, action)),
                    i,
                    action,
                    len(episode.plan) - i - 1,
                )
                pickup_found = True
        if perturbation_found and pickup_found:
            break
