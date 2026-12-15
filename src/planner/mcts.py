from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from math import inf, isfinite, log, sqrt
from time import perf_counter

from .actions import Action
from .coordinator import CoordinationResult
from .evaluator import evaluate
from .search import legal_joint_actions
from .state import BlockStatus, Position, WorldState
from .transition import transition


@lru_cache(maxsize=128)
def _service_distances(
    grid_size: int, obstacles: frozenset[Position], target: Position
) -> dict[Position, int]:
    """Shortest static distances to any cell adjacent to a service location."""
    distances = {}
    queue = deque()
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        cell = (target[0] + dx, target[1] + dy)
        if all(1 <= coordinate <= grid_size for coordinate in cell) and cell not in obstacles:
            distances[cell] = 0
            queue.append(cell)

    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            cell = (x + dx, y + dy)
            if (
                all(1 <= coordinate <= grid_size for coordinate in cell)
                and cell not in obstacles
                and cell not in distances
            ):
                distances[cell] = distances[(x, y)] + 1
                queue.append(cell)

    return distances


def heuristic_value(state: WorldState) -> float:
    """Obstacle-aware progress estimate in [0, 1], with 1 reserved for success."""
    if state.goal_reached:
        return 1.0

    source_distances = _service_distances(state.grid_size, state.obstacles, state.source)
    destination_distances = _service_distances(state.grid_size, state.obstacles, state.destination)

    credit = float(state.stack_height)
    for agent in state.agents:
        if agent.has_block:
            distance = destination_distances.get(agent.position, inf)
            credit += 1.0 / (2.0 + distance)

    empty_distance = min(
        (
            source_distances.get(agent.position, inf)
            for agent in state.agents
            if not agent.has_block
        ),
        default=inf,
    )
    transfer_distance = min(
        (
            destination_distances.get(cell, inf)
            for cell, distance in source_distances.items()
            if distance == 0
        ),
        default=inf,
    )
    source_count = sum(block.status == BlockStatus.SOURCE for block in state.blocks)
    credit += source_count / (3.0 + empty_distance + transfer_distance)

    return credit / len(state.blocks)


@dataclass
class Edge:
    actions: dict[int, Action]
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    child: Node | None = None

    @property
    def mean_value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class Node:
    state: WorldState
    visits: int = 0
    edges: list[Edge] = field(default_factory=list)


@dataclass(frozen=True)
class ActionStatistics:
    actions: dict[int, Action]
    visits: int
    mean_value: float
    prior: float


@dataclass(frozen=True)
class SearchResult:
    actions: dict[int, Action]
    root_visits: int
    statistics: tuple[ActionStatistics, ...]


@dataclass(frozen=True)
class RootActionProgress:
    actions: tuple[tuple[int, Action], ...]
    visits: int
    mean_value: float
    prior: float


@dataclass(frozen=True)
class MCTSProgress:
    """A read-only snapshot taken after a simulation has backed up its value."""

    mode: str
    timestep: int
    completed: int
    budget: int
    elapsed_seconds: float
    mean_root_value: float
    root_actions: tuple[RootActionProgress, ...]

    @property
    def normalized_entropy(self) -> float:
        """Shannon entropy of visit shares, divided by log(number of legal actions)."""
        if len(self.root_actions) <= 1 or self.completed == 0:
            return 0.0
        shares = (action.visits / self.completed for action in self.root_actions if action.visits)
        return -sum(share * log(share) for share in shares) / log(len(self.root_actions))


def search_mcts(
    state: WorldState,
    *,
    simulations: int = 512,
    max_depth: int = 16,
    mode: str = "uct",
    exploration: float = 1.4,
    discount: float = 0.99,
    leaf_value: Callable[[WorldState], float] = heuristic_value,
    policy_prior: Callable[[WorldState, list[dict[int, Action]]], Sequence[float]] | None = None,
    on_progress: Callable[[MCTSProgress], None] | None = None,
    report_every: int = 128,
) -> SearchResult:
    for name, value in (
        ("simulations", simulations),
        ("max_depth", max_depth),
        ("report_every", report_every),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if mode not in {"uct", "puct"}:
        raise ValueError("mode must be 'uct' or 'puct'")
    if not isfinite(exploration) or exploration <= 0:
        raise ValueError("exploration must be finite and positive")
    if not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")
    if state.goal_reached:
        raise ValueError("Search requires an unfinished task")

    def selection_score(node: Node, edge: Edge) -> float:
        if mode == "uct":
            if edge.visits == 0:
                return inf
            bonus = sqrt(log(max(1, node.visits)) / edge.visits)
        else:
            bonus = edge.prior * sqrt(max(1, node.visits)) / (1 + edge.visits)

        return edge.mean_value + exploration * bonus

    root = Node(state)
    search_start = perf_counter() if on_progress is not None else 0.0
    observer_seconds = 0.0

    for completed in range(1, simulations + 1):
        node = root
        path = []

        for _ in range(max_depth):
            if node.state.goal_reached:
                break

            if not node.edges:
                actions = legal_joint_actions(node.state)
                priors = (
                    [1.0] * len(actions)
                    if policy_prior is None
                    else [float(value) for value in policy_prior(node.state, actions)]
                )
                if len(priors) != len(actions) or any(
                    not isfinite(value) or value < 0 for value in priors
                ):
                    raise ValueError(
                        "Policy priors must be finite nonnegative weights, one per action"
                    )
                total = sum(priors)
                if not isfinite(total) or total <= 0:
                    raise ValueError("Policy priors must have a finite positive sum")
                node.edges = [
                    Edge(action, prior / total)
                    for action, prior in zip(actions, priors, strict=True)
                ]

            edge = max(node.edges, key=lambda candidate: selection_score(node, candidate))
            path.append((node, edge))

            if edge.child is None:
                edge.child = Node(transition(node.state, edge.actions))
                node = edge.child
                break

            node = edge.child

        value = 1.0 if node.state.goal_reached else float(leaf_value(node.state))
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Leaf values must be finite and in [0, 1]")

        node.visits += 1

        for parent, edge in reversed(path):
            value *= discount
            edge.visits += 1
            edge.value_sum += value
            parent.visits += 1

        if on_progress is not None and (
            completed in (1, simulations) or completed % report_every == 0
        ):
            now = perf_counter()
            on_progress(
                MCTSProgress(
                    mode=mode,
                    timestep=state.timestep,
                    completed=completed,
                    budget=simulations,
                    elapsed_seconds=now - search_start - observer_seconds,
                    mean_root_value=sum(edge.value_sum for edge in root.edges) / completed,
                    root_actions=tuple(
                        RootActionProgress(
                            tuple(sorted(edge.actions.items())),
                            edge.visits,
                            edge.mean_value,
                            edge.prior,
                        )
                        for edge in root.edges
                    ),
                )
            )
            observer_seconds += perf_counter() - now

    best = max(root.edges, key=lambda edge: (edge.visits, edge.mean_value))
    statistics = tuple(
        ActionStatistics(edge.actions, edge.visits, edge.mean_value, edge.prior)
        for edge in root.edges
    )

    return SearchResult(best.actions, root.visits, statistics)


def plan_mcts(
    state: WorldState,
    *,
    simulations: int = 512,
    max_depth: int = 16,
    mode: str = "uct",
    discount: float = 0.99,
    leaf_value: Callable[[WorldState], float] = heuristic_value,
    policy_prior: Callable[[WorldState, list[dict[int, Action]]], Sequence[float]] | None = None,
    on_progress: Callable[[MCTSProgress], None] | None = None,
    report_every: int = 128,
) -> CoordinationResult:
    search = search_mcts(
        state,
        simulations=simulations,
        max_depth=max_depth,
        mode=mode,
        discount=discount,
        leaf_value=leaf_value,
        policy_prior=policy_prior,
        on_progress=on_progress,
        report_every=report_every,
    )
    next_state = transition(state, search.actions)

    return CoordinationResult(
        actions=search.actions,
        decisions=(),
        priority=tuple(sorted(search.actions)),
        next_state=next_state,
        score=evaluate(next_state),
        accepted=True,
        rejection_reason=None,
        communication_events=(f"MCTS mode={mode} simulations={search.root_visits}",),
    )
