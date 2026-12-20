from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count
from math import inf, isfinite
from time import perf_counter, process_time

from .actions import Action
from .distance_fields import distance_fields
from .search import legal_joint_actions
from .state import BlockStatus, WorldState
from .transition import transition


@dataclass(frozen=True)
class BFSProgress:
    discovered: int
    expanded: int
    queued: int
    depth: int
    max_depth: int
    cpu_seconds: float
    elapsed_seconds: float
    status: str
    generated: int = 0


class BFSBudgetExceeded(RuntimeError):
    """The state limit prevented BFS from determining the outcome."""


class AStarBudgetExceeded(RuntimeError):
    """The state limit prevented A* from determining the outcome."""


@dataclass(frozen=True)
class AStarProgress(BFSProgress):
    """Exact search progress. Queued counts heap entries, including stale ones."""


def configuration_key(state: WorldState) -> tuple:
    """Task identity under the current time-independent movement rules."""
    return (
        state.grid_size,
        state.source,
        state.destination,
        state.obstacles,
        state.stack_height,
        tuple(
            (agent.agent_id, agent.position, agent.carrying)
            for agent in sorted(state.agents, key=lambda agent: agent.agent_id)
        ),
        tuple(
            (block.block_id, block.status, block.carrier, block.stack_level)
            for block in sorted(state.blocks, key=lambda block: block.block_id)
        ),
    )


def admissible_heuristic(state: WorldState) -> int | float:
    """Optimistic remaining joint timesteps (not a sum of agent travel times).

    Relax all agent-agent constraints. Give each agent its earliest possible
    next source delivery, including delivery of any block it already carries.
    Each subsequent delivery requires at least a return trip and another
    pickup, loaded trip, and drop. Merging these optimistic delivery schedules
    gives a lower bound on when the final source block can be delivered.
    The carrying and workload bounds are individually admissible too.
    Infinity proves static unreachability, not search-budget exhaustion.
    """
    if state.goal_reached:
        return 0
    source, destination, transfer = distance_fields(state)
    stock = sum(block.status == BlockStatus.SOURCE for block in state.blocks)
    carried = [
        destination.get(agent.position, inf) + 1 for agent in state.agents if agent.has_block
    ]
    carrying_bound = max(carried, default=0)
    if carrying_bound == inf:
        return inf
    if not stock:
        return carrying_bound
    if transfer == inf:
        return inf

    delivery = transfer + 2
    cycle = transfer + delivery
    earliest = []
    for agent in state.agents:
        if agent.has_block:
            finish = destination.get(agent.position, inf) + 1 + cycle
        else:
            finish = source.get(agent.position, inf) + delivery
        if finish != inf:
            earliest.append(finish)
    if not earliest:
        return inf
    heapify(earliest)
    schedule_bound = 0
    for _ in range(stock):
        schedule_bound = heappop(earliest)
        heappush(earliest, schedule_bound + cycle)
    work = sum(carried) + stock * delivery
    workload_bound = (work + len(state.agents) - 1) // len(state.agents)
    return max(carrying_bound, schedule_bound, workload_bound)


def astar_plan(
    initial_state: WorldState,
    *,
    max_states: int = 10_000,
    on_progress: Callable[[AStarProgress], None] | None = None,
    update_interval: float = 0.25,
) -> list[dict[int, Action]] | None:
    """Return a provably shortest joint plan, or None for proven unsolvability.

    The budget counts distinct admitted configurations including the root.
    Budget exhaustion raises AStarBudgetExceeded. No movement, wait or pickup
    is pruned based on its direction; only dominated costs and statically
    impossible states are discarded. Previously expanded states may reopen.
    """
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    if not isfinite(update_interval) or update_interval <= 0:
        raise ValueError("update_interval must be finite and positive")

    wall_start = perf_counter()
    cpu_start = process_time()
    last_update = wall_start
    observer_cpu = 0.0
    serial = count()
    root = configuration_key(initial_state)
    best_cost = {root: 0}
    parents: dict[tuple, tuple[tuple, dict[int, Action]]] = {}
    initial_h = admissible_heuristic(initial_state)
    frontier = [(initial_h, initial_h, next(serial), 0, root, initial_state)]
    expanded = generated = depth = max_depth = 0

    def report(status: str = "Searching", *, force: bool = False):
        nonlocal last_update, observer_cpu
        if on_progress is None:
            return
        now = perf_counter()
        if not force and now - last_update < update_interval:
            return
        before = process_time()
        on_progress(
            AStarProgress(
                discovered=len(best_cost),
                expanded=expanded,
                generated=generated,
                queued=len(frontier),
                depth=depth,
                max_depth=max_depth,
                cpu_seconds=max(0.0, before - cpu_start - observer_cpu),
                elapsed_seconds=now - wall_start,
                status=status,
            )
        )
        observer_cpu += process_time() - before
        last_update = perf_counter()

    report(force=True)
    while frontier:
        _, h, _, g, key, state = heappop(frontier)
        if best_cost[key] != g:
            continue
        depth = g
        if state.goal_reached:
            path = []
            while key != root:
                key, actions = parents[key]
                path.append(actions)
            report("SOLVED_OPTIMAL", force=True)
            return list(reversed(path))
        if h == inf:
            continue
        expanded += 1
        for actions in legal_joint_actions(state):
            generated += 1
            successor = transition(state, actions)
            next_key = configuration_key(successor)
            next_g = g + 1
            if next_g >= best_cost.get(next_key, inf):
                continue
            next_h = admissible_heuristic(successor)
            if next_h == inf:
                continue
            if next_key not in best_cost and len(best_cost) >= max_states:
                report("BUDGET_EXCEEDED", force=True)
                raise AStarBudgetExceeded("A* state budget exhausted")
            best_cost[next_key] = next_g
            parents[next_key] = (key, actions)
            max_depth = max(max_depth, next_g)
            heappush(
                frontier,
                (next_g + next_h, next_h, next(serial), next_g, next_key, successor),
            )
        report()

    report("PROVEN_UNSOLVABLE", force=True)
    return None


def breadth_first_plan(
    initial_state: WorldState,
    *,
    max_states: int = 10_000,
    on_progress: Callable[[BFSProgress], None] | None = None,
    update_interval: float = 0.25,
) -> list[dict[int, Action]] | None:
    """Return a shortest plan, or None only after exhausting reachable states."""
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")

    if not isfinite(update_interval) or update_interval <= 0:
        raise ValueError("update_interval must be finite and positive")

    queue = deque([(initial_state, [])])
    visited = {configuration_key(initial_state)}

    expanded = generated = depth = max_depth = 0

    wall_start = perf_counter()
    cpu_start = process_time()
    last_update = wall_start
    render_cpu = 0.0

    def report(status="Searching", *, force=False, extra_discovered=0):
        nonlocal last_update, render_cpu

        if on_progress is None:
            return

        now = perf_counter()

        if not force and now - last_update < update_interval:
            return

        snapshot = BFSProgress(
            discovered=len(visited) + extra_discovered,
            expanded=expanded,
            queued=len(queue),
            depth=depth,
            max_depth=max_depth,
            cpu_seconds=max(0.0, process_time() - cpu_start - render_cpu),
            elapsed_seconds=now - wall_start,
            status=status,
            generated=generated,
        )

        before = process_time()
        on_progress(snapshot)
        render_cpu += process_time() - before
        last_update = perf_counter()

    if initial_state.goal_reached:
        queue.clear()
        report("Goal reached", force=True)
        return []

    report(force=True)

    while queue:
        state, path = queue.popleft()

        expanded += 1
        depth = len(path)

        for actions in legal_joint_actions(state):
            generated += 1
            next_state = transition(state, actions)
            key = configuration_key(next_state)

            if key in visited:
                continue

            if len(visited) >= max_states:
                report("Budget exhausted", force=True)
                raise BFSBudgetExceeded("BFS state budget exhausted")

            next_path = path + [actions]

            if next_state.goal_reached:
                max_depth = max(max_depth, len(next_path))

                report(
                    "Goal reached",
                    force=True,
                    extra_discovered=1,
                )

                return next_path

            visited.add(key)
            queue.append((next_state, next_path))

            max_depth = max(max_depth, len(next_path))

        report()

    report("Unreachable", force=True)
    return None


def breadth_first_plan_visualized(
    initial_state: WorldState,
    *,
    max_states: int = 10_000,
    update_interval: float = 0.25,
    hold: bool = True,
) -> list[dict[int, Action]] | None:
    """Retain the independent BFS progress display for reference experiments."""
    return _visualized(
        breadth_first_plan, "Breadth-first search", initial_state, max_states, update_interval, hold
    )


def astar_plan_visualized(
    initial_state: WorldState,
    *,
    max_states: int = 10_000,
    update_interval: float = 0.25,
    hold: bool = True,
) -> list[dict[int, Action]] | None:
    """Run A* while plotting its discovery, expansion and queue statistics."""
    return _visualized(astar_plan, "A* search", initial_state, max_states, update_interval, hold)


def _visualized(solver, title, initial_state, max_states, update_interval, hold):
    import matplotlib.pyplot as plt

    fig, (ax, panel) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        gridspec_kw={"width_ratios": [3, 1.5]},
        layout="constrained",
    )

    fig.suptitle(title)

    times = []
    discovered = []
    expanded = []
    queued = []

    # Initialize graph lines.

    (discovered_line,) = ax.plot([], [], label="Discovered", color="tab:blue")

    (expanded_line,) = ax.plot([], [], label="Expanded", color="tab:orange")

    (queue_line,) = ax.plot([], [], label="In queue", color="tab:green")

    ax.set_xlabel("Search CPU time (s)")
    ax.set_ylabel("Number of states")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    # Statistics panel.

    panel.axis("off")

    stats = panel.text(
        0.02,
        0.98,
        "",
        va="top",
        family="monospace",
        fontsize=11,
        transform=panel.transAxes,
    )

    def update(progress: BFSProgress):

        if not plt.fignum_exists(fig.number):
            return

        times.append(progress.cpu_seconds)
        discovered.append(progress.discovered)
        expanded.append(progress.expanded)
        queued.append(progress.queued)

        # Update graph data.

        discovered_line.set_data(times, discovered)
        expanded_line.set_data(times, expanded)
        queue_line.set_data(times, queued)

        # Expand the axes dynamically.

        ax.set_xlim(0, max(0.01, times[-1] * 1.05))
        ax.set_ylim(0, max(10, discovered[-1] * 1.10))

        rate = progress.expanded / progress.elapsed_seconds if progress.elapsed_seconds > 0 else 0.0

        # Update statistics.

        stats.set_text(
            f"Status: {progress.status}\n\n"
            f"Discovered:   {progress.discovered:,}\n"
            f"Expanded:     {progress.expanded:,}\n"
            f"In queue:     {progress.queued:,}\n"
            f"Current depth:{progress.depth:>8}\n"
            f"Max depth:    {progress.max_depth:,}\n\n"
            f"Expanded/s:   {rate:,.1f}\n"
            f"CPU time:     {progress.cpu_seconds:.2f}s\n"
            f"Elapsed:      {progress.elapsed_seconds:.2f}s\n"
            f"State budget: {max_states:,}"
        )

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    plt.show(block=False)

    try:
        plan = solver(
            initial_state,
            max_states=max_states,
            on_progress=update,
            update_interval=update_interval,
        )

    except (BFSBudgetExceeded, AStarBudgetExceeded):
        if hold and plt.fignum_exists(fig.number):
            plt.show(block=True)
        raise

    if hold and plt.fignum_exists(fig.number):
        plt.show(block=True)

    return plan
