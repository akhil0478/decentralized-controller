from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter, process_time

from .actions import Action
from .search import legal_joint_actions
from .state import WorldState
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


class BFSBudgetExceeded(RuntimeError):
    """The state limit prevented BFS from determining the outcome."""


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

    if update_interval <= 0:
        raise ValueError("update_interval must be positive")

    queue = deque([(initial_state, [])])
    visited = {configuration_key(initial_state)}

    expanded = depth = max_depth = 0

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
            next_state = transition(state, actions)
            key = configuration_key(next_state)

            if key in visited:
                continue

            next_path = path + [actions]

            if next_state.goal_reached:
                max_depth = max(max_depth, len(next_path))

                report(
                    "Goal reached",
                    force=True,
                    extra_discovered=1,
                )

                return next_path

            if len(visited) >= max_states:
                report("Budget exhausted", force=True)
                raise BFSBudgetExceeded("BFS state budget exhausted")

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
    """Run the exact solver while plotting its progress in a Matplotlib window."""
    import matplotlib.pyplot as plt

    fig, (ax, panel) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        gridspec_kw={"width_ratios": [3, 1.5]},
        layout="constrained",
    )

    fig.suptitle("Breadth-first search")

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
        plan = breadth_first_plan(
            initial_state,
            max_states=max_states,
            on_progress=update,
            update_interval=update_interval,
        )

    except BFSBudgetExceeded:
        if hold and plt.fignum_exists(fig.number):
            plt.show(block=True)
        raise

    if hold and plt.fignum_exists(fig.number):
        plt.show(block=True)

    return plan
