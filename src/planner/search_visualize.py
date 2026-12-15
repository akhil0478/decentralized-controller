from __future__ import annotations

from time import perf_counter

from .mcts import MCTSProgress
from .simulator import SimulationResult


class MCTSProgressChart:
    """A live dashboard that reuses its axes for each real planning decision."""

    def __init__(self, *, show: bool = True):
        import matplotlib.pyplot as plt

        self._plt = plt
        self._show = show
        self._figure, (self._actions, self._values, self._exploration) = plt.subplots(
            1, 3, figsize=(14, 4.8), layout="constrained"
        )
        self._figure.suptitle("Waiting for the first MCTS simulation")
        self._history: list[MCTSProgress] = []
        self._last_draw = float("-inf")
        if show:
            plt.show(block=False)

    def __call__(self, progress: MCTSProgress) -> None:
        if not self._plt.fignum_exists(self._figure.number):
            return
        if progress.completed == 1:
            self._history.clear()
        self._history.append(progress)

        now = perf_counter()
        if progress.completed not in (1, progress.budget) and now - self._last_draw < 0.25:
            return
        self._draw(progress)
        self._figure.canvas.draw_idle()
        if self._show:
            self._figure.canvas.flush_events()
        self._last_draw = perf_counter()

    def _draw(self, progress: MCTSProgress) -> None:
        actions, values, exploration = self._actions, self._values, self._exploration
        for axis in (actions, values, exploration):
            axis.clear()
            axis.grid(axis="x" if axis is actions else "y", alpha=0.25)
            axis.set_axisbelow(True)

        ranked = sorted(
            progress.root_actions,
            key=lambda action: (action.visits, action.mean_value),
            reverse=True,
        )
        shown, remaining = ranked[:5], ranked[5:]
        labels = [", ".join(f"{i}:{a.kind}" for i, a in item.actions) for item in shown]
        visit_shares = [item.visits / progress.completed for item in shown]
        priors = [item.prior for item in shown]
        if remaining:
            labels.append(f"Other ({len(remaining)})")
            visit_shares.append(sum(item.visits for item in remaining) / progress.completed)
            priors.append(sum(item.prior for item in remaining))
        y = range(len(labels))
        actions.barh([i - 0.17 for i in y], visit_shares, height=0.3, label="Visit share")
        actions.barh([i + 0.17 for i in y], priors, height=0.3, label="Prior")
        actions.set(
            yticks=list(y),
            yticklabels=labels,
            xlim=(0, 1),
            title="Root joint actions",
            xlabel="Fraction of visits or prior mass",
        )
        actions.invert_yaxis()
        actions.legend(loc="lower right", fontsize=8)

        counts = [point.completed for point in self._history]
        values.plot(
            counts,
            [point.mean_root_value for point in self._history],
            "o-",
            markersize=3,
            label="Mean backed-up root value",
        )
        values.set(xlabel="Simulations", ylabel="Discounted value", ylim=(0, 1.02))
        values.set_title("Search value")

        exploration.plot(
            counts,
            [point.normalized_entropy for point in self._history],
            "o-",
            markersize=3,
            label="Visit entropy",
        )
        coverage = [
            sum(item.visits > 0 for item in point.root_actions) / len(point.root_actions)
            for point in self._history
        ]
        exploration.plot(counts, coverage, "o-", markersize=3, label="Legal actions visited")
        exploration.set(
            xlabel="Simulations",
            ylim=(0, 1.02),
            title="Root exploration",
        )
        exploration.legend(loc="best", fontsize=8)

        elapsed = progress.elapsed_seconds
        rate = f"  ·  {progress.completed / elapsed:,.0f} sims/s" if elapsed > 0 else ""
        self._figure.suptitle(
            f"{progress.mode.upper()}  ·  world timestep {progress.timestep}  ·  "
            f"{progress.completed:,}/{progress.budget:,} simulations{rate}"
        )


def plot_deliveries(results: dict[str, SimulationResult]):
    """Compare executed task progress, not internal MCTS simulation timesteps."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for mode, result in results.items():
        states = result.states
        steps = list(range(len(states)))
        stacks = [state.stack_height for state in states]
        (line,) = ax.step(
            steps, stacks, where="post", label=f"{mode.upper()} ({result.termination_reason})"
        )
        ax.scatter(steps[-1], stacks[-1], color=line.get_color(), s=25, zorder=3)
    ax.set(title="Task progress by planner", xlabel="Executed timesteps", ylabel="Blocks delivered")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    ax.legend()
    return fig
