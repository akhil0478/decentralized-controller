from __future__ import annotations

import unittest

from src.planner.baselines import (
    BFSBudgetExceeded,
    astar_plan,
    astar_plan_visualized,
    breadth_first_plan,
)
from src.planner.mcts import search_mcts
from src.planner.search_visualize import MCTSProgressChart, plot_deliveries
from src.planner.simulator import run
from src.planner.state import make_initial_state


class ProgressTests(unittest.TestCase):
    def test_astar_visualization_preserves_exact_result(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("Install requirements.txt to test Matplotlib rendering")
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, "all")
        state = make_initial_state(agent_positions=((1, 1),), grid_size=3, block_count=1)
        self.assertEqual(astar_plan_visualized(state, hold=False), astar_plan(state))
        plt.gcf().canvas.draw()
        self.assertEqual(len(plt.gcf().axes), 2)

    def test_bfs_reports_budget_limit_before_raising(self):
        state = make_initial_state(agent_positions=((1, 1),), grid_size=3)
        samples = []
        with self.assertRaises(BFSBudgetExceeded):
            breadth_first_plan(state, max_states=1, on_progress=samples.append)
        self.assertEqual(samples[-1].status, "Budget exhausted")
        self.assertEqual(samples[-1].discovered, 1)

    def test_sampled_statistics_preserve_search_result(self):
        state = make_initial_state(agent_positions=((1, 1), (3, 3)), grid_size=3)
        for mode in ("uct", "puct"):
            with self.subTest(mode=mode):
                samples = []
                settings = dict(mode=mode, simulations=35)
                observed = search_mcts(
                    state, on_progress=samples.append, report_every=16, **settings
                )
                self.assertEqual(observed, search_mcts(state, **settings))
                self.assertEqual([sample.completed for sample in samples], [1, 16, 32, 35])
                self.assertEqual(len(samples[-1].root_actions), len(observed.statistics))
                for sample in samples:
                    self.assertEqual(
                        sum(action.visits for action in sample.root_actions), sample.completed
                    )
                    self.assertAlmostEqual(sum(action.prior for action in sample.root_actions), 1)
                    self.assertGreaterEqual(sample.normalized_entropy, 0)
                    self.assertLessEqual(sample.normalized_entropy, 1 + 1e-12)

    def test_dashboard_and_deliveries_render_without_gui(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("Install requirements.txt to test Matplotlib rendering")
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, "all")
        state = make_initial_state(agent_positions=((1, 1),), grid_size=3, block_count=1)
        chart = MCTSProgressChart(show=False)
        search_mcts(state, simulations=4, report_every=2, on_progress=chart)
        figure = plt.gcf()
        figure.canvas.draw()
        self.assertEqual(len(figure.axes), 3)
        self.assertEqual(list(figure.axes[1].lines[0].get_xdata()), [1, 2, 4])

        search_mcts(state.with_updates(timestep=1), simulations=3, mode="puct", on_progress=chart)
        self.assertEqual(list(figure.axes[1].lines[0].get_xdata()), [1, 3])

        result = run(state, max_steps=20)
        comparison = plot_deliveries({"greedy": result})
        comparison.canvas.draw()
        self.assertEqual(
            list(comparison.axes[0].lines[0].get_ydata()),
            [item.stack_height for item in result.states],
        )
