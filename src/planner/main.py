from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from .baselines import AStarBudgetExceeded, BFSBudgetExceeded, astar_plan, breadth_first_plan
from .constants import BLOCK_COUNT, GRID_SIZE
from .coordinator import CoordinationResult, movement_cost
from .evaluator import evaluate
from .simulator import SimulationResult, run
from .state import make_initial_state
from .transition import transition
from .visualize import animate, ascii_world


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the deterministic multi-agent planner.")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE)
    parser.add_argument("--blocks", type=int, default=BLOCK_COUNT)
    parser.add_argument(
        "--planner", choices=("greedy", "astar", "bfs", "uct", "puct", "cnn-puct"), default="greedy"
    )
    parser.add_argument("--checkpoint", type=Path, help="Trained checkpoint for cnn-puct.")
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--search-depth", type=int, default=16)
    parser.add_argument("--max-states", type=int, default=10_000, help="Exact-search state budget.")
    parser.add_argument("--torch-threads", type=int, default=1)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--quiet", action="store_true", help="Print only the summary.")
    output.add_argument("--json", action="store_true", help="Print a machine-readable summary.")
    parser.add_argument(
        "--animate", action="store_true", help="Show the executed trajectory with Matplotlib."
    )
    args = parser.parse_args(argv)
    if min(args.simulations, args.search_depth, args.torch_threads, args.max_states) < 1:
        parser.error("simulations, search-depth, torch-threads, and max-states must be positive")
    if args.max_steps < 0:
        parser.error("max_steps must be a nonnegative integer")
    if args.planner == "cnn-puct" and args.checkpoint is None:
        parser.error("cnn-puct requires --checkpoint")
    if args.checkpoint is not None and args.planner != "cnn-puct":
        parser.error("--checkpoint requires --planner cnn-puct")
    try:
        state = make_initial_state(grid_size=args.grid_size, block_count=args.blocks)
        planner = None
        if args.planner in {"astar", "bfs"}:
            result = _run_exact(state, args.planner, args.max_steps, args.max_states)
        elif args.planner in {"uct", "puct"}:
            from .mcts import plan_mcts

            planner = partial(
                plan_mcts,
                mode=args.planner,
                simulations=args.simulations,
                max_depth=args.search_depth,
                episode_end=state.timestep + args.max_steps,
            )
        elif args.planner == "cnn-puct":
            import torch

            from .neural import NeuralPlanner, load_checkpoint

            torch.set_num_threads(args.torch_threads)
            model, checkpoint = load_checkpoint(args.checkpoint)
            planner = NeuralPlanner(
                model,
                episode_end=state.timestep + args.max_steps,
                simulations=args.simulations,
                max_depth=args.search_depth,
                discount=checkpoint["discount"],
            )
        if args.planner not in {"astar", "bfs"}:
            result = run(
                state,
                max_steps=args.max_steps,
                planner=planner,
                stop_on_stall_or_cycle=planner is None,
            )
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            parser.error(
                "Install CNN dependencies with python -m pip install -r requirements-ml.txt"
            )
        raise
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))

    if args.json:
        print(
            json.dumps(
                {
                    "success": result.success,
                    "termination_reason": result.termination_reason,
                    "attempted_steps": len(result.steps),
                    "executed_steps": len(result.states) - 1,
                    "stack_height": result.final_state.stack_height,
                    "block_count": len(state.blocks),
                    "grid_size": state.grid_size,
                    "agent_count": len(state.agents),
                },
                sort_keys=True,
            )
        )
    else:
        planner_label = "deterministic baseline" if args.planner == "greedy" else args.planner
        print(f"Decentralized Multi-Agent Planner - {planner_label}")
        print("=" * 54)
        print(f"Success: {result.success}")
        print(f"Termination: {result.termination_reason}")
        print(f"Attempted steps: {len(result.steps)}")
        print(f"Executed timesteps: {len(result.states) - 1}")
        print(f"Final stack height: {result.final_state.stack_height}/{len(state.blocks)}")
        if not args.quiet:
            _print_steps(result)

    if args.animate:
        animate(result)
    return 0 if result.success else 1


def _run_exact(state, mode: str, max_steps: int, max_states: int) -> SimulationResult:
    if state.goal_reached or max_steps == 0:
        return run(state, max_steps=max_steps)
    solver = astar_plan if mode == "astar" else breadth_first_plan
    try:
        plan = solver(state, max_states=max_states)
    except (AStarBudgetExceeded, BFSBudgetExceeded):
        return SimulationResult((), state, False, "budget_exceeded")
    if plan is None:
        return SimulationResult((), state, False, "proven_unsolvable")

    steps = iter(plan)

    def planner(current):
        actions = next(steps)
        predicted = transition(current, actions)
        return CoordinationResult(
            actions=actions,
            decisions=(),
            priority=tuple(sorted(actions)),
            next_state=predicted,
            score=evaluate(predicted, movement_cost(actions)),
            accepted=True,
            rejection_reason=None,
            communication_events=(f"Exact plan mode={mode}",),
        )

    return run(state, max_steps=max_steps, planner=planner, stop_on_stall_or_cycle=False)


def _print_steps(result: SimulationResult) -> None:
    print()

    for step in result.steps:
        print(f"--- timestep {step.timestep} ---")
        print(ascii_world(step.before))
        print(f"Priority: {list(step.result.priority)}")
        for agent_id, action in sorted(step.result.actions.items()):
            print(f"A{agent_id}: {action.kind}")
        print(f"Score: {step.result.score.as_tuple()} | accepted={step.result.accepted}")
        for event in step.result.communication_events:
            print(event)
        if step.result.rejection_reason:
            print(f"Rejection: {step.result.rejection_reason}")
        print()

    print("Final state:")
    print(ascii_world(result.final_state))


if __name__ == "__main__":
    raise SystemExit(main())
