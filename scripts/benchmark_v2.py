"""Reproducible, dependency-free planning baselines for V2."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.planner.baselines import (
    AStarBudgetExceeded,
    BFSBudgetExceeded,
    astar_plan,
    breadth_first_plan,
)
from src.planner.coordinator import movement_cost
from src.planner.mcts import plan_mcts
from src.planner.simulator import run
from src.planner.state import make_initial_state
from src.planner.transition import transition


def scenarios():
    """Fixed, explicitly named cases; do not drop a case because a planner fails."""
    wall = dict(
        grid_size=5,
        block_count=2,
        source=(1, 5),
        destination=(5, 1),
        obstacles=frozenset({(3, 2), (3, 3), (3, 4)}),
    )
    return {
        "2x2_zero_blocks": make_initial_state(
            grid_size=2, block_count=0, agent_positions=((1, 1),)
        ),
        "2x2_single": make_initial_state(grid_size=2, block_count=1, agent_positions=((1, 1),)),
        "2x2_joint": make_initial_state(
            grid_size=2, block_count=2, agent_positions=((1, 1), (2, 2))
        ),
        "3x3_single": make_initial_state(grid_size=3, block_count=1, agent_positions=((1, 1),)),
        "4x4_one_block": make_initial_state(
            grid_size=4, block_count=1, agent_positions=((1, 3), (2, 4))
        ),
        "4x4_two_blocks": make_initial_state(
            grid_size=4, block_count=2, agent_positions=((1, 3), (2, 4))
        ),
        "4x4_obstacle_detour": make_initial_state(
            grid_size=4,
            block_count=1,
            agent_positions=((1, 1),),
            obstacles=frozenset({(1, 2), (2, 2), (3, 2)}),
        ),
        "5x5_wall_near": make_initial_state(agent_positions=((2, 5), (1, 4)), **wall),
        "5x5_wall_split": make_initial_state(agent_positions=((1, 4), (4, 1)), **wall),
        "5x5_corridor": make_initial_state(
            grid_size=5,
            block_count=2,
            agent_positions=((2, 3), (4, 3)),
            source=(1, 3),
            destination=(5, 3),
            obstacles=frozenset(
                (x, y) for x in range(1, 6) for y in range(1, 6) if y != 3 and (x, y) != (3, 2)
            ),
        ),
        "3x3_disconnected": make_initial_state(
            grid_size=3,
            block_count=1,
            agent_positions=((1, 1),),
            obstacles=frozenset({(1, 2), (2, 1)}),
        ),
        "2x2_joint_congestion": make_initial_state(
            grid_size=2,
            block_count=1,
            agent_positions=((1, 1), (2, 1)),
            source=(1, 1),
            destination=(2, 1),
            obstacles=frozenset({(1, 2), (2, 2)}),
        ),
    }


def plan_metrics(state, actions):
    """Replay every action through the authoritative transition."""
    moves = waits = 0
    for joint in actions:
        state = transition(state, joint)
        moves += movement_cost(joint)
        waits += sum(action.kind == "WAIT" for action in joint.values())
    return {
        "executed_steps": len(actions),
        "moves": moves,
        "waits": waits,
        "delivered": state.stack_height,
        "success": state.goal_reached,
    }


def exact_metrics(state, solver, max_states):
    progress = []
    try:
        solution = solver(state, max_states=max_states, on_progress=progress.append)
    except (AStarBudgetExceeded, BFSBudgetExceeded):
        status = "budget_exceeded"
        solution = None
    else:
        status = "proven_unsolvable" if solution is None else "solved_optimal"
    metrics = plan_metrics(state, solution or [])
    if solution is not None and not metrics["success"]:
        raise AssertionError("Exact plan failed replay")
    return {**metrics, "status": status, "search": asdict(progress[-1])}


def online_metrics(state, mode, max_steps, simulations, depth):
    planner = (
        None
        if mode == "greedy"
        else partial(
            plan_mcts,
            mode=mode,
            simulations=simulations,
            max_depth=depth,
            episode_end=state.timestep + max_steps,
        )
    )
    start = perf_counter()
    result = run(
        state, max_steps=max_steps, planner=planner, stop_on_stall_or_cycle=planner is None
    )
    elapsed = perf_counter() - start
    metrics = plan_metrics(
        state, [step.result.actions for step in result.steps if step.result.accepted]
    )
    if metrics["success"] != result.success:
        raise AssertionError("Simulator and replay disagree")
    return {
        **metrics,
        "status": result.termination_reason,
        "elapsed_seconds": elapsed,
        "mean_seconds_per_attempt": elapsed / len(result.steps) if result.steps else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-states", type=int, default=30_000)
    parser.add_argument("--max-steps", type=int, default=48)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--include-mcts", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.max_states, args.max_steps, args.simulations, args.depth) < 1:
        parser.error("All limits must be positive")
    if args.output is not None and args.output.exists():
        parser.error("Refusing to overwrite an existing benchmark")
    results = {}
    for name, state in scenarios().items():
        print(f"Running {name}", file=sys.stderr)
        measurements = {
            "scenario": {
                "grid_size": state.grid_size,
                "block_count": len(state.blocks),
                "source": state.source,
                "destination": state.destination,
                "obstacles": sorted(state.obstacles),
                "agent_positions": [agent.position for agent in state.agents],
            },
            "astar": exact_metrics(state, astar_plan, args.max_states),
            "bfs": exact_metrics(state, breadth_first_plan, args.max_states),
        }
        a, b = measurements["astar"], measurements["bfs"]
        if "budget_exceeded" not in (a["status"], b["status"]) and (
            a["status"],
            a["executed_steps"],
        ) != (b["status"], b["executed_steps"]):
            raise AssertionError(f"A* and BFS disagree on {name}")
        modes = ("greedy", "uct", "puct") if args.include_mcts else ("greedy",)
        for mode in modes:
            measurements[mode] = online_metrics(
                state, mode, args.max_steps, args.simulations, args.depth
            )
        results[name] = measurements
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "settings": {
            "max_states": args.max_states,
            "online_max_steps": args.max_steps,
            "mcts_simulations": args.simulations,
            "mcts_depth": args.depth,
            "mcts_discount": 0.99,
            "include_mcts": args.include_mcts,
        },
        "results": results,
    }
    # Preserve the original 7x7 greedy baseline, whose full BFS is expensive.
    report["original_greedy_demo"] = online_metrics(make_initial_state(), "greedy", 250, 64, 16)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
