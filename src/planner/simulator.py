from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from .coordinator import CoordinationResult, Evaluator, coordinate_once
from .evaluator import evaluate
from .state import WorldState
from .transition import transition

Planner = Callable[[WorldState], CoordinationResult]


@dataclass(frozen=True)
class StepLog:
    timestep: int
    before: WorldState
    result: CoordinationResult


@dataclass(frozen=True)
class SimulationResult:
    steps: tuple[StepLog, ...]
    final_state: WorldState
    success: bool
    termination_reason: str = "step_limit"

    @property
    def states(self) -> tuple[WorldState, ...]:
        """Executed trajectory, excluding rejected proposals."""
        initial = self.steps[0].before if self.steps else self.final_state
        return (
            initial,
            *(step.result.next_state for step in self.steps if step.result.accepted),
        )


def run(
    initial_state: WorldState,
    max_steps: int = 250,
    *,
    evaluator: Evaluator = evaluate,
    planner: Planner | None = None,
    stop_on_stall_or_cycle: bool = True,
) -> SimulationResult:
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")

    state = initial_state
    logs: list[StepLog] = []

    if state.goal_reached:
        return SimulationResult((), state, True, "goal_reached")

    visited = {_configuration(state)} if stop_on_stall_or_cycle else set()

    for _ in range(max_steps):
        if planner is None:
            result = coordinate_once(state, evaluator=evaluator)
        else:
            result = planner(state)

        # Treat a planner's successor as a claim, never as authoritative state.
        # Freeze the action dictionary relative to later planner calls.
        if isinstance(result.actions, dict):
            result = replace(result, actions=dict(result.actions))
        if result.accepted:
            reason = None
            try:
                successor = transition(state, result.actions)
            except ValueError as exc:
                reason = str(exc)
            else:
                if result.next_state != successor:
                    reason = "Planner successor does not match the authoritative transition"
                else:
                    result = replace(result, next_state=successor)
            if reason is not None:
                result = replace(
                    result,
                    accepted=False,
                    rejection_reason=reason,
                    communication_events=(
                        *result.communication_events,
                        f"SIMULATOR_REJECTED {reason}",
                    ),
                )

        logs.append(StepLog(state.timestep, state, result))

        if not result.accepted:
            # Keep the proposal in the log, but do not execute a rejected action.
            return SimulationResult(tuple(logs), state, False, "rejected")

        state = result.next_state

        if state.goal_reached:
            return SimulationResult(tuple(logs), state, True, "goal_reached")

        if stop_on_stall_or_cycle:
            if all(action.kind == "WAIT" for action in result.actions.values()):
                return SimulationResult(tuple(logs), state, False, "stalled")

            configuration = _configuration(state)

            if configuration in visited:
                return SimulationResult(tuple(logs), state, False, "cycle_detected")

            visited.add(configuration)

    return SimulationResult(tuple(logs), state, False, "step_limit")


def _configuration(state: WorldState) -> tuple:
    """Identify task configurations without the clock or previous velocity."""
    return (
        tuple(
            (a.agent_id, a.position, a.carrying)
            for a in sorted(state.agents, key=lambda a: a.agent_id)
        ),
        tuple(
            (b.block_id, b.status, b.carrier, b.stack_level)
            for b in sorted(state.blocks, key=lambda b: b.block_id)
        ),
    )
