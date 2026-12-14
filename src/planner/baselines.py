from __future__ import annotations

from collections import deque

from .actions import Action
from .search import legal_joint_actions
from .state import WorldState
from .transition import transition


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
    initial_state: WorldState, *, max_states: int = 10_000
) -> list[dict[int, Action]] | None:
    """Find a minimum-timestep plan for a tiny scenario.

    Return None only when the reachable task configurations are exhausted.
    Raise RuntimeError when the state budget prevents a complete search.
    """
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    if initial_state.goal_reached:
        return []

    queue = deque([(initial_state, [])])
    visited = {configuration_key(initial_state)}

    while queue:
        state, path = queue.popleft()
        for actions in legal_joint_actions(state):
            next_state = transition(state, actions)
            key = configuration_key(next_state)
            if key in visited:
                continue

            next_path = path + [actions]
            if next_state.goal_reached:
                return next_path
            if len(visited) >= max_states:
                raise RuntimeError("BFS state budget exhausted")

            visited.add(key)
            queue.append((next_state, next_path))

    return None
