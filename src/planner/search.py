from __future__ import annotations

from itertools import product

from .actions import Action, all_actions
from .constraints import joint_action_legal
from .state import WorldState


def legal_joint_actions(
    state: WorldState,
) -> list[dict[int, Action]]:
    """Enumerate every legal simultaneous action combination."""

    agent_ids = tuple(
        sorted(agent.agent_id for agent in state.agents)
    )

    possible_actions = all_actions()

    legal_combinations = []

    for combination in product(
        possible_actions,
        repeat=len(agent_ids),
    ):
        actions = dict(
            zip(agent_ids, combination, strict=True)
        )

        legal, _ = joint_action_legal(state, actions)

        if legal:
            legal_combinations.append(actions)

    return legal_combinations