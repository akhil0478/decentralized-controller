from __future__ import annotations

import os
import pickle
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from math import exp, isfinite
from pathlib import Path

import torch
from torch import Tensor, nn

from .actions import Action, all_actions
from .coordinator import CoordinationResult
from .mcts import MCTSProgress, plan_mcts
from .search import legal_joint_actions
from .state import BlockStatus, WorldState

ACTION_KINDS = tuple(action.kind for action in all_actions())
ACTION_INDEX = {kind: index for index, kind in enumerate(ACTION_KINDS)}
GRID_CHANNELS = ("obstacles", "source", "destination", "empty_agents", "carrying_agents")
FEATURES = ("source_fraction", "stacked_fraction", "block_count_fraction", "remaining_steps")
TIME_SCALE = 64.0


@dataclass(frozen=True)
class EncodedState:
    grid: Tensor
    features: Tensor
    positions: Tensor
    agent_ids: tuple[int, ...]


def encode_state(state: WorldState, remaining_steps: int) -> EncodedState:
    """Encode coordinates as [row=y-1, column=x-1], with agents sorted by ID."""
    if type(remaining_steps) is not int or remaining_steps < 0:
        raise ValueError("remaining_steps must be a nonnegative integer")
    grid = torch.zeros((len(GRID_CHANNELS), state.grid_size, state.grid_size))
    for x, y in state.obstacles:
        grid[0, y - 1, x - 1] = 1
    for channel, (x, y) in ((1, state.source), (2, state.destination)):
        grid[channel, y - 1, x - 1] = 1
    agents = sorted(state.agents, key=lambda agent: agent.agent_id)
    for agent in agents:
        x, y = agent.position
        grid[4 if agent.has_block else 3, y - 1, x - 1] = 1
    count = len(state.blocks)
    source_count = sum(block.status == BlockStatus.SOURCE for block in state.blocks)
    features = torch.tensor(
        [
            source_count / max(1, count),
            state.stack_height / max(1, count),
            count / (count + 1),
            remaining_steps / TIME_SCALE,
        ],
        dtype=torch.float32,
    )
    positions = torch.tensor(
        [(agent.position[1] - 1, agent.position[0] - 1) for agent in agents],
        dtype=torch.long,
    )
    return EncodedState(grid, features, positions, tuple(agent.agent_id for agent in agents))


def action_masks(agent_ids: tuple[int, ...], joint_actions: list[dict[int, Action]]) -> Tensor:
    """Keep every primitive action that participates in a legal joint move."""
    mask = torch.zeros((len(agent_ids), len(ACTION_KINDS)), dtype=torch.bool)
    for row, agent_id in enumerate(agent_ids):
        for actions in joint_actions:
            mask[row, ACTION_INDEX[actions[agent_id].kind]] = True
    return mask


class PolicyValueCNN(nn.Module):
    """One shared policy head for all agent cells and one global team-value head."""

    def __init__(self, channels: int = 32):
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.channels = channels
        self.convolutions = nn.Sequential(
            nn.Conv2d(len(GRID_CHANNELS), channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(2 * channels + len(FEATURES), 64),
            nn.ReLU(),
            nn.Linear(64, len(ACTION_KINDS)),
        )
        self.value_head = nn.Sequential(
            nn.Linear(channels + len(FEATURES), 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, grid: Tensor, features: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        spatial = self.convolutions(grid)
        global_features = torch.cat((spatial.mean(dim=(2, 3)), features), dim=-1)
        batch_ids = torch.arange(grid.shape[0], device=grid.device)[:, None]
        local_features = spatial.permute(0, 2, 3, 1)[
            batch_ids, positions[:, :, 0], positions[:, :, 1]
        ]
        context = global_features[:, None, :].expand(-1, positions.shape[1], -1)
        logits = self.policy_head(torch.cat((local_features, context), dim=-1))
        value = self.value_head(global_features).squeeze(-1)
        return logits, value


def save_checkpoint(
    path: str | Path, model: PolicyValueCNN, *, discount: float = 0.99, metadata: dict | None = None
) -> None:
    if not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoding_version": 1,
        "actions": list(ACTION_KINDS),
        "grid_channels": list(GRID_CHANNELS),
        "features": list(FEATURES),
        "time_scale": TIME_SCALE,
        "channels": model.channels,
        "discount": discount,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "metadata": {} if metadata is None else metadata,
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".pt", delete=False
        ) as file:
            temporary = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> tuple[PolicyValueCNN, dict]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Cannot decode checkpoint {path}: {exc}") from exc
    expected = {
        "encoding_version": 1,
        "actions": list(ACTION_KINDS),
        "grid_channels": list(GRID_CHANNELS),
        "features": list(FEATURES),
        "time_scale": TIME_SCALE,
    }
    if not isinstance(payload, dict) or any(
        payload.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Checkpoint action order or state encoding is incompatible")
    discount = payload.get("discount", 0.0)
    if type(discount) not in (int, float) or not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("Checkpoint has an invalid discount")
    channels = payload.get("channels")
    tensors = payload.get("state_dict")
    if type(channels) is not int or channels < 1 or not isinstance(tensors, dict):
        raise ValueError("Checkpoint has invalid model metadata")
    model = PolicyValueCNN(channels)
    try:
        model.load_state_dict(tensors)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Checkpoint parameters are incompatible: {exc}") from exc
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Checkpoint contains nonfinite parameters")
    model.eval()
    return model, payload


class NeuralEvaluator:
    """Cache one frozen model's predictions for the duration of a single search."""

    def __init__(self, model: PolicyValueCNN, episode_end: int):
        self.model = model
        self.episode_end = episode_end
        self.cache: dict[WorldState, tuple[dict[int, list[float]], float]] = {}

    def predict(
        self, state: WorldState, candidates: list[dict[int, Action]] | None = None
    ) -> tuple[dict[int, list[float]], float]:
        if state not in self.cache:
            remaining = max(0, self.episode_end - state.timestep)
            encoded = encode_state(state, remaining)
            candidates = legal_joint_actions(state) if candidates is None else candidates
            mask = action_masks(encoded.agent_ids, candidates)
            with torch.inference_mode():
                logits, value = self.model(
                    encoded.grid[None], encoded.features[None], encoded.positions[None]
                )
                log_probabilities = logits[0].masked_fill(~mask, -torch.inf).log_softmax(dim=-1)
            self.cache[state] = (
                dict(zip(encoded.agent_ids, log_probabilities.tolist(), strict=True)),
                float(value.item()),
            )
        return self.cache[state]

    def value(self, state: WorldState) -> float:
        if state.goal_reached:
            return 1.0
        if state.timestep >= self.episode_end:
            return 0.0
        return self.predict(state)[1]

    def priors(self, state: WorldState, candidates: list[dict[int, Action]]) -> list[float]:
        log_probabilities, _ = self.predict(state, candidates)
        log_weights = [
            sum(
                log_probabilities[agent_id][ACTION_INDEX[action.kind]]
                for agent_id, action in actions.items()
            )
            for actions in candidates
        ]
        maximum = max(log_weights)
        return [exp(value - maximum) for value in log_weights]


class NeuralPlanner:
    """Use one checkpoint's policy and team-value estimates throughout an episode."""

    def __init__(
        self,
        model: PolicyValueCNN,
        *,
        episode_end: int,
        simulations: int = 128,
        max_depth: int = 16,
        discount: float = 0.99,
        on_progress: Callable[[MCTSProgress], None] | None = None,
        report_every: int = 128,
    ):
        self.model = model.eval()
        self.episode_end = episode_end
        self.simulations = simulations
        self.max_depth = max_depth
        self.discount = discount
        self.on_progress = on_progress
        self.report_every = report_every

    def __call__(self, state: WorldState) -> CoordinationResult:
        remaining = self.episode_end - state.timestep
        if remaining <= 0:
            raise ValueError("The neural planner's episode budget is exhausted")
        evaluator = NeuralEvaluator(self.model, self.episode_end)
        return plan_mcts(
            state,
            simulations=self.simulations,
            max_depth=min(self.max_depth, remaining),
            mode="puct",
            discount=self.discount,
            leaf_value=evaluator.value,
            policy_prior=evaluator.priors,
            on_progress=self.on_progress,
            report_every=self.report_every,
            episode_end=self.episode_end,
        )
