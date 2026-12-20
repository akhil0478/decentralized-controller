"""V2 agent-conditioned policy/value network. V1 lives unchanged in neural.py."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor, nn

from .actions import all_actions
from .distance_fields import distance_fields
from .state import BlockStatus, WorldState

ENCODING_VERSION = 2
ARCHITECTURE_VERSION = 1
ARCHITECTURE = "agent-conditioned-shared-cnn"
ACTION_KINDS = tuple(action.kind for action in all_actions())
ACTION_INDEX = {kind: i for i, kind in enumerate(ACTION_KINDS)}
GRID_CHANNELS = (
    "obstacles",
    "source",
    "destination",
    "empty_agents",
    "carrying_agents",
    "source_distance",
    "destination_distance",
    "ego_empty",
    "ego_carrying",
)
FEATURES = (
    "grid_size",
    "agent_count",
    "total_block_count",
    "source_block_count",
    "carrying_agent_count",
    "delivered_block_count",
    "remaining_steps",
)
# Fixed (not per-state) scales preserve counts. Inputs above a scale are not clipped.
FEATURE_SCALES = (8.0, 4.0, 4.0, 4.0, 4.0, 4.0, 64.0)
UNREACHABLE_DISTANCE = -1.0
DISTANCE_NORMALIZATION = "shortest_service_distance/(grid_size**2-1)"
COORDINATES = "row=y-1,column=x-1"


@dataclass(frozen=True)
class EncodedState:
    """All ego views and one ego-free global view of a single world."""

    policy_grids: Tensor  # [agents, 9, H, W]
    global_grid: Tensor  # [9, H, W], ego channels zero
    features: Tensor  # [7]
    positions: Tensor  # [agents, (row, column)]
    agent_ids: tuple[int, ...]
    goal_reached: bool
    remaining_steps: int


def encode_state(state: WorldState, remaining_steps: int) -> EncodedState:
    """Construct finite float32 inputs using the authoritative static distance fields."""
    if type(remaining_steps) is not int or remaining_steps < 0:
        raise ValueError("remaining_steps must be a nonnegative integer")
    size = state.grid_size
    grid = torch.zeros((len(GRID_CHANNELS), size, size), dtype=torch.float32)
    for x, y in state.obstacles:
        grid[0, y - 1, x - 1] = 1
    for channel, (x, y) in ((1, state.source), (2, state.destination)):
        grid[channel, y - 1, x - 1] = 1

    agents = sorted(state.agents, key=lambda a: a.agent_id)
    positions = [(a.position[1] - 1, a.position[0] - 1) for a in agents]
    for a, (row, col) in zip(agents, positions, strict=True):
        grid[4 if a.has_block else 3, row, col] = 1

    denominator = size * size - 1
    source, destination, _ = distance_fields(state)
    for channel, distances in ((5, source), (6, destination)):
        grid[channel] = torch.tensor(
            [
                [
                    distances[(x, y)] / denominator if (x, y) in distances else UNREACHABLE_DISTANCE
                    for x in range(1, size + 1)
                ]
                for y in range(1, size + 1)
            ],
            dtype=torch.float32,
        )

    # One copy per ego, not one parameter set per ego. Global grid stays ego-free.
    policy_grids = grid.unsqueeze(0).expand(len(agents), -1, -1, -1).clone()
    for i, (a, (row, col)) in enumerate(zip(agents, positions, strict=True)):
        policy_grids[i, 8 if a.has_block else 7, row, col] = 1

    raw = (
        size,
        len(agents),
        len(state.blocks),
        sum(b.status == BlockStatus.SOURCE for b in state.blocks),
        sum(a.has_block for a in agents),
        state.stack_height,
        remaining_steps,
    )
    features = torch.tensor(
        [value / scale for value, scale in zip(raw, FEATURE_SCALES, strict=True)],
        dtype=torch.float32,
    )
    return EncodedState(
        policy_grids,
        grid,
        features,
        torch.tensor(positions, dtype=torch.long),
        tuple(a.agent_id for a in agents),
        state.goal_reached,
        remaining_steps,
    )


def encode_for_agent(state: WorldState, agent_id: int, remaining_steps: int) -> Tensor:
    """Return that agent's [9,H,W] view; encode_state is more efficient for all agents."""
    encoded = encode_state(state, remaining_steps)
    if agent_id not in encoded.agent_ids:
        raise KeyError(f"Unknown agent {agent_id}")
    return encoded.policy_grids[encoded.agent_ids.index(agent_id)]


@dataclass(frozen=True)
class EncodedBatch:
    policy_grids: Tensor  # [B, N, 9, H, W]
    global_grids: Tensor  # [B, 9, H, W]
    features: Tensor  # [B, 7]
    positions: Tensor  # [B, N, 2]
    agent_ids: tuple[tuple[int, ...], ...]  # mapping only, never a neural input
    goal_reached: Tensor  # [B] bool
    remaining_steps: Tensor  # [B] long

    def to(self, device: torch.device | str) -> EncodedBatch:
        return replace(
            self,
            policy_grids=self.policy_grids.to(device),
            global_grids=self.global_grids.to(device),
            features=self.features.to(device),
            positions=self.positions.to(device),
            goal_reached=self.goal_reached.to(device),
            remaining_steps=self.remaining_steps.to(device),
        )


def collate_states(examples: Sequence[EncodedState]) -> EncodedBatch:
    """Batch equal grid shapes and agent counts, without spatial/agent padding."""
    if not examples:
        raise ValueError("Cannot collate an empty batch")
    first = examples[0].policy_grids.shape
    if any(e.policy_grids.shape != first for e in examples):
        raise ValueError("Batch examples must have equal grid dimensions and agent counts")
    return EncodedBatch(
        torch.stack([e.policy_grids for e in examples]),
        torch.stack([e.global_grid for e in examples]),
        torch.stack([e.features for e in examples]),
        torch.stack([e.positions for e in examples]),
        tuple(e.agent_ids for e in examples),
        torch.tensor([e.goal_reached for e in examples], dtype=torch.bool),
        torch.tensor([e.remaining_steps for e in examples], dtype=torch.long),
    )


@dataclass(frozen=True)
class PolicyValueOutput:
    policy_logits: Tensor  # [B,N,7] raw, not masked or normalized
    raw_values: Tensor  # [B] sigmoid head, usable for supervised value loss
    values: Tensor  # [B] terminal/deadline overrides for execution/search


class AgentPolicyValueCNN(nn.Module):
    """Three shared convolution layers, one shared policy head, one team-value head."""

    def __init__(self, channels: int = 32, hidden_size: int = 64):
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        self.channels = channels
        self.hidden_size = hidden_size
        self.convolutions = nn.Sequential(
            nn.Conv2d(len(GRID_CHANNELS), channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(2 * channels + len(FEATURES), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(ACTION_KINDS)),
        )
        self.value_head = nn.Sequential(
            nn.Linear(channels + len(FEATURES), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )
        # The versioned encoding and checkpoint contract is float32.
        self.float()

    def forward(self, batch: EncodedBatch) -> PolicyValueOutput:
        b, n, c, height, width = batch.policy_grids.shape
        if (
            b < 1
            or n < 1
            or height < 2
            or height != width
            or c != len(GRID_CHANNELS)
            or batch.global_grids.shape != (b, c, height, width)
            or batch.features.shape != (b, len(FEATURES))
            or batch.positions.shape != (b, n, 2)
            or batch.goal_reached.shape != (b,)
            or batch.remaining_steps.shape != (b,)
        ):
            raise ValueError("Incompatible V2 input tensor shapes")
        # Feed all ego views and the ego-free team view through the *same* trunk.
        # Enforce the ego-free branch inside the model as well as in the encoder.
        global_view = torch.cat(
            (batch.global_grids[:, :7], torch.zeros_like(batch.global_grids[:, 7:])), dim=1
        )
        grids = torch.cat((batch.policy_grids, global_view[:, None]), dim=1)
        trunk = self.convolutions(grids.reshape(b * (n + 1), c, height, width))
        spatial = trunk.reshape(b, n + 1, self.channels, height, width)
        ego_spatial = spatial[:, :n]
        pooled = ego_spatial.mean(dim=(-1, -2))
        batch_ids = torch.arange(b, device=trunk.device)[:, None]
        ego_ids = torch.arange(n, device=trunk.device)[None, :]
        local = ego_spatial.permute(0, 1, 3, 4, 2)[
            batch_ids, ego_ids, batch.positions[..., 0], batch.positions[..., 1]
        ]
        common = batch.features[:, None, :].expand(-1, n, -1)
        logits = self.policy_head(torch.cat((local, pooled, common), dim=-1))

        value_context = torch.cat((spatial[:, n].mean(dim=(-1, -2)), batch.features), dim=-1)
        raw_values = self.value_head(value_context).squeeze(-1)
        # Goal takes precedence over timeout, including a goal reached at time zero.
        values = torch.where(
            batch.goal_reached,
            torch.ones_like(raw_values),
            torch.where(batch.remaining_steps == 0, torch.zeros_like(raw_values), raw_values),
        )
        return PolicyValueOutput(logits, raw_values, values)


def architecture_metadata() -> dict:
    """All encoding/architecture conventions must match on checkpoint load."""
    return {
        "architecture": ARCHITECTURE,
        "architecture_version": ARCHITECTURE_VERSION,
        "encoding_version": ENCODING_VERSION,
        "actions": list(ACTION_KINDS),
        "grid_channels": list(GRID_CHANNELS),
        "features": list(FEATURES),
        "feature_scales": list(FEATURE_SCALES),
        "distance_normalization": DISTANCE_NORMALIZATION,
        "unreachable_distance": UNREACHABLE_DISTANCE,
        "coordinates": COORDINATES,
        "convolution_layers": 3,
        "kernel_size": 3,
        "padding": 1,
        "value_view": "ego_channels_zero",
        "dtype": "float32",
    }


def _validate_tensors(model: AgentPolicyValueCNN, tensors: dict) -> None:
    expected = model.state_dict()
    if not isinstance(tensors, dict) or set(tensors) != set(expected):
        raise ValueError("Checkpoint parameter names are incompatible")
    for name, reference in expected.items():
        tensor = tensors[name]
        if (
            not isinstance(tensor, Tensor)
            or tensor.shape != reference.shape
            or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Incompatible or nonfinite parameter: {name}")


def _validate_metadata(metadata: dict) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a JSON-compatible dictionary")
    try:
        json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint metadata must be finite and JSON-compatible") from exc


def save_checkpoint(
    path: str | Path,
    model: AgentPolicyValueCNN,
    *,
    discount: float = 0.99,
    metadata: dict | None = None,
) -> None:
    """Save to a fresh path atomically; refuse to overwrite any prior checkpoint."""
    if type(discount) not in (int, float) or not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")
    if not isinstance(model, AgentPolicyValueCNN):
        raise ValueError("Only a V2 AgentPolicyValueCNN can use this checkpoint format")
    destination = Path(path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {destination}")
    metadata = {} if metadata is None else metadata
    _validate_metadata(metadata)
    tensors = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    _validate_tensors(model, tensors)
    payload = {
        **architecture_metadata(),
        "channels": model.channels,
        "hidden_size": model.hidden_size,
        "discount": discount,
        "state_dict": tensors,
        "metadata": metadata,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".pt", delete=False
        ) as file:
            temporary = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        # A same-directory hard link links only a complete file and fails if destination exists.
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> tuple[AgentPolicyValueCNN, dict]:
    """Load weights only on CPU, reject V1 or mismatched V2 metadata explicitly."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Cannot decode V2 checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict) or any(
        payload.get(key) != value for key, value in architecture_metadata().items()
    ):
        raise ValueError("Checkpoint architecture or encoding is incompatible with V2")
    discount = payload.get("discount")
    if type(discount) not in (int, float) or not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("Checkpoint has an invalid discount")
    channels, hidden_size = payload.get("channels"), payload.get("hidden_size")
    if any(type(size) is not int or size < 1 for size in (channels, hidden_size)):
        raise ValueError("Checkpoint has invalid model dimensions")
    _validate_metadata(payload.get("metadata"))
    # Loading a checkpoint should not perturb a caller's training RNG.
    with torch.random.fork_rng(devices=[]):
        model = AgentPolicyValueCNN(channels=channels, hidden_size=hidden_size)
    tensors = payload.get("state_dict")
    _validate_tensors(model, tensors)
    model.load_state_dict(tensors, strict=True)
    model.eval()
    return model, payload
