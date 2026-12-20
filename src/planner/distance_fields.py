"""Static, obstacle-aware distances for service actions (occupancy is ignored)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from functools import lru_cache
from math import inf
from types import MappingProxyType

from .state import Position, WorldState

_DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0))


@lru_cache(maxsize=128)
def service_distances(
    grid_size: int, obstacles: frozenset[Position], target: Position
) -> Mapping[Position, int]:
    """Minimum moves to a traversable cell adjacent to target.

    Missing entries mean unreachable. The service cell itself is traversable,
    just as it is in the authoritative simulator. Cached results are immutable.
    """
    distances = {}
    queue = deque()

    def neighbors(position: Position):
        x, y = position
        for dx, dy in _DELTAS:
            cell = (x + dx, y + dy)
            if all(1 <= coordinate <= grid_size for coordinate in cell) and cell not in obstacles:
                yield cell

    for cell in neighbors(target):
        distances[cell] = 0
        queue.append(cell)

    while queue:
        current = queue.popleft()
        for cell in neighbors(current):
            if cell not in distances:
                distances[cell] = distances[current] + 1
                queue.append(cell)

    return MappingProxyType(distances)


@lru_cache(maxsize=128)
def _layout_fields(
    grid_size: int, obstacles: frozenset[Position], source: Position, destination: Position
) -> tuple[Mapping[Position, int], Mapping[Position, int], int | float]:
    source_field = service_distances(grid_size, obstacles, source)
    destination_field = service_distances(grid_size, obstacles, destination)
    transfer = min(
        (
            destination_field.get(cell, inf)
            for cell, distance in source_field.items()
            if distance == 0
        ),
        default=inf,
    )
    return source_field, destination_field, transfer


def distance_fields(
    state: WorldState,
) -> tuple[Mapping[Position, int], Mapping[Position, int], int | float]:
    """Return source distances, destination distances, and minimum loaded travel."""
    return _layout_fields(state.grid_size, state.obstacles, state.source, state.destination)
