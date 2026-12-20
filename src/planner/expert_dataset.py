"""Milestone 3: deterministic expert records and coverage reports (standard library only)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .actions import Action
from .baselines import astar_plan
from .curriculum import (
    LEVELS,
    SPLITS,
    ExpertEpisode,
    Label,
    Layout,
    RecoveryProbe,
    enumerate_layouts,
    enumerate_states,
    exact_reverse_graph,
    layout_partitions,
    random_state,
    recovery_states,
    replay_expert,
    solve_episode,
    stable_id,
)
from .state import AgentState, BlockState, BlockStatus, WorldState

SCHEMA_VERSION = 1
DISCOUNT = 0.99
SMALL_HORIZONS = (0, 2, 4, 8, 16)
LARGE_HORIZONS = (4, 32)
DEFAULT_LEVELS = ("C1", "C2", "C3", "C4")
EXPECTED_SMALL_COUNTS = {"C1": 576, "C2": 5760, "C3": 1560, "C4": 22776}


def state_payload(state: WorldState) -> dict:
    """Exact task snapshot; omit prior velocity and absolute time by design."""
    agents = sorted(state.agents, key=lambda a: a.agent_id)
    blocks = sorted(state.blocks, key=lambda b: b.block_id)
    return {
        "grid_size": state.grid_size,
        "source": state.source,
        "destination": state.destination,
        "obstacles": sorted(state.obstacles),
        "agent_ids": [a.agent_id for a in agents],
        "agent_positions": [a.position for a in agents],
        "agent_carrying_statuses": [a.has_block for a in agents],
        "agent_carried_block_ids": [a.carrying for a in agents],
        "blocks": [
            {
                "block_id": b.block_id,
                "status": b.status.value,
                "carrier": b.carrier,
                "stack_level": b.stack_level,
            }
            for b in blocks
        ],
        "source_block_count": sum(b.status == BlockStatus.SOURCE for b in blocks),
        "carried_block_count": sum(b.status == BlockStatus.CARRIED for b in blocks),
        "delivered_block_count": state.stack_height,
        "total_block_count": len(blocks),
    }


def decode_state(record: dict) -> WorldState:
    """Reconstruct the exact state from a JSONL record for training or replay."""
    return WorldState(
        agents=tuple(
            AgentState(i, tuple(p), carrying=c)
            for i, p, c in zip(
                record["agent_ids"],
                record["agent_positions"],
                record["agent_carried_block_ids"],
                strict=True,
            )
        ),
        blocks=tuple(
            BlockState(b["block_id"], BlockStatus(b["status"]), b["carrier"], b["stack_level"])
            for b in record["blocks"]
        ),
        grid_size=record["grid_size"],
        source=tuple(record["source"]),
        destination=tuple(record["destination"]),
        obstacles=frozenset(tuple(p) for p in record["obstacles"]),
        stack_height=record["delivered_block_count"],
    )


def encode_action(actions):
    return {str(i): a.kind for i, a in sorted(actions.items())}


def decode_action(actions):
    return {int(i): Action(kind) for i, kind in actions.items()}


def targets(
    label: Label, remaining_time: int, discount: float = DISCOUNT
) -> tuple[float | None, bool]:
    """Return (value, policy-enabled). Null is unknown, never a negative example."""
    if type(remaining_time) is not int or remaining_time < 0:
        raise ValueError("remaining_time must be a nonnegative integer")
    if label.status == "BUDGET_EXCEEDED":
        return None, False
    if label.status == "PROVEN_UNSOLVABLE":
        return 0.0, False
    if label.distance is None or label.distance < 0:
        raise ValueError("A solved label must have an exact nonnegative distance")
    if label.distance > remaining_time:
        return 0.0, False
    return discount**label.distance, label.distance > 0


def make_records(
    state: WorldState,
    label: Label,
    horizons: Sequence[int],
    *,
    layout: Layout,
    level: str,
    split: str,
    seed: int,
    episode_id: str | None,
    origin: str,
) -> Iterator[dict]:
    payload = state_payload(state)
    state_id = stable_id(payload)
    optimal = [encode_action(a) for a in label.optimal_actions]
    episode_id = episode_id or stable_id(["exhaustive", state_id])
    if label.distance is not None and label.distance > 0 and not optimal:
        raise AssertionError("An unfinished solved state needs an optimal action")
    for horizon in sorted(set(horizons)):
        value, policy = targets(label, horizon)
        yield {
            **payload,
            "schema_version": SCHEMA_VERSION,
            "state_id": state_id,
            "record_id": stable_id([state_id, horizon]),
            "layout_id": layout.layout_id,
            "layout_group_id": layout.group_id,
            "episode_id": episode_id,
            "label_episode_id": episode_id,
            "curriculum_level": level,
            "split": split,
            "random_seed": seed,
            "origin": origin,
            "teacher": "reverse_bfs" if origin == "exhaustive" else "astar",
            "remaining_time": horizon,
            "optimal_remaining_steps": label.distance,
            "teacher_status": label.status,
            "complete_optimal_action_set": label.complete_action_set,
            # These are unconstrained optimal actions for audit, not automatically policy labels.
            "optimal_joint_actions": optimal,
            "selected_expert_joint_action": optimal[0] if policy else None,
            "policy_target_enabled": policy,
            "value_target_enabled": value is not None,
            "value_target": value,
        }


@contextmanager
def jsonl_writer(path: Path):
    # No filename or wall-clock timestamp in gzip headers: reproducible bytes.
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", compresslevel=4, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="\n") as stream:
                yield stream


def write_row(stream, row):
    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def iter_rows(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


class Coverage:
    def __init__(self):
        self.states = set()
        self.groups = set()
        self.layouts = set()
        self.counts = Counter()
        self.statuses = Counter()
        self.state_statuses = Counter()
        self.max_distance = 0

    def add(self, row):
        self.groups.add(row["layout_group_id"])
        self.layouts.add(row["layout_id"])
        self.counts["records"] += 1
        self.statuses[row["teacher_status"]] += 1
        self.counts["policy_records"] += int(row["policy_target_enabled"])
        self.counts["value_records"] += int(row["value_target_enabled"])
        self.counts["unknown_records"] += int(not row["value_target_enabled"])
        self.counts["value_only_records"] += int(
            row["value_target_enabled"] and not row["policy_target_enabled"]
        )
        self.counts["deadline_infeasible_records"] += int(
            row["teacher_status"] == "SOLVED_OPTIMAL"
            and row["optimal_remaining_steps"] > row["remaining_time"]
        )
        if row["state_id"] not in self.states:
            self.states.add(row["state_id"])
            self.state_statuses[row["teacher_status"]] += 1
            self.counts["terminals"] += int(row["optimal_remaining_steps"] == 0)
            self.counts["zero_block_states"] += int(row["total_block_count"] == 0)
            self.counts["multiple_optimal_action_states"] += int(
                len(row["optimal_joint_actions"]) > 1
            )
            self.counts["carrying_states"] += int(row["carried_block_count"] > 0)
            self.counts["partial_delivery_states"] += int(
                0 < row["delivered_block_count"] < row["total_block_count"]
            )
        if row["optimal_remaining_steps"] is not None:
            self.max_distance = max(self.max_distance, row["optimal_remaining_steps"])

    def summary(self):
        return {
            **dict(self.counts),
            "unique_states": len(self.states),
            "layouts": len(self.layouts),
            "layout_groups": len(self.groups),
            "record_statuses": dict(self.statuses),
            "state_statuses": dict(self.state_statuses),
            "max_optimal_distance": self.max_distance,
        }


def generate_exhaustive(level, layouts, partitions, seed, streams, coverage):
    _, (agent_count,), block_counts = LEVELS[level]
    verified = edges = 0
    for layout in layouts:
        split = partitions[layout.group_id]
        for block_count in block_counts:
            graph = exact_reverse_graph(enumerate_states(layout, agent_count, block_count))
            edges += sum(len(neighbors) for neighbors in graph.edges.values())
            for key, state in graph.states.items():
                label = graph.label(key)
                # Independent search from every state. Budget large enough for entire graph.
                plan = astar_plan(state, max_states=max(1, len(graph.states)))
                if (None if plan is None else len(plan)) != label.distance:
                    raise AssertionError("A* and reverse BFS disagree")
                if plan is not None:
                    if plan and plan[0] not in label.optimal_actions:
                        raise AssertionError("A* chose a nonoptimal first action")
                    replay_expert(state, plan)
                verified += 1
                for row in make_records(
                    state,
                    label,
                    SMALL_HORIZONS,
                    layout=layout,
                    level=level,
                    split=split,
                    seed=seed,
                    episode_id=None,
                    origin="exhaustive",
                ):
                    write_row(streams[split], row)
                    coverage[split].add(row)
    if verified != EXPECTED_SMALL_COUNTS[level]:
        raise AssertionError("Exhaustive curriculum coverage differs from the bounded universe")
    return {"astar_crosschecked_states": verified, "forward_edges": edges}


def sample_layout_pools(grid: int, seed: int):
    """Stable layout pools shared by all levels of the same grid size."""
    empty = list(enumerate_layouts(grid, (0,)))
    if grid == 3:
        obstacle = list(enumerate_layouts(grid, (1, 2, 3)))
    else:
        # C8/C9 are optional pilots, not automatic curriculum advancement.
        rng = random.Random(stable_id([seed, "layout_pool", grid]))
        cells = [(x, y) for x in range(1, grid + 1) for y in range(1, grid + 1)]
        layouts = {}
        while len(layouts) < 512:
            source, destination = rng.sample(cells, 2)
            candidates = [p for p in cells if p not in (source, destination)]
            obstacles = frozenset(rng.sample(candidates, rng.randint(1, min(4, len(candidates)))))
            layout = Layout(grid, source, destination, obstacles)
            layouts[layout.key] = layout
        obstacle = list(layouts.values())
    partitions = {
        **layout_partitions(empty, seed),
        **layout_partitions(obstacle, seed),
    }
    pools = defaultdict(list)
    for phase, layouts in (("open", empty), ("obstacles", obstacle)):
        for layout in layouts:
            pools[phase, partitions[layout.group_id]].append(layout)
    return pools


def merge_record(records: dict, row: dict):
    """Deduplicate state/time samples; an exact label supersedes an unknown label."""
    key = row["record_id"]
    prior = records.get(key)
    if prior is not None and prior["split"] != row["split"]:
        raise AssertionError("Duplicate state appears in different partitions")
    if prior is None or (
        prior["teacher_status"] == "BUDGET_EXCEEDED" and row["teacher_status"] != "BUDGET_EXCEEDED"
    ):
        records[key] = row
    elif row["teacher_status"] != "BUDGET_EXCEEDED" and (
        prior["teacher_status"],
        prior["optimal_remaining_steps"],
        prior["split"],
    ) != (row["teacher_status"], row["optimal_remaining_steps"], row["split"]):
        raise AssertionError("Conflicting exact labels or partitions for duplicate state/time")
    # Retain the first exact selected action. We do not claim a complete optimal set.


def resolve_known_labels(records: dict):
    """A proven unconstrained label applies at every observed horizon of that state.

    An exhausted attempt remains in its episode log; only a separate exact proof
    can promote its otherwise unknown record. Preserve that proof's episode ID.
    """
    known = {}
    for row in records.values():
        if row["teacher_status"] == "BUDGET_EXCEEDED":
            continue
        existing = known.setdefault(row["state_id"], row)
        if (existing["teacher_status"], existing["optimal_remaining_steps"]) != (
            row["teacher_status"],
            row["optimal_remaining_steps"],
        ):
            raise AssertionError("Different horizons have conflicting unconstrained labels")
    for row in records.values():
        proof = known.get(row["state_id"])
        if proof is None or row["teacher_status"] != "BUDGET_EXCEEDED":
            continue
        for key in (
            "teacher_status",
            "optimal_remaining_steps",
            "complete_optimal_action_set",
            "optimal_joint_actions",
            "label_episode_id",
        ):
            row[key] = proof[key]
        label = Label(
            row["teacher_status"],
            row["optimal_remaining_steps"],
            (),
            row["complete_optimal_action_set"],
        )
        value, policy = targets(label, row["remaining_time"])
        row["value_target"] = value
        row["value_target_enabled"] = True
        row["policy_target_enabled"] = policy
        row["selected_expert_joint_action"] = row["optimal_joint_actions"][0] if policy else None


def record_episode(
    episode: ExpertEpisode,
    *,
    level,
    split,
    layout,
    seed,
    episode_id,
    origin,
    parent_id,
    probe: RecoveryProbe | None,
    records,
    stream,
    horizons,
):
    row_ids = []
    for i, (state, label) in enumerate(episode.labels()):
        # Each actual episode budget starts at a fixed H, then decreases by t.
        # Zero-time snapshot coverage also retains terminals beyond all horizons.
        remaining = {0, *(h - i for h in horizons if h >= i)}
        for row in make_records(
            state,
            label,
            sorted(remaining),
            layout=layout,
            level=level,
            split=split,
            seed=seed,
            episode_id=episode_id,
            origin=origin,
        ):
            merge_record(records, row)
            row_ids.append(row["record_id"])
    regret = None
    if probe is not None and probe.optimal_next_distance is not None and episode.plan is not None:
        regret = len(episode.plan) - probe.optimal_next_distance
        if regret < 0:
            raise AssertionError("An alternative beat a certified optimal trajectory")
    report = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": episode_id,
        "parent_episode_id": parent_id,
        "curriculum_level": level,
        "split": split,
        "layout_id": layout.layout_id,
        "layout_group_id": layout.group_id,
        "random_seed": seed,
        "origin": origin,
        "teacher_status": episode.status,
        "initial_state": state_payload(episode.initial),
        "optimal_steps": None if episode.plan is None else len(episode.plan),
        "joint_actions": None if episode.plan is None else [encode_action(a) for a in episode.plan],
        "record_ids": row_ids,
        "expanded": episode.expanded,
        "discovered": episode.discovered,
        "generated": episode.generated,
        "parent_step": None if probe is None else probe.parent_step,
        "alternative_action": (
            None
            if probe is None or probe.alternative_action is None
            else encode_action(probe.alternative_action)
        ),
        "recovery_extra_steps": regret,
    }
    write_row(stream, report)
    return report


def generate_sampled(
    level, pools, seed, max_states, samples_per_stratum, streams, episodes, coverage
):
    grid, agent_counts, block_counts = LEVELS[level]
    records = {}
    stats = Counter()
    outcomes = Counter()
    origins = Counter()
    origin_outcomes = defaultdict(Counter)
    horizons = LARGE_HORIZONS if grid == 3 else (8, 64)
    strata = 0
    for phase in ("open", "obstacles"):
        for agents in agent_counts:
            for blocks in block_counts:
                for split in SPLITS:
                    for replicate in range(samples_per_stratum):
                        strata += 1
                        episode_seed = int(
                            stable_id([seed, level, phase, agents, blocks, split, replicate])[:16],
                            16,
                        )
                        rng = random.Random(episode_seed)
                        pool = [
                            layout
                            for layout in pools[phase, split]
                            if len(layout.cells) >= agents
                            and (level != "C5" or len(layout.obstacles) <= 2)
                        ]
                        layout = rng.choice(pool)
                        initial = random_state(layout, agents, blocks, rng)
                        base_id = stable_id([level, episode_seed, "initial"])
                        base = solve_episode(initial, max_states)
                        work = [(base_id, None, "initial", base, None, episode_seed)]
                        for j, probe in enumerate(recovery_states(base, rng)):
                            episode = solve_episode(probe.state, max_states)
                            work.append(
                                (
                                    stable_id([base_id, j, probe.origin]),
                                    base_id,
                                    probe.origin,
                                    episode,
                                    probe,
                                    episode_seed,
                                )
                            )
                        for eid, parent, origin, expert, probe, local_seed in work:
                            row = record_episode(
                                expert,
                                level=level,
                                split=split,
                                layout=layout,
                                seed=local_seed,
                                episode_id=eid,
                                origin=origin,
                                parent_id=parent,
                                probe=probe,
                                records=records,
                                stream=episodes[split],
                                horizons=horizons,
                            )
                            stats["attempts"] += 1
                            outcomes[expert.status] += 1
                            origins[origin] += 1
                            origin_outcomes[origin][expert.status] += 1
                            stats["expanded"] += expert.expanded
                            stats["generated"] += expert.generated
                            if expert.plan is not None:
                                stats["replayed_episodes"] += 1
                            if origin == "alternative_pickup":
                                if (
                                    row["recovery_extra_steps"] or 0
                                ) > 0 or expert.status == "PROVEN_UNSOLVABLE":
                                    stats["certified_bad_pickups"] += 1
    resolve_known_labels(records)
    for row in records.values():
        split = row["split"]
        write_row(streams[split], row)
        coverage[split].add(row)
    return {
        **dict(stats),
        "base_strata": strata,
        "attempt_statuses": dict(outcomes),
        "origins": dict(origins),
        "origin_statuses": {name: dict(values) for name, values in origin_outcomes.items()},
        "start_horizons": list(horizons),
    }


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate_dataset(
    output: Path,
    *,
    levels=DEFAULT_LEVELS,
    seed=19,
    max_states=30_000,
    samples_per_stratum=1,
) -> dict:
    if (
        not levels
        or len(set(levels)) != len(levels)
        or any(level not in LEVELS for level in levels)
    ):
        raise ValueError("Choose unique curriculum levels C1 through C9")
    if (
        type(max_states) is not int
        or max_states < 1
        or type(samples_per_stratum) is not int
        or samples_per_stratum < 1
    ):
        raise ValueError("Search and sampling budgets must be positive integers")
    output.mkdir(parents=True, exist_ok=False)
    layouts = list(enumerate_layouts(2, (0, 1, 2)))
    partitions = layout_partitions(layouts, seed)
    pools = {}
    report = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "discount": DISCOUNT,
        "max_states_sampled": max_states,
        "samples_per_stratum": samples_per_stratum,
        "exhaustive_horizons": list(SMALL_HORIZONS),
        "split_rule": "seeded whole dihedral-layout groups; open and obstacle pools separate for sampled grids",
        "training_advancement_authorized": False,
        "levels": {},
        "files": {},
    }
    for level in sorted(levels, key=lambda x: int(x[1:])):
        print(f"Generating {level}", file=sys.stderr, flush=True)
        coverage = {split: Coverage() for split in SPLITS}
        folder = output / level
        folder.mkdir()
        grid = LEVELS[level][0]
        with ExitStack() as stack:
            streams = {
                split: stack.enter_context(jsonl_writer(folder / f"{split}.jsonl.gz"))
                for split in SPLITS
            }
            if grid == 2:
                stats = generate_exhaustive(level, layouts, partitions, seed, streams, coverage)
            else:
                if grid not in pools:
                    pools[grid] = sample_layout_pools(grid, seed)
                episodes = {
                    split: stack.enter_context(jsonl_writer(folder / f"{split}.episodes.jsonl.gz"))
                    for split in SPLITS
                }
                stats = generate_sampled(
                    level,
                    pools[grid],
                    seed,
                    max_states,
                    samples_per_stratum,
                    streams,
                    episodes,
                    coverage,
                )
        report["levels"][level] = {
            "kind": "exhaustive" if grid == 2 else "sampled_pilot",
            **stats,
            "splits": {split: coverage[split].summary() for split in SPLITS},
        }
        print(
            f"Completed {level}: {sum(len(c.states) for c in coverage.values())} states",
            file=sys.stderr,
            flush=True,
        )
        for path in sorted(folder.glob("*.jsonl.gz")):
            report["files"][str(path.relative_to(output))] = {
                "sha256": digest(path),
                "bytes": path.stat().st_size,
            }
    manifest = output / "manifest.json"
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return report


def verify_dataset(output: Path) -> dict:
    """Read saved bytes back, validate hashes, labels, split boundaries and episodes."""
    from .constraints import joint_action_legal

    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported dataset schema")
    for name, expected in manifest["files"].items():
        path = output / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    record_ids = set()
    split_by_group = {}
    state_checks = set()
    all_counts = {}
    for level, summary in manifest["levels"].items():
        folder = output / level
        exhaustive = summary["kind"] == "exhaustive"
        level_states = 0
        for split in SPLITS:
            coverage = Coverage()
            records = {}
            labels_by_state = {}
            horizons_by_state = defaultdict(set)
            for row in iter_rows(folder / f"{split}.jsonl.gz"):
                if (
                    row["schema_version"] != SCHEMA_VERSION
                    or row["split"] != split
                    or row["curriculum_level"] != level
                ):
                    raise ValueError("Incorrect record metadata")
                if row["record_id"] in record_ids:
                    raise ValueError("Duplicate state/time record")
                record_ids.add(row["record_id"])
                state = decode_state(row)
                layout = Layout.from_state(state)
                payload = state_payload(state)
                state_id = stable_id(payload)
                if row["state_id"] != state_id or row["record_id"] != stable_id(
                    [state_id, row["remaining_time"]]
                ):
                    raise ValueError("State or record ID mismatch")
                if any(
                    json.dumps(row[key], sort_keys=True) != json.dumps(value, sort_keys=True)
                    for key, value in payload.items()
                ):
                    raise ValueError("Incorrect serialized state/inventory")
                if (
                    row["layout_id"] != layout.layout_id
                    or row["layout_group_id"] != layout.group_id
                ):
                    raise ValueError("Layout identity mismatch")
                if split_by_group.setdefault(layout.group_id, split) != split:
                    raise ValueError("Layout symmetry group leaks between splits")
                status = row["teacher_status"]
                if status not in ("SOLVED_OPTIMAL", "PROVEN_UNSOLVABLE", "BUDGET_EXCEEDED"):
                    raise ValueError("Unknown teacher status")
                label = Label(
                    status, row["optimal_remaining_steps"], (), row["complete_optimal_action_set"]
                )
                if state.goal_reached != (status == "SOLVED_OPTIMAL" and label.distance == 0):
                    raise ValueError("Terminal status mismatch")
                if status == "SOLVED_OPTIMAL" and (
                    type(label.distance) is not int or label.distance < 0
                ):
                    raise ValueError("Incorrect exact distance")
                if status != "SOLVED_OPTIMAL" and (
                    label.distance is not None or row["optimal_joint_actions"]
                ):
                    raise ValueError("Non-solved label includes expert guidance")
                value, policy = targets(label, row["remaining_time"], manifest["discount"])
                optimal = row["optimal_joint_actions"]
                complete = exhaustive or status == "PROVEN_UNSOLVABLE" or state.goal_reached
                if label.complete_action_set != complete or (state.goal_reached and optimal):
                    raise ValueError("Incorrect action-set completeness flag")
                if status == "SOLVED_OPTIMAL" and not state.goal_reached and not optimal:
                    raise ValueError("Missing exact action for unfinished solved state")
                pair = (status, label.distance)
                if labels_by_state.setdefault(state_id, pair) != pair:
                    raise ValueError("Unconstrained status or distance varies with the deadline")
                horizons_by_state[state_id].add(row["remaining_time"])
                if (
                    row["value_target"] != value
                    or row["value_target_enabled"] != (value is not None)
                    or row["policy_target_enabled"] != policy
                    or row["selected_expert_joint_action"]
                    != (optimal[0] if policy and optimal else None)
                    or (policy and not optimal)
                ):
                    raise ValueError("Incorrect value or policy target")
                check = (state_id, stable_id(optimal))
                if check not in state_checks:
                    for action in optimal:
                        if not joint_action_legal(state, decode_action(action))[0]:
                            raise ValueError("Illegal expert action")
                    state_checks.add(check)
                coverage.add(row)
                # Index only the fields needed to verify sampled trajectory references.
                if not exhaustive:
                    records[row["record_id"]] = (
                        state_id,
                        status,
                        label.distance,
                        row["label_episode_id"],
                    )
            if coverage.summary() != summary["splits"][split]:
                raise ValueError(f"Coverage mismatch for {level}/{split}")
            level_states += len(coverage.states)
            if exhaustive:
                if any(horizons != set(SMALL_HORIZONS) for horizons in horizons_by_state.values()):
                    raise ValueError("Incomplete exhaustive horizon coverage")
            else:
                episode_proofs = {}
                for episode in iter_rows(folder / f"{split}.episodes.jsonl.gz"):
                    initial = decode_state(episode["initial_state"])
                    if (
                        episode["split"] != split
                        or episode["curriculum_level"] != level
                        or Layout.from_state(initial).group_id != episode["layout_group_id"]
                    ):
                        raise ValueError("Invalid episode partition")
                    actions = episode["joint_actions"]
                    if actions is not None:
                        if (
                            episode["teacher_status"] != "SOLVED_OPTIMAL"
                            or len(actions) != episode["optimal_steps"]
                        ):
                            raise ValueError("Episode cost mismatch")
                        states = replay_expert(initial, [decode_action(a) for a in actions])
                        expected_costs = {
                            stable_id(state_payload(s)): len(actions) - i
                            for i, s in enumerate(states)
                        }
                    else:
                        expected_costs = {stable_id(state_payload(initial)): None}
                        if episode["teacher_status"] not in (
                            "PROVEN_UNSOLVABLE",
                            "BUDGET_EXCEEDED",
                        ):
                            raise ValueError("Unknown outcome")
                    eid = episode["episode_id"]
                    if eid in episode_proofs:
                        raise ValueError("Duplicate episode identity")
                    episode_proofs[eid] = (episode["teacher_status"], expected_costs)
                    expected_refs = {
                        stable_id([sid, h])
                        for i, sid in enumerate(expected_costs)
                        for h in {
                            0,
                            *(start - i for start in summary["start_horizons"] if start >= i),
                        }
                    }
                    if (
                        len(episode["record_ids"]) != len(expected_refs)
                        or set(episode["record_ids"]) != expected_refs
                    ):
                        raise ValueError("Incomplete episode record references")
                    for rid in episode["record_ids"]:
                        sid, status, distance, _ = records[rid]
                        if sid not in expected_costs:
                            raise ValueError("Episode reference not on its trajectory")
                        if actions is not None and (
                            status != "SOLVED_OPTIMAL" or distance != expected_costs[sid]
                        ):
                            raise ValueError("Episode suffix cost mismatch")
                        if (
                            episode["teacher_status"] == "PROVEN_UNSOLVABLE"
                            and status != "PROVEN_UNSOLVABLE"
                        ):
                            raise ValueError("Proven-unsolvable episode has conflicting record")
                for sid, status, distance, label_id in records.values():
                    if label_id not in episode_proofs:
                        raise ValueError("Record has no teacher episode provenance")
                    proven_status, costs = episode_proofs[label_id]
                    if sid not in costs or (status, distance) != (proven_status, costs[sid]):
                        raise ValueError("Record label does not match its teacher proof")
            all_counts[f"{level}/{split}"] = coverage.summary()
        if exhaustive and level_states != EXPECTED_SMALL_COUNTS[level]:
            raise ValueError("Missing exhaustive configurations")
    return {
        "verified_records": len(record_ids),
        "layout_groups": len(split_by_group),
        "splits": all_counts,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("generate")
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--levels", nargs="+", choices=tuple(LEVELS), default=list(DEFAULT_LEVELS))
    build.add_argument("--seed", type=int, default=19)
    build.add_argument("--max-states", type=int, default=30_000)
    build.add_argument("--samples-per-stratum", type=int, default=1)
    check = commands.add_parser("verify")
    check.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            result = generate_dataset(
                args.output,
                levels=args.levels,
                seed=args.seed,
                max_states=args.max_states,
                samples_per_stratum=args.samples_per_stratum,
            )
        else:
            result = verify_dataset(args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
