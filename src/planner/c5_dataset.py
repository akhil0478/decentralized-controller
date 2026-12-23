"""Reproducible exact supervision on a bounded, layout-disjoint C5 expansion."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from .baselines import astar_plan, configuration_key
from .curriculum import (
    SPLITS,
    Layout,
    enumerate_states,
    exact_reverse_graph,
    replay_expert,
    stable_id,
)
from .expert_dataset import (
    DISCOUNT,
    SCHEMA_VERSION,
    Coverage,
    decode_action,
    decode_state,
    digest,
    iter_rows,
    jsonl_writer,
    make_records,
    sample_layout_pools,
    write_row,
)

HORIZON = 48
HORIZONS = (0, 4, 8, 16, 32, HORIZON)
OBSTACLE_GROUP_COUNTS = {"train": 6, "validation": 3, "test": 3}
ORIENTATIONS_PER_GROUP = 2


def select_layouts(original_layouts, pools, seed):
    """Retain original oriented layouts, then sample by whole canonical group."""
    selected = {split: {} for split in SPLITS}
    original_groups = {}
    for split, layouts in original_layouts.items():
        for layout in layouts:
            if len(layout.obstacles) > 2 or layout.grid_size != 3:
                raise ValueError("Original C5 layout is out of scope")
            if original_groups.setdefault(layout.group_id, split) != split:
                raise ValueError("Original C5 group leakage")
            selected[split][layout.key] = layout
    for split in SPLITS:
        for count in range(3):
            pool = pools[("open" if count == 0 else "obstacles"), split]
            by_group = defaultdict(list)
            for layout in pool:
                if len(layout.obstacles) == count:
                    by_group[layout.group_id].append(layout)
            must_keep = {x.group_id for x in selected[split].values() if len(x.obstacles) == count}
            if not must_keep.issubset(by_group):
                raise ValueError("Original C5 layout partition differs from source pool")
            # All open symmetry groups are included, but not necessarily all orientations.
            target = len(by_group) if count == 0 else OBSTACLE_GROUP_COUNTS[split]
            if len(by_group) < target or len(must_keep) > target:
                raise ValueError("Insufficient group quota for the original C5 layouts")
            ranked = sorted(by_group, key=lambda g: stable_id([seed, "C5-group", g]))
            chosen = must_keep | set(
                [g for g in ranked if g not in must_keep][: target - len(must_keep)]
            )
            for group in sorted(chosen):
                orientations = sorted(
                    by_group[group], key=lambda x: stable_id([seed, "C5-layout", x.key])
                )
                existing = [x for x in selected[split].values() if x.group_id == group]
                if any(x.key not in {y.key for y in orientations} for x in existing):
                    raise ValueError("Original orientation absent from source pool")
                n = max(0, min(ORIENTATIONS_PER_GROUP, len(orientations)) - len(existing))
                added = [x for x in orientations if x.key not in selected[split]][:n]
                selected[split].update({x.key: x for x in added})
    actual = {}
    for split, layouts in selected.items():
        for layout in layouts.values():
            if actual.setdefault(layout.group_id, split) != split:
                raise ValueError("C5 expanded layout group leakage")
    return {
        split: sorted(layouts.values(), key=lambda x: x.key) for split, layouts in selected.items()
    }


def generate(original: Path, source_plan: Path, output: Path):
    """Write an independent dataset; the source dataset is never modified."""
    manifest_path = original / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    previous = json.loads(source_plan.read_text())
    if (
        manifest["schema_version"] != SCHEMA_VERSION
        or manifest["discount"] != DISCOUNT
        or previous["dataset_manifest_sha256"] != digest(manifest_path)
    ):
        raise ValueError("Source dataset and recorded split do not agree")
    seed = manifest["seed"]
    original_layouts = defaultdict(list)
    original_rows = defaultdict(list)
    for split in SPLITS:
        relative = f"C5/{split}.jsonl.gz"
        path = original / relative
        if digest(path) != manifest["files"][relative]["sha256"]:
            raise ValueError(f"Source C5 checksum mismatch: {relative}")
        for row in iter_rows(path):
            state = decode_state(row)
            layout = Layout.from_state(state)
            if row["layout_id"] != layout.layout_id or previous["groups"][layout.group_id] != split:
                raise ValueError("Original C5 layout group metadata mismatch")
            original_layouts[split].append(layout)
            original_rows[layout.key, len(state.blocks)].append(row)
    selected = select_layouts(original_layouts, sample_layout_pools(3, seed), seed)
    for split, layouts in selected.items():
        for layout in layouts:
            if previous["groups"].get(layout.group_id, split) != split:
                raise ValueError("C5 expansion would change an existing group assignment")
    output.mkdir(parents=True, exist_ok=False)
    (output / "C5").mkdir()
    cover = {split: Coverage() for split in SPLITS}
    checked = checked_original = edges = 0
    details = []
    with ExitStack() as stack:
        streams = {
            s: stack.enter_context(jsonl_writer(output / "C5" / f"{s}.jsonl.gz")) for s in SPLITS
        }
        for split in SPLITS:
            for layout in selected[split]:
                for blocks in (1, 2, 3):
                    graph = exact_reverse_graph(enumerate_states(layout, 1, blocks))
                    edges += sum(len(e) for e in graph.edges.values())
                    for row in original_rows.get((layout.key, blocks), ()):
                        label = graph.label(configuration_key(decode_state(row)))
                        if row["teacher_status"] != "BUDGET_EXCEEDED" and (
                            row["teacher_status"] != label.status
                            or row["optimal_remaining_steps"] != label.distance
                            or any(
                                decode_action(a) not in label.optimal_actions
                                for a in row["optimal_joint_actions"]
                            )
                        ):
                            raise ValueError("Expanded exact graph contradicts original expert")
                        checked_original += 1
                    for key, state in graph.states.items():
                        label = graph.label(key)
                        if label.distance is not None and label.distance > HORIZON:
                            raise ValueError("C5 horizon does not cover all solvable states")
                        plan = astar_plan(state, max_states=len(graph.states))
                        if (None if plan is None else len(plan)) != label.distance:
                            raise AssertionError("A* and reverse graph disagree")
                        if plan is not None:
                            if plan and plan[0] not in label.optimal_actions:
                                raise AssertionError("A* first action is not optimal")
                            replay_expert(state, plan)
                        checked += 1
                        for row in make_records(
                            state,
                            label,
                            HORIZONS,
                            layout=layout,
                            level="C5",
                            split=split,
                            seed=seed,
                            episode_id=None,
                            origin="exhaustive",
                        ):
                            write_row(streams[split], row)
                            cover[split].add(row)
                details.append(
                    {
                        "split": split,
                        "layout_id": layout.layout_id,
                        "group_id": layout.group_id,
                        "source": layout.source,
                        "destination": layout.destination,
                        "obstacles": sorted(layout.obstacles),
                    }
                )
            print(
                f"C5 dataset {split}: {len(selected[split])} layouts; {cover[split].summary()['unique_states']} states",
                flush=True,
            )
    if checked_original != sum(len(rows) for rows in original_rows.values()):
        raise AssertionError("Some source C5 records were not cross-checked")
    files = {}
    for split in SPLITS:
        name = f"C5/{split}.jsonl.gz"
        path = output / name
        files[name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    result = {
        "schema_version": SCHEMA_VERSION,
        "discount": DISCOUNT,
        "seed": seed,
        "levels": {"C5": {"partitions": {s: cover[s].summary() for s in SPLITS}}},
        "files": files,
        "source_manifest_sha256": digest(manifest_path),
        "source_split_file_sha256": digest(source_plan),
        "horizons": HORIZONS,
        "rollout_horizon": HORIZON,
        "obstacle_groups_per_split_per_count": OBSTACLE_GROUP_COUNTS,
        "orientations_per_group_minimum": ORIENTATIONS_PER_GROUP,
        "layouts": details,
        "astar_crosschecked_states": checked,
        "original_records_crosschecked": checked_original,
        "forward_edges": edges,
        "coverage": "Exhaustive within selected oriented layouts only; not the full 3x3 universe.",
        "training_advancement_authorized": False,
    }
    with (output / "manifest.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.source, args.source_plan, args.output)
    print(f"C5 exact expansion: {result['astar_crosschecked_states']} states verified.", flush=True)


if __name__ == "__main__":
    main()
