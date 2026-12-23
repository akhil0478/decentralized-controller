"""Exact C6 expansion with certified block-identity equivalence classes."""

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


def observation_key(state):
    """Keep all encoder-visible, task-relevant quantities; omit only block identities."""
    return (
        Layout.from_state(state).key,
        tuple(
            (a.agent_id, a.position, a.has_block)
            for a in sorted(state.agents, key=lambda a: a.agent_id)
        ),
        len(state.blocks),
        state.stack_height,
    )


def action_key(actions):
    return tuple((i, a.kind) for i, a in sorted(actions.items()))


def certify_equivalence(graph):
    """Prove same observable successor for every legal joint action in each class.

    This is checked on the entire closed physical graph, not assumed from the CNN encoding.
    """
    keys = {k: observation_key(s) for k, s in graph.states.items()}
    signatures = {}
    representatives = {}
    for k, state in graph.states.items():
        identity = keys[k]
        label = graph.label(k)
        signature = (
            state.goal_reached,
            label.status,
            label.distance,
            tuple(sorted(action_key(a) for a in label.optimal_actions)),
            tuple(sorted((action_key(a), keys[child]) for a, child in graph.edges[k])),
        )
        if identity in signatures and signatures[identity] != signature:
            raise ValueError("Block-identity equivalence fails exact action/transition checks")
        signatures[identity] = signature
        representatives.setdefault(identity, k)
    return representatives, keys


def select_layouts(original_layouts, pools, seed):
    """Retain original orientations and add enough groups to cover each obstacle count."""
    out = {}
    ownership = {}
    for split in SPLITS:
        selected = {layout.key: layout for layout in original_layouts[split]}
        for layout in selected.values():
            if layout.grid_size != 3 or len(layout.obstacles) > 3:
                raise ValueError("Original C6 layout out of scope")
        for count in range(4):
            pool = pools["open" if count == 0 else "obstacles", split]
            by_group = defaultdict(list)
            for layout in pool:
                if len(layout.obstacles) == count:
                    by_group[layout.group_id].append(layout)
            existing = {
                layout.group_id for layout in selected.values() if len(layout.obstacles) == count
            }
            if not existing.issubset(by_group):
                raise ValueError("Original layout group differs from source partition")
            # Bounded distinct group budget, always preserving original layouts.
            minimum = (4 if count == 0 else 2) if split == "train" else 1
            if len(by_group) < minimum:
                raise ValueError("Insufficient C6 layout groups")
            candidates = sorted(
                set(by_group) - existing, key=lambda g: stable_id([seed, "C6-group", g])
            )
            for group in candidates[: max(0, minimum - len(existing))]:
                layout = min(
                    by_group[group], key=lambda layout: stable_id([seed, "C6-layout", layout.key])
                )
                selected[layout.key] = layout
        for layout in selected.values():
            if ownership.setdefault(layout.group_id, split) != split:
                raise ValueError("C6 group leakage")
        out[split] = sorted(selected.values(), key=lambda layout: layout.key)
    return out


def generate(original: Path, source_plan: Path, c5_plan_file: Path, output: Path):
    manifest_path = original / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    prior = json.loads(source_plan.read_text())
    c5_plan = json.loads(c5_plan_file.read_text())
    if (
        manifest["schema_version"] != SCHEMA_VERSION
        or manifest["discount"] != DISCOUNT
        or prior["dataset_manifest_sha256"] != digest(manifest_path)
    ):
        raise ValueError("Original dataset and split mismatch")
    seed = manifest["seed"]
    original_layouts = defaultdict(list)
    original_rows = defaultdict(list)
    for split in SPLITS:
        relative = f"C6/{split}.jsonl.gz"
        path = original / relative
        if digest(path) != manifest["files"][relative]["sha256"]:
            raise ValueError("Original C6 checksum mismatch")
        for row in iter_rows(path):
            state = decode_state(row)
            layout = Layout.from_state(state)
            if row["layout_id"] != layout.layout_id or prior["groups"][layout.group_id] != split:
                raise ValueError("Original C6 layout metadata mismatch")
            original_layouts[split].append(layout)
            original_rows[layout.key, len(state.blocks)].append(row)
    selected = select_layouts(original_layouts, sample_layout_pools(3, seed), seed)
    for split, layouts in selected.items():
        for layout in layouts:
            if any(p["groups"].get(layout.group_id, split) != split for p in (prior, c5_plan)):
                raise ValueError("C6 expansion changes a previous partition")
    output.mkdir(parents=True, exist_ok=False)
    (output / "C6").mkdir()
    cover = {s: Coverage() for s in SPLITS}
    classes = {s: 0 for s in SPLITS}
    physical = checked = original_checked = edges = 0
    details = []
    with ExitStack() as stack:
        streams = {
            s: stack.enter_context(jsonl_writer(output / "C6" / f"{s}.jsonl.gz")) for s in SPLITS
        }
        for split, layouts in selected.items():
            for index, layout in enumerate(layouts, 1):
                for count in (1, 2, 3):
                    graph = exact_reverse_graph(enumerate_states(layout, 2, count))
                    representatives, keys = certify_equivalence(graph)
                    classes[split] += len(representatives)
                    edges += sum(len(e) for e in graph.edges.values())
                    for row in original_rows.get((layout.key, count), ()):
                        label = graph.label(configuration_key(decode_state(row)))
                        if row["teacher_status"] != "BUDGET_EXCEEDED" and (
                            row["teacher_status"] != label.status
                            or row["optimal_remaining_steps"] != label.distance
                            or any(
                                decode_action(a) not in label.optimal_actions
                                for a in row["optimal_joint_actions"]
                            )
                        ):
                            raise ValueError("C6 exact label contradicts original teacher")
                        original_checked += 1
                    for key, state in graph.states.items():
                        label = graph.label(key)
                        physical += 1
                        if label.distance is not None and label.distance > HORIZON:
                            raise ValueError("C6 rollout horizon too short")
                        representative = representatives[keys[key]] == key
                        if representative:
                            plan = astar_plan(state, max_states=len(graph.states))
                            if (None if plan is None else len(plan)) != label.distance:
                                raise AssertionError("C6 A* and reverse graph disagree")
                            if plan is not None:
                                if plan and plan[0] not in label.optimal_actions:
                                    raise AssertionError("C6 nonoptimal A* first action")
                                replay_expert(state, plan)
                            checked += 1
                        # H48 for every physical state; additional time labels once per class.
                        for row in make_records(
                            state,
                            label,
                            HORIZONS if representative else (HORIZON,),
                            layout=layout,
                            level="C6",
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
                    f"C6 {split} layout {index}/{len(layouts)}: {physical} physical, {checked} A* checks cumulative",
                    flush=True,
                )
    if original_checked != sum(map(len, original_rows.values())):
        raise AssertionError("Original C6 records not all checked")
    files = {}
    for split in SPLITS:
        name = f"C6/{split}.jsonl.gz"
        path = output / name
        files[name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    result = {
        "schema_version": SCHEMA_VERSION,
        "discount": DISCOUNT,
        "seed": seed,
        "levels": {"C6": {"partitions": {s: cover[s].summary() for s in SPLITS}}},
        "files": files,
        "source_manifest_sha256": digest(manifest_path),
        "source_split_file_sha256": digest(source_plan),
        "c5_split_file_sha256": digest(c5_plan_file),
        "horizons": HORIZONS,
        "rollout_horizon": HORIZON,
        "layouts": details,
        "physical_states_certified": physical,
        "equivalence_classes_by_split": classes,
        "astar_crosschecked_representatives": checked,
        "original_records_crosschecked": original_checked,
        "forward_edges": edges,
        "coverage": "Exact physical graphs within selected orientations only.",
        "training_advancement_authorized": False,
    }
    with (output / "manifest.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--source-plan", type=Path, required=True)
    p.add_argument("--c5-plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = generate(a.source, a.source_plan, a.c5_plan, a.output)
    print(
        f"C6 expansion complete: {result['physical_states_certified']} physical states, {result['astar_crosschecked_representatives']} classes",
        flush=True,
    )


if __name__ == "__main__":
    main()
