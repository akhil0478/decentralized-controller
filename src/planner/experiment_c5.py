"""Exploratory C5: one agent on selected 3x3 layouts, open then mixed obstacles."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import torch

from .c5_dataset import HORIZON as C5_HORIZON
from .curriculum import SPLITS
from .experiment_c3 import probability_metrics
from .experiment_c4 import (
    BATCH_SIZE,
    MODE,
    REPLAY_RATIO,
    VALUE_WEIGHT,
    combine_rollouts,
    evaluate_level,
    mastery_passed,
    write_graphs,
)
from .expert_dataset import DISCOUNT, digest
from .imitation_v2 import load_level, make_split_plan
from .neural_v2 import load_checkpoint, save_checkpoint
from .training_v2 import (
    HORIZON,
    candidate_rank,
    groups,
    mastery_metrics,
    save_json,
    slice_batch,
    train_one_epoch,
)

LEVELS = ("C1", "C2", "C3", "C4", "C5")


def require_progression_permission(report, allow_unmastered):
    if not report["historical_c1_c4_mastery_gate"] and not allow_unmastered:
        raise ValueError("C1–C4 mastery gate failed; exploratory C5 requires --allow-unmastered-c4")


def open_only(prepared):
    """Retain all previous-level replay pools but expose only open current layouts."""
    result = {}
    for key, batch in prepared.items():
        indices = [
            i for i, e in enumerate(batch.examples) if e.level != "C5" or not e.state.obstacles
        ]
        if len(indices) == len(batch.examples):
            result[key] = batch
        elif indices:
            result[key] = slice_batch(batch, indices)
    return result


def evaluate_c5(model, data, validation=None):
    """Evaluate all selected-layout states, disaggregated by obstacle count.

    With one agent, marginal legality and joint legality are identical. An
    independent argmax over the legal mask is the legal-joint argmax (same tie
    order). There is no coordination-specific diagnostic on this level.
    """
    splits = {}
    for split in SPLITS:
        examples = data["C5"][split]
        obstacles = {}
        for count in range(3):
            subset = [e for e in examples if len(e.state.obstacles) == count]
            obstacles[str(count)] = mastery_metrics(
                model, subset, batch_size=BATCH_SIZE, horizon=C5_HORIZON
            )
        splits[split] = {
            "metrics": probability_metrics(
                model,
                validation
                if split == "validation" and validation is not None
                else groups(examples),
            ),
            "independent": combine_rollouts(list(obstacles.values())),
            "by_obstacle_count": obstacles,
        }
    independent = combine_rollouts([s["independent"] for s in splits.values()])
    return {
        "splits": splits,
        "full_independent": independent,
        "selected_layout_gate": mastery_passed(independent),
        "scope": "All solvable nonterminal states of the selected oriented layouts only.",
        "single_agent_joint_equivalent": True,
    }


def run(
    dataset,
    expanded,
    source,
    output,
    *,
    open_epochs=3,
    mixed_epochs=5,
    seed=19,
    learning_rate=0.001,
    allow_unmastered=False,
):
    if (
        open_epochs < 1
        or mixed_epochs < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Positive open and mixed epoch counts and learning rate required")
    report = json.loads((source / "report.json").read_text())
    require_progression_permission(report, allow_unmastered)
    selection = report["selected"]
    checkpoint = Path(selection["checkpoint"])
    if digest(checkpoint) != selection["sha256"]:
        raise ValueError("C4 selected checkpoint hash mismatch")
    previous_plan = make_split_plan(dataset)
    previous_file = source / "split_plan.json"
    if previous_plan != json.loads(previous_file.read_text()):
        raise ValueError("C4 and original dataset split differs")
    previous_hash = hashlib.sha256(json.dumps(previous_plan, sort_keys=True).encode()).hexdigest()
    model, payload = load_checkpoint(checkpoint)
    metadata = payload["metadata"]
    if (
        metadata["dataset_manifest_sha256"] != previous_plan["dataset_manifest_sha256"]
        or metadata["split_plan_sha256"] != previous_hash
        or metadata["objective"] != MODE
        or metadata["epoch"] != selection["epoch"]
        or metadata["level"] != "C4"
        or payload["discount"] != DISCOUNT
    ):
        raise ValueError("C4 warm-start metadata does not match source experiment")
    new_manifest = json.loads((expanded / "manifest.json").read_text())
    if (
        new_manifest["source_manifest_sha256"] != previous_plan["dataset_manifest_sha256"]
        or new_manifest["source_split_file_sha256"] != digest(previous_file)
        or new_manifest["rollout_horizon"] != C5_HORIZON
    ):
        raise ValueError("C5 expansion has a different source or horizon")
    new_plan = make_split_plan(expanded)
    if any(previous_plan["groups"].get(g, s) != s for g, s in new_plan["groups"].items()):
        raise ValueError("C5 group partition differs from an existing curriculum assignment")
    if not all(new_plan["coverage"]["C5"][s]["policy"] for s in SPLITS):
        raise ValueError("C5 requires policy supervision in all partitions")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = {
        "level": "C5",
        "objective": MODE,
        "open_epochs": open_epochs,
        "mixed_epochs": mixed_epochs,
        "seed": seed,
        "learning_rate": learning_rate,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "replay_ratio": REPLAY_RATIO,
        "lambda_value": VALUE_WEIGHT,
        "discount": DISCOUNT,
        "old_rollout_horizon": HORIZON,
        "c5_rollout_horizon": C5_HORIZON,
        "threads": 1,
        "torch_version": str(torch.__version__),
        "dataset_manifest_sha256": previous_plan["dataset_manifest_sha256"],
        "split_plan_sha256": previous_hash,
        "split_version": previous_plan["split_version"],
        "expanded_manifest_sha256": new_plan["dataset_manifest_sha256"],
        "expanded_split_sha256": hashlib.sha256(
            json.dumps(new_plan, sort_keys=True).encode()
        ).hexdigest(),
        "expanded_dataset": str(expanded),
        "source_report_sha256": digest(source / "report.json"),
        "start_checkpoint": str(checkpoint),
        "start_checkpoint_sha256": selection["sha256"],
        "source_c1_c4_mastery_gate": report["historical_c1_c4_mastery_gate"],
        "explicit_exploratory_override": allow_unmastered,
        "selection_criteria": "All C1–C5 development failures, then nonoptimal completions, then C5 validation optimal accuracy and raw value MSE. Epoch 0 eligible.",
        "scope": "Exploratory C5 exact coverage within selected layouts; not global 3x3 mastery.",
    }
    save_json(output / "configuration.json", config)
    save_json(output / "prior_split_plan.json", previous_plan)
    save_json(output / "c5_split_plan.json", new_plan)
    data = {}
    for level in LEVELS[:-1]:
        print(f"Loading retention dataset {level}", flush=True)
        data[level] = load_level(dataset, level, previous_plan)
    print("Loading expanded C5 exact records", flush=True)
    data["C5"] = load_level(expanded, "C5", new_plan)
    for split in SPLITS:
        if any(
            not e.complete or (e.distance is not None and e.distance > C5_HORIZON)
            for e in data["C5"][split]
        ):
            raise ValueError("Expanded C5 labels are not complete or exceed horizon")
    prepared = groups([e for k in LEVELS for e in data[k]["train"]])
    open_prepared = open_only(prepared)
    val = groups(data["C5"]["validation"])
    development = {k: data[k]["train"] + data[k]["validation"] for k in LEVELS}
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    history = []
    best = None
    start = perf_counter()
    total = open_epochs + mixed_epochs
    for epoch in range(total + 1):
        train = None
        stage = "warm_start" if not epoch else "open" if epoch <= open_epochs else "mixed"
        if epoch:
            print(f"C5 epoch {epoch}/{total}: {stage} training", flush=True)
            train = train_one_epoch(
                model,
                opt,
                open_prepared if stage == "open" else prepared,
                "C5",
                BATCH_SIZE,
                rng,
                REPLAY_RATIO,
                MODE,
                VALUE_WEIGHT,
            )
        vm = probability_metrics(model, val)
        mastery = {
            k: mastery_metrics(
                model,
                development[k],
                batch_size=BATCH_SIZE,
                horizon=C5_HORIZON if k == "C5" else HORIZON,
            )
            for k in LEVELS
        }
        rank = candidate_rank(vm, mastery)
        path = output / f"epoch-{epoch:03d}.pt"
        save_checkpoint(
            path,
            model,
            metadata={**config, "epoch": epoch, "stage": stage, "development_rank": rank},
        )
        entry = {
            "epoch": epoch,
            "stage": stage,
            "checkpoint": str(path),
            "sha256": digest(path),
            "training": train,
            "validation": vm,
            "development_mastery": mastery,
            "rank": rank,
        }
        save_json(output / f"epoch-{epoch:03d}.json", entry)
        history.append(entry)
        if best is None or rank < tuple(best["rank"]):
            best = entry
        c5 = mastery["C5"]
        print(
            f"C5 epoch {epoch}: development success {c5['completed']}/{c5['solvable_nonterminal_states']}; "
            f"optimal {c5['optimal_completions']}; val Z={vm['probabilities']['optimal']['mean']:.4f}; "
            f"prior optimal {[mastery[k]['optimal_completions'] for k in LEVELS[:-1]]}",
            flush=True,
        )
    save_json(
        output / "selection.json",
        {"selected": best, "selection_criteria": config["selection_criteria"]},
    )
    save_json(
        output / "history.json", {"epochs": history, "elapsed_seconds": perf_counter() - start}
    )
    print(f"Frozen selected epoch {best['epoch']}; evaluating C5 warm start", flush=True)
    initial, _ = load_checkpoint(checkpoint)
    baseline = evaluate_c5(initial, data, val)
    model, _ = load_checkpoint(best["checkpoint"])
    results = {}
    for level in LEVELS[:-1]:
        print(f"Evaluating retention {level}", flush=True)
        results[level] = evaluate_level(model, data, level)
    print("Evaluating selected C5 on all partitions and obstacle counts", flush=True)
    results["C5"] = evaluate_c5(model, data, val)
    retention_gate = all(results[k]["gate"] for k in LEVELS[:-1])
    result = {
        "configuration": config,
        "selected": best,
        "initial_c5": baseline,
        "retention_reference": {
            k: report["evaluations"][k]["full_independent"] for k in LEVELS[:-1]
        },
        "evaluations": results,
        "historical_c1_c4_mastery_gate": retention_gate,
        "c5_selected_layout_gate": results["C5"]["selected_layout_gate"],
        "global_c5_mastery_confirmed": False,
        "c6_authorized": False,
        "optimizer_updates": sum(e["training"]["updates"] for e in history if e["training"]),
        "note": "Reserved C5 layout groups were not fitted or used for selection. C1–C4 test groups are historical. No automatic C6.",
    }
    save_json(output / "report.json", result)
    write_graphs(
        output, history, levels=LEVELS, current_level="C5", phase_boundary=open_epochs + 0.5
    )
    print(
        f"C5 selected epoch {best['epoch']}: selected-layout gate {result['c5_selected_layout_gate']}; no automatic promotion",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--expanded", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--open-epochs", type=int, default=3)
    p.add_argument("--mixed-epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--allow-unmastered-c4", action="store_true")
    a = p.parse_args()
    run(
        a.dataset,
        a.expanded,
        a.source,
        a.output,
        open_epochs=a.open_epochs,
        mixed_epochs=a.mixed_epochs,
        seed=a.seed,
        learning_rate=a.learning_rate,
        allow_unmastered=a.allow_unmastered_c4,
    )


if __name__ == "__main__":
    main()
