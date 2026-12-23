"""Exploratory C6: cooperative two-agent 3x3 planning with certified exact labels."""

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
from .c6_dataset import HORIZON as C6_HORIZON
from .c6_dataset import HORIZONS, observation_key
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
from .experiment_c5 import evaluate_c5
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

LEVELS = ("C1", "C2", "C3", "C4", "C5", "C6")


def plan_hash(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def require_progression_permission(report, allowed):
    if (
        not (
            report["historical_c1_c4_mastery_gate"]
            and report["c5_selected_layout_gate"]
            and report["global_c5_mastery_confirmed"]
        )
        and not allowed
    ):
        raise ValueError("C5 mastery not confirmed; exploratory C6 requires --allow-unmastered-c5")


def representatives(examples):
    """One example per certified observation and horizon, with matching labels."""
    selected = {}
    signatures = {}
    times = {}
    for e in examples:
        key = observation_key(e.state)
        horizon = e.encoded.remaining_steps
        pair = key, horizon
        signature = (
            e.status,
            e.distance,
            e.complete,
            e.value_target,
            e.policy_enabled,
            tuple(sorted(e.optimal)),
            tuple(sorted(e.legal.tuples)),
        )
        if pair in signatures and signatures[pair] != signature:
            raise ValueError("C6 equivalent records have conflicting labels")
        signatures[pair] = signature
        selected.setdefault(pair, e)
        times.setdefault(key, set()).add(horizon)
    if any(t != set(HORIZONS) for t in times.values()):
        raise ValueError("C6 equivalent class missing required time supervision")
    return list(selected.values())


def open_only(prepared):
    result = {}
    for key, batch in prepared.items():
        indices = [
            i for i, e in enumerate(batch.examples) if e.level != "C6" or not e.state.obstacles
        ]
        if len(indices) == len(batch.examples):
            result[key] = batch
        elif indices:
            result[key] = slice_batch(batch, indices)
    return result


def rollout_c6(model, examples, decoder="independent"):
    return mastery_metrics(
        model,
        examples,
        decoder=decoder,
        batch_size=BATCH_SIZE,
        horizon=C6_HORIZON,
        equivalence_key=observation_key,
    )


def evaluate_c6(model, data, representative_data, validation=None):
    """Physical-state counts using certified equivalent rollouts; metrics use unique inputs."""
    splits = {}
    for split in SPLITS:
        print(f"  C6 {split} rollout and probability evaluation", flush=True)
        examples = data["C6"][split]
        independent, joint = {}, {}
        for count in range(4):
            subset = [e for e in examples if len(e.state.obstacles) == count]
            independent[str(count)] = rollout_c6(model, subset)
            joint[str(count)] = rollout_c6(model, subset, "joint")
        splits[split] = {
            "metrics": probability_metrics(
                model,
                validation
                if split == "validation" and validation is not None
                else groups(representative_data[split]),
            ),
            "independent": combine_rollouts(list(independent.values())),
            "legal_joint": combine_rollouts(list(joint.values())),
            "by_obstacle_count": independent,
            "by_obstacle_count_legal_joint": joint,
        }
    independent = combine_rollouts([s["independent"] for s in splits.values()])
    joint = combine_rollouts([s["legal_joint"] for s in splits.values()])
    return {
        "splits": splits,
        "full_independent": independent,
        "full_legal_joint": joint,
        "selected_layout_gate": mastery_passed(independent),
        "scope": "Physical states of bounded selected orientations; counts weighted by certified equivalence.",
        "probability_metrics_scope": "One observation-equivalence representative per remaining-time horizon.",
    }


def run(
    dataset,
    expanded_c5,
    expanded_c6,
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
        raise ValueError("Positive phase lengths and finite positive learning rate required")
    report = json.loads((source / "report.json").read_text())
    require_progression_permission(report, allow_unmastered)
    selection = report["selected"]
    checkpoint = Path(selection["checkpoint"])
    if digest(checkpoint) != selection["sha256"]:
        raise ValueError("Selected C5 checkpoint hash mismatch")
    prior_plan = make_split_plan(dataset)
    c5_plan = make_split_plan(expanded_c5)
    prior_file, c5_file = source / "prior_split_plan.json", source / "c5_split_plan.json"
    if prior_plan != json.loads(prior_file.read_text()) or c5_plan != json.loads(
        c5_file.read_text()
    ):
        raise ValueError("C5 curriculum splits do not match the verified datasets")
    model, payload = load_checkpoint(checkpoint)
    meta = payload["metadata"]
    if (
        meta["dataset_manifest_sha256"] != prior_plan["dataset_manifest_sha256"]
        or meta["split_plan_sha256"] != plan_hash(prior_plan)
        or meta["expanded_manifest_sha256"] != c5_plan["dataset_manifest_sha256"]
        or meta["expanded_split_sha256"] != plan_hash(c5_plan)
        or meta["objective"] != MODE
        or meta["epoch"] != selection["epoch"]
        or meta["level"] != "C5"
        or payload["discount"] != DISCOUNT
    ):
        raise ValueError("C5 warm-start metadata mismatch")
    manifest = json.loads((expanded_c6 / "manifest.json").read_text())
    if (
        manifest["source_manifest_sha256"] != prior_plan["dataset_manifest_sha256"]
        or manifest["source_split_file_sha256"] != digest(prior_file)
        or manifest["c5_split_file_sha256"] != digest(c5_file)
        or manifest["rollout_horizon"] != C6_HORIZON
    ):
        raise ValueError("C6 exact expansion source/horizon mismatch")
    c6_plan = make_split_plan(expanded_c6)
    if any(
        p["groups"].get(g, s) != s
        for g, s in c6_plan["groups"].items()
        for p in (prior_plan, c5_plan)
    ):
        raise ValueError("C6 differs from a prior layout-group split")
    if not all(c6_plan["coverage"]["C6"][s]["policy"] for s in SPLITS):
        raise ValueError("C6 requires policy supervision in every partition")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = {
        "level": "C6",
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
        "c6_rollout_horizon": C6_HORIZON,
        "threads": 1,
        "torch_version": str(torch.__version__),
        "dataset_manifest_sha256": prior_plan["dataset_manifest_sha256"],
        "split_plan_sha256": plan_hash(prior_plan),
        "split_version": prior_plan["split_version"],
        "c5_manifest_sha256": c5_plan["dataset_manifest_sha256"],
        "c5_split_sha256": plan_hash(c5_plan),
        "expanded_manifest_sha256": c6_plan["dataset_manifest_sha256"],
        "expanded_split_sha256": plan_hash(c6_plan),
        "expanded_dataset": str(expanded_c6),
        "source_report_sha256": digest(source / "report.json"),
        "start_checkpoint": str(checkpoint),
        "start_checkpoint_sha256": selection["sha256"],
        "source_c1_c4_mastery_gate": report["historical_c1_c4_mastery_gate"],
        "source_c5_selected_layout_gate": report["c5_selected_layout_gate"],
        "source_c5_global_mastery": report["global_c5_mastery_confirmed"],
        "explicit_exploratory_override": allow_unmastered,
        "selection_criteria": "C1–C6 physical development failures, then nonoptimal completions, C6 unique-input validation optimal action accuracy, value MSE; epoch zero eligible.",
        "scope": "Exploratory exact selected-layout C6; no automatic C7.",
    }
    save_json(output / "configuration.json", config)
    save_json(output / "prior_split_plan.json", prior_plan)
    save_json(output / "c5_split_plan.json", c5_plan)
    save_json(output / "c6_split_plan.json", c6_plan)
    data = {}
    for level in LEVELS[:4]:
        print(f"Loading retention {level}", flush=True)
        data[level] = load_level(dataset, level, prior_plan)
    print("Loading retention C5", flush=True)
    data["C5"] = load_level(expanded_c5, "C5", c5_plan)
    print("Loading expanded C6 physical states", flush=True)
    data["C6"] = load_level(expanded_c6, "C6", c6_plan)
    rep = {}
    for split in SPLITS:
        if any(
            not e.complete or (e.distance is not None and e.distance > C6_HORIZON)
            for e in data["C6"][split]
        ):
            raise ValueError("C6 labels incomplete or too long")
        rep[split] = representatives(data["C6"][split])
        expected = manifest["equivalence_classes_by_split"][split] * len(HORIZONS)
        if len(rep[split]) != expected:
            raise ValueError("C6 representative coverage mismatch")
        print(f"C6 {split}: {len(rep[split])} unique state/time inputs", flush=True)
    prepared = groups([e for k in LEVELS[:-1] for e in data[k]["train"]] + rep["train"])
    open_prepared = open_only(prepared)
    val = groups(rep["validation"])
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
            print(f"C6 epoch {epoch}/{total}: {stage} training", flush=True)
            train = train_one_epoch(
                model,
                opt,
                open_prepared if stage == "open" else prepared,
                "C6",
                BATCH_SIZE,
                rng,
                REPLAY_RATIO,
                MODE,
                VALUE_WEIGHT,
            )
        vm = probability_metrics(model, val)
        mastery = {
            k: rollout_c6(model, development[k])
            if k == "C6"
            else mastery_metrics(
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
        c6 = mastery["C6"]
        print(
            f"C6 epoch {epoch}: development success {c6['completed']}/{c6['solvable_nonterminal_states']}; "
            f"optimal {c6['optimal_completions']}; illegal {c6['illegal_joint_actions']}; "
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
    print(f"Frozen selected epoch {best['epoch']}; C6 warm-start evaluation", flush=True)
    initial, _ = load_checkpoint(checkpoint)
    baseline = evaluate_c6(initial, data, rep, val)
    model, _ = load_checkpoint(best["checkpoint"])
    results = {}
    for level in LEVELS[:4]:
        print(f"Evaluating retention {level}", flush=True)
        results[level] = evaluate_level(model, data, level)
    print("Evaluating retention C5", flush=True)
    results["C5"] = evaluate_c5(model, data)
    print("Evaluating selected C6 partitions", flush=True)
    results["C6"] = evaluate_c6(model, data, rep, val)
    result = {
        "configuration": config,
        "selected": best,
        "initial_c6": baseline,
        "retention_reference": {
            k: report["evaluations"][k]["full_independent"] for k in LEVELS[:-1]
        },
        "evaluations": results,
        "historical_c1_c4_mastery_gate": all(results[k]["gate"] for k in LEVELS[:4]),
        "c5_selected_layout_gate": results["C5"]["selected_layout_gate"],
        "c6_selected_layout_gate": results["C6"]["selected_layout_gate"],
        "global_c6_mastery_confirmed": False,
        "c7_authorized": False,
        "optimizer_updates": sum(e["training"]["updates"] for e in history if e["training"]),
        "note": "C6 partition groups retained prior assignments. Reserved test not used in selection; some groups were previously measured in C5. No global 3x3 mastery claim.",
    }
    save_json(output / "report.json", result)
    write_graphs(
        output, history, levels=LEVELS, current_level="C6", phase_boundary=open_epochs + 0.5
    )
    print(
        f"C6 selected epoch {best['epoch']}: selected-layout gate {result['c6_selected_layout_gate']}; no automatic promotion",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--expanded-c5", type=Path, required=True)
    p.add_argument("--expanded-c6", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--open-epochs", type=int, default=3)
    p.add_argument("--mixed-epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--allow-unmastered-c5", action="store_true")
    a = p.parse_args()
    run(
        a.dataset,
        a.expanded_c5,
        a.expanded_c6,
        a.source,
        a.output,
        open_epochs=a.open_epochs,
        mixed_epochs=a.mixed_epochs,
        seed=a.seed,
        learning_rate=a.learning_rate,
        allow_unmastered=a.allow_unmastered_c5,
    )


if __name__ == "__main__":
    main()
