"""Explicitly authorized exploratory C4 continuation; never promotes automatically."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from .curriculum import SPLITS
from .experiment_c3 import probability_metrics
from .expert_dataset import DISCOUNT, digest
from .imitation_v2 import load_level, make_split_plan
from .neural_v2 import load_checkpoint, save_checkpoint
from .training_v2 import (
    HORIZON,
    candidate_rank,
    gate,
    groups,
    mastery_metrics,
    rate,
    save_json,
    train_one_epoch,
)

LEVELS = ("C1", "C2", "C3", "C4")
MODE = "optimal_joint"
BATCH_SIZE = 128
REPLAY_RATIO = 0.30
VALUE_WEIGHT = 1.0


def mastery_passed(metrics):
    return gate(metrics) and metrics["illegal_joint_actions"] == 0


def require_progression_permission(source_report, allow_unmastered):
    if not source_report["historical_mastery_gate"] and not allow_unmastered:
        raise ValueError("C3 mastery gate failed; exploratory C4 requires --allow-unmastered-c3")


def combine_rollouts(parts):
    """Aggregate layout-disjoint exhaustive rollout partitions without double-counting."""
    if not parts or len({(p["decoder"], p["horizon"]) for p in parts}) != 1:
        raise ValueError("Expected a nonempty set of matching rollout definitions")
    additive = (
        "solvable_nonterminal_states",
        "already_terminal_states",
        "completed",
        "optimal_completions",
        "attempted_joint_actions",
        "illegal_joint_actions",
    )
    result = {k: sum(p[k] for p in parts) for k in additive}
    n = result["solvable_nonterminal_states"]
    successful = result["completed"]
    failures = Counter()
    illegal = Counter()
    for p in parts:
        failures.update(p["failures"])
        illegal.update(p["illegal_joint_reasons"])
    result.update(
        decoder=parts[0]["decoder"],
        horizon=parts[0]["horizon"],
        success_rate=rate(successful, n),
        optimal_completion_rate=rate(result["optimal_completions"], n),
        first_optimal_rate=rate(
            sum((p["first_optimal_rate"] or 0) * p["solvable_nonterminal_states"] for p in parts), n
        ),
        mean_successful_steps=rate(
            sum((p["mean_successful_steps"] or 0) * p["completed"] for p in parts), successful
        ),
        mean_excess_successful_steps=rate(
            sum((p["mean_excess_successful_steps"] or 0) * p["completed"] for p in parts),
            successful,
        ),
        failures=dict(failures),
        illegal_joint_reasons=dict(illegal),
        failure_examples=[e for p in parts for e in p["failure_examples"]][:25],
        aggregation="disjoint layout partitions",
    )
    if (
        sum(failures.values()) != n - successful
        or sum(illegal.values()) != result["illegal_joint_actions"]
    ):
        raise ValueError("Rollout accounting mismatch")
    return result


def evaluate_level(model, data, level, prepared=None):
    """Frozen evaluation only; no test metrics are used by checkpoint ranking."""
    splits = {}
    for split in SPLITS:
        examples = data[level][split]
        prep = prepared[split] if prepared and split in prepared else groups(examples)
        splits[split] = {
            "metrics": probability_metrics(model, prep),
            "independent": mastery_metrics(model, examples, batch_size=BATCH_SIZE),
            "legal_joint": mastery_metrics(model, examples, decoder="joint", batch_size=BATCH_SIZE),
        }
    independent = combine_rollouts([x["independent"] for x in splits.values()])
    joint = combine_rollouts([x["legal_joint"] for x in splits.values()])
    return {
        "splits": splits,
        "full_independent": independent,
        "full_legal_joint": joint,
        "gate": mastery_passed(independent),
    }


def write_graphs(output, history, *, levels=LEVELS, current_level="C4", phase_boundary=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [e["epoch"] for e in history]
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for level in levels:
        axs[0, 0].plot(
            x, [e["development_mastery"][level]["success_rate"] for e in history], label=level
        )
        axs[0, 1].plot(
            x,
            [e["development_mastery"][level]["optimal_completion_rate"] for e in history],
            label=level,
        )
    for mass, label in (
        ("optimal", "Optimal"),
        ("legal_suboptimal", "Legal suboptimal"),
        ("illegal", "Illegal"),
    ):
        axs[0, 2].plot(
            x, [e["validation"]["probabilities"][mass]["mean"] for e in history], label=label
        )
    axs[1, 0].plot(
        x, [e["validation"]["value_mse"] for e in history], label=f"{current_level} validation"
    )
    train = history[1:]
    axs[1, 1].plot(x[1:], [e["training"]["policy_loss"] for e in train], label="Policy")
    axs[1, 2].plot(x[1:], [e["training"]["value_mse"] for e in train], label="Value")
    for ax, title in zip(
        axs.flat,
        (
            "Development success",
            "Development optimal completion",
            f"{current_level} validation probability mass",
            f"{current_level} validation value MSE",
            "Training policy loss",
            "Training value MSE",
        ),
        strict=True,
    ):
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
        if phase_boundary is not None:
            ax.axvline(phase_boundary, color="gray", linestyle="--", linewidth=1)
        ax.legend(fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def run(
    dataset,
    matched,
    recovery,
    output,
    *,
    epochs=8,
    seed=19,
    learning_rate=0.001,
    allow_unmastered=False,
):
    if epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Positive epoch count and finite positive learning rate required")
    source_report = json.loads((recovery / "report.json").read_text())
    require_progression_permission(source_report, allow_unmastered)
    selection = source_report["selection"]
    prior = Path(selection["best_checkpoint"])
    if digest(prior) != selection["sha256"]:
        raise ValueError("C3 recovery checkpoint hash mismatch")
    plan = make_split_plan(dataset)
    if plan != json.loads((matched / "split_plan.json").read_text()):
        raise ValueError("C3 matched and C4 dataset split differs")
    model, payload = load_checkpoint(prior)
    meta = payload["metadata"]
    split_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if (
        meta["dataset_manifest_sha256"] != plan["dataset_manifest_sha256"]
        or meta["split_plan_sha256"] != split_hash
        or meta["objective"] != MODE
        or meta["epoch"] != selection["epoch"]
        or payload["discount"] != DISCOUNT
    ):
        raise ValueError("C3 warm-start metadata does not match source experiment")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = {
        "level": "C4",
        "objective": MODE,
        "epochs": epochs,
        "seed": seed,
        "batch_size": BATCH_SIZE,
        "learning_rate": learning_rate,
        "optimizer": "Adam",
        "replay_ratio": REPLAY_RATIO,
        "lambda_value": VALUE_WEIGHT,
        "discount": DISCOUNT,
        "horizon": HORIZON,
        "threads": 1,
        "torch_version": str(torch.__version__),
        "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
        "split_plan_sha256": split_hash,
        "split_version": plan["split_version"],
        "start_checkpoint": str(prior),
        "start_checkpoint_sha256": selection["sha256"],
        "source_c3_historical_mastery_gate": source_report["historical_mastery_gate"],
        "explicit_exploratory_override": allow_unmastered,
        "source_c3_full_independent": source_report["evaluations"]["C3"]["full_independent"],
        "selection_criteria": "same development rank as C3: total failed, total nonoptimal, negative C4 validation optimal joint accuracy, C4 validation value MSE; every epoch including zero",
        "fresh_generalization_confirmed": False,
        "note": "C4 experimental continuation, not certified C3 advancement. No automatic C5.",
    }
    save_json(output / "configuration.json", config)
    save_json(output / "split_plan.json", plan)
    data = {}
    for level in LEVELS:
        print(f"Loading {level} checksum-verified records", flush=True)
        data[level] = load_level(dataset, level, plan)
    print("Packing all C4 training data and C1–C3 replay", flush=True)
    prepared = groups([e for k in LEVELS for e in data[k]["train"]])
    val = groups(data["C4"]["validation"])
    development = {k: data[k]["train"] + data[k]["validation"] for k in LEVELS}
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    history = []
    best = None
    start = perf_counter()
    for epoch in range(epochs + 1):
        train = None
        if epoch:
            print(f"C4 epoch {epoch}/{epochs}: training", flush=True)
            train = train_one_epoch(
                model, opt, prepared, "C4", BATCH_SIZE, rng, REPLAY_RATIO, MODE, VALUE_WEIGHT
            )
        vm = probability_metrics(model, val)
        mastery = {k: mastery_metrics(model, development[k], batch_size=BATCH_SIZE) for k in LEVELS}
        rank = candidate_rank(vm, mastery)
        path = output / f"epoch-{epoch:03d}.pt"
        save_checkpoint(path, model, metadata={**config, "epoch": epoch, "development_rank": rank})
        entry = {
            "epoch": epoch,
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
        c4 = mastery["C4"]
        print(
            f"C4 epoch {epoch}: development completed {c4['completed']}/{c4['solvable_nonterminal_states']}; "
            f"optimal {c4['optimal_completions']}; illegal {c4['illegal_joint_actions']}; "
            f"val Z={vm['probabilities']['optimal']['mean']:.4f}; "
            f"prior dev mastery {[mastery_passed(mastery[k]) for k in LEVELS[:-1]]}",
            flush=True,
        )
    # Freeze before any held-out evaluation, including the epoch-zero reference.
    save_json(
        output / "selection.json",
        {"selected": best, "selection_criteria": config["selection_criteria"]},
    )
    save_json(
        output / "history.json", {"epochs": history, "elapsed_seconds": perf_counter() - start}
    )
    print(
        f"Frozen selected epoch {best['epoch']}; evaluating C4 warm start and selected model",
        flush=True,
    )
    initial, _ = load_checkpoint(prior)
    baseline = evaluate_level(initial, data, "C4", {"validation": val})
    model, _ = load_checkpoint(best["checkpoint"])
    results = {}
    for level in LEVELS:
        print(f"Evaluating selected checkpoint: exhaustive {level}", flush=True)
        results[level] = evaluate_level(
            model, data, level, {"validation": val} if level == "C4" else None
        )
    passed = all(results[k]["gate"] for k in LEVELS)
    report = {
        "configuration": config,
        "selected": best,
        "initial_c4": baseline,
        "retention_reference": {
            k: source_report["evaluations"][k]["full_independent"] for k in LEVELS[:-1]
        },
        "evaluations": results,
        "historical_c1_c4_mastery_gate": passed,
        "fresh_generalization_confirmed": False,
        "c5_authorized": False,
        "optimizer_updates": sum(e["training"]["updates"] for e in history if e["training"]),
        "note": "Historical test used after freezing selected checkpoint. C5 remains a separate decision.",
    }
    save_json(output / "report.json", report)
    write_graphs(output, history)
    print(
        f"C4 selected epoch {best['epoch']}: full mastery gate {passed}; no automatic promotion",
        flush=True,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--recovery", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--allow-unmastered-c3", action="store_true")
    a = p.parse_args()
    run(
        a.dataset,
        a.matched,
        a.recovery,
        a.output,
        epochs=a.epochs,
        seed=a.seed,
        learning_rate=a.learning_rate,
        allow_unmastered=a.allow_unmastered_c3,
    )


if __name__ == "__main__":
    main()
