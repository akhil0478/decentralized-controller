"""Exploratory recovery of perfect-development intermediate C3 epochs.

Never change the matched comparison, optimizer settings, or promotion gate.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from .experiment_c3 import (
    BATCH_SIZE,
    LEVELS,
    LR,
    REPLAY_RATIO,
    SEED,
    VALUE_WEIGHT,
    evaluate_frozen,
    probability_metrics,
    rollout,
)
from .expert_dataset import digest
from .imitation_v2 import load_level, make_split_plan
from .neural_v2 import load_checkpoint, save_checkpoint
from .training_v2 import candidate_rank, groups, save_json, train_one_epoch


def recover(dataset, original, output):
    """Replay verified training, freeze only development-selected recovered weights."""
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    plan = make_split_plan(dataset)
    if plan != json.loads((original / "split_plan.json").read_text()):
        raise ValueError("Dataset split differs")
    cfg = json.loads((original / "configuration.json").read_text())
    if cfg["epochs"] != 80 or cfg["seed"] != SEED:
        raise ValueError("Recovery expects the original matched experiment")
    source = Path(cfg["start_checkpoint"])
    if digest(source) != cfg["start_checkpoint_sha256"]:
        raise ValueError("Warm-start checkpoint checksum mismatch")
    old = json.loads((original / "optimal_joint/metrics.json").read_text())
    # Predeclare all intermediate epochs with perfect C3 development optimality.
    targets = [
        e["epoch"]
        for e in old["history"]
        if e["independent"]["optimal_completion_rate"] == 1.0 and "checkpoint" not in e
    ]
    if not targets:
        raise ValueError("No unsaved perfect-development epochs")
    save_json(
        output / "protocol.json",
        {
            "targets": targets,
            "original_run": str(original),
            "configuration": cfg,
            "selection": "all previously observed perfect-development epochs; choose by original development rank after C1/C2 retention; historical test after selection",
            "note": "Exploratory checkpoint recovery, not part of the initial matched comparison.",
        },
    )
    model, _ = load_checkpoint(source)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    data = {k: load_level(dataset, k, plan) for k in LEVELS}
    prepared = groups([e for k in LEVELS for e in data[k]["train"]])
    evaluation = {k: {s: groups(data[k][s]) for s in ("train", "validation")} for k in LEVELS}
    checks = []
    candidates = []
    for epoch in range(1, max(targets) + 1):
        train_one_epoch(
            model,
            optimizer,
            prepared,
            "C3",
            BATCH_SIZE,
            rng,
            REPLAY_RATIO,
            "optimal_joint",
            VALUE_WEIGHT,
        )
        existing = original / "optimal_joint" / f"epoch-{epoch:03d}.pt"
        if existing.exists():
            reference, _ = load_checkpoint(existing)
            equal = all(
                torch.equal(x, y)
                for x, y in zip(model.parameters(), reference.parameters(), strict=True)
            )
            checks.append(
                {"epoch": epoch, "bitwise_equal": equal, "reference_sha256": digest(existing)}
            )
            if not equal:
                raise RuntimeError(f"Replay diverged from original weights at epoch {epoch}")
            print(f"Replay weight equality at epoch {epoch}: {equal}", flush=True)
        if epoch in targets:
            mastery = {k: rollout(model, data[k]["train"] + data[k]["validation"]) for k in LEVELS}
            v = probability_metrics(model, evaluation["C3"]["validation"])
            recorded = old["history"][epoch]
            if (
                mastery["C3"]["optimal_completions"]
                != recorded["independent"]["optimal_completions"]
                or v["value_mse"] != recorded["fixed"]["validation"]["value_mse"]
            ):
                raise RuntimeError(f"Recovered epoch {epoch} metrics differ")
            rank = candidate_rank(v, mastery)
            path = output / f"epoch-{epoch:03d}.pt"
            save_checkpoint(
                path,
                model,
                metadata={
                    **cfg,
                    "epoch": epoch,
                    "objective": "optimal_joint",
                    "selection": "exploratory recovered development-perfect epoch",
                    "rank": rank,
                },
            )
            candidates.append(
                {
                    "epoch": epoch,
                    "rank": rank,
                    "best_checkpoint": str(path),
                    "sha256": digest(path),
                    "development_mastery": mastery,
                    "validation": v,
                }
            )
            print(f"Recovered epoch {epoch}: development rank {rank}", flush=True)
    chosen = min(candidates, key=lambda e: tuple(e["rank"]))
    save_json(
        output / "selection.json",
        {"selected": chosen, "candidates": candidates, "verified_replay": checks},
    )
    for k in LEVELS:
        evaluation[k]["test"] = groups(data[k]["test"])
    final = evaluate_frozen(chosen, data, evaluation)
    report = {
        "selection": chosen,
        "verified_replay": checks,
        "evaluations": final,
        "historical_mastery_gate": all(x["gate"] for x in final.values()),
        "fresh_generalization_confirmed": False,
        "c4_authorized": False,
    }
    save_json(output / "report.json", report)
    print(
        f"Recovered epoch {chosen['epoch']}: historical gate {report['historical_mastery_gate']}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    recover(a.dataset, a.original, a.output)


if __name__ == "__main__":
    main()
