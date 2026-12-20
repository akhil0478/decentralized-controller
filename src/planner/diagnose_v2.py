"""Recheck frozen Milestone 5 checkpoints with balanced slices and both decoders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .curriculum import SPLITS
from .imitation_v2 import load_level, make_split_plan
from .neural_v2 import load_checkpoint
from .training_v2 import (
    balanced_diagnostic_metrics,
    decision_metrics,
    groups,
    mastery_metrics,
    save_json,
)


def diagnose(dataset, run, batch_size=256):
    report = json.loads((run / "report.json").read_text())
    plan = make_split_plan(dataset)
    if plan != json.loads((run / "split_plan.json").read_text()):
        raise ValueError("Dataset does not match the training split")
    results = {}
    loaded = {}
    for level, entry in report["levels"].items():
        loaded[level] = load_level(dataset, level, plan)
        model, payload = load_checkpoint(run / level / "selected_checkpoint.pt")
        metadata = payload["metadata"]
        if (
            metadata["dataset_manifest_sha256"] != plan["dataset_manifest_sha256"]
            or metadata["split_version"] != plan["split_version"]
            or metadata["level"] != level
            or metadata["mode"] != entry["selected_mode"]
        ):
            raise ValueError("Selected checkpoint metadata does not match this run")
        splits = {}
        for name, data in loaded.items():
            splits[name] = {}
            for split in SPLITS:
                splits[name][split] = {
                    "balanced": balanced_diagnostic_metrics(
                        model, data[split], batch_size, report["training_seed"]
                    ),
                    "independent": mastery_metrics(model, data[split], batch_size=batch_size),
                    "legal_joint": mastery_metrics(
                        model, data[split], decoder="joint", batch_size=batch_size
                    ),
                }
        development_comparison = {}
        for mode in entry["comparison"]:
            candidate, _ = load_checkpoint(run / level / mode / "best_mastery_checkpoint.pt")
            development = loaded[level]["train"] + loaded[level]["validation"]
            development_comparison[mode] = {
                "decision_metrics": decision_metrics(
                    candidate, groups(development), batch_size, mode
                ),
                "independent": mastery_metrics(candidate, development, batch_size=batch_size),
                "legal_joint": mastery_metrics(
                    candidate, development, decoder="joint", batch_size=batch_size
                ),
            }
        results[level] = {
            "selected_checkpoint": str(run / level / "selected_checkpoint.pt"),
            "splits": splits,
            "development_comparison": development_comparison,
        }
        print(f"Diagnosed {level}", flush=True)
    return {
        "note": "Post-training diagnostics only. No weights, mode selection or promotion decisions changed.",
        "levels": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    save_json(args.output, diagnose(args.dataset, args.run))


if __name__ == "__main__":
    main()
