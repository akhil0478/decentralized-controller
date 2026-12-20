"""Verify the untrained V2 model against saved expert records (no optimizer updates)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.planner.curriculum import SPLITS
from src.planner.expert_dataset import SCHEMA_VERSION, decode_state, digest, iter_rows
from src.planner.neural_v2 import (
    AgentPolicyValueCNN,
    architecture_metadata,
    collate_states,
    encode_state,
    load_checkpoint,
    save_checkpoint,
)
from src.planner.state import make_initial_state


def check_batch(model, examples):
    batch = collate_states(examples)
    b, n, _, h, w = batch.policy_grids.shape
    if not torch.isfinite(batch.policy_grids).all() or not torch.isfinite(batch.features).all():
        raise AssertionError("Nonfinite encoded neural input")
    if not torch.equal(
        batch.policy_grids[:, :, :7], batch.global_grids[:, None, :7].expand(-1, n, -1, -1, -1)
    ):
        raise AssertionError("Ego views changed common channels")
    if (
        batch.global_grids[:, 7:].count_nonzero()
        or not (batch.policy_grids[:, :, 7:].sum(dim=(2, 3, 4)) == 1).all()
    ):
        raise AssertionError("Invalid ego markers")
    output = model(batch)
    if output.policy_logits.shape != (b, n, 7) or output.values.shape != (b,):
        raise AssertionError("Unexpected model output shape")
    if not all(
        torch.isfinite(x).all() for x in (output.policy_logits, output.values, output.raw_values)
    ):
        raise AssertionError("Nonfinite model output")
    if not ((output.raw_values >= 0) & (output.raw_values <= 1)).all():
        raise AssertionError("Value outside [0,1]")
    goals = batch.goal_reached
    timeouts = ~goals & (batch.remaining_steps == 0)
    normal = ~goals & ~timeouts
    if not (
        (output.values[goals] == 1).all()
        and (output.values[timeouts] == 0).all()
        and torch.equal(output.values[normal], output.raw_values[normal])
    ):
        raise AssertionError("Incorrect exact terminal value")
    return {
        "records": b,
        "agent_views": b * n,
        "goal_records": int(goals.sum()),
        "timeout_records": int(timeouts.sum()),
        "grid_size": [h, w],
    }


def check_dataset(model, dataset: Path, batch_size: int):
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported expert dataset schema")
    for name, info in manifest["files"].items():
        path = dataset / name
        if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            raise ValueError(f"Expert dataset checksum mismatch: {name}")
    results = {}
    totals = defaultdict(int)
    with torch.inference_mode():
        for level, info in sorted(manifest["levels"].items()):
            for split in SPLITS:
                pending = defaultdict(list)
                counts = defaultdict(int)

                def flush(key):
                    examples = pending[key]
                    if not examples:
                        return
                    metrics = check_batch(model, examples)
                    for field in ("records", "agent_views", "goal_records", "timeout_records"):
                        counts[field] += metrics[field]
                    examples.clear()

                for record in iter_rows(dataset / level / f"{split}.jsonl.gz"):
                    state = decode_state(record)
                    encoded = encode_state(state, record["remaining_time"])
                    if encoded.agent_ids != tuple(record["agent_ids"]):
                        raise AssertionError("Expert record agent order mismatch")
                    key = (state.grid_size, len(state.agents))
                    pending[key].append(encoded)
                    if len(pending[key]) >= batch_size:
                        flush(key)
                for key in pending:
                    flush(key)
                if counts["records"] != info["splits"][split]["records"]:
                    raise AssertionError("Did not evaluate every expert record")
                results[f"{level}/{split}"] = dict(counts)
                for key, value in counts.items():
                    totals[key] += value
            print(f"Verified {level}", file=sys.stderr, flush=True)
    return {"dataset_totals": dict(totals), "dataset_partitions": results}


def representative_states():
    for size, agents, blocks in ((2, 1, 0), (2, 2, 3), (3, 3, 2), (5, 4, 4), (7, 2, 5)):
        cells = [(x, y) for x in range(1, size + 1) for y in range(1, size + 1)]
        yield make_initial_state(
            grid_size=size, block_count=blocks, agent_positions=tuple(cells[:agents])
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Optional Milestone 3 dataset directory")
    parser.add_argument("--output", type=Path, help="Fresh JSON report path")
    parser.add_argument("--checkpoint-output", type=Path, help="Fresh UNTRAINED V2 checkpoint path")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch-size and threads must be positive")
    for path in (args.output, args.checkpoint_output):
        if path is not None and (path.exists() or path.is_symlink()):
            parser.error(f"Refusing to overwrite {path}")
    if (
        args.output is not None
        and args.checkpoint_output is not None
        and (args.output.resolve() == args.checkpoint_output.resolve())
    ):
        parser.error("Report and checkpoint paths must be different")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = AgentPolicyValueCNN().eval()
    initial_parameters = {name: p.detach().clone() for name, p in model.state_dict().items()}
    start = perf_counter()
    report = {
        "training_status": "untrained_random_initialization",
        "seed": args.seed,
        "torch_version": str(torch.__version__),
        "architecture": architecture_metadata(),
        "parameter_counts": {
            "convolutions": sum(p.numel() for p in model.convolutions.parameters()),
            "policy_head": sum(p.numel() for p in model.policy_head.parameters()),
            "value_head": sum(p.numel() for p in model.value_head.parameters()),
            "total": sum(p.numel() for p in model.parameters()),
        },
        "representative_shapes": [],
    }
    with torch.inference_mode():
        for state in representative_states():
            encoded = encode_state(state, 16)
            report["representative_shapes"].append(check_batch(model, [encoded]))
    if args.dataset is not None:
        report.update(check_dataset(model, args.dataset, args.batch_size))
    if any(not torch.equal(t, model.state_dict()[name]) for name, t in initial_parameters.items()):
        raise AssertionError("Verification unexpectedly modified model weights")
    report["weights_unchanged"] = True
    if args.checkpoint_output is not None:
        save_checkpoint(
            args.checkpoint_output,
            model,
            metadata={"training_status": "untrained_random_initialization", "seed": args.seed},
        )
        loaded, _ = load_checkpoint(args.checkpoint_output)
        examples = [encode_state(state, 16) for state in representative_states()]
        with torch.inference_mode():
            for example in examples:
                batch = collate_states([example])
                a, b = model(batch), loaded(batch)
                torch.testing.assert_close(a.policy_logits, b.policy_logits, rtol=0, atol=0)
                torch.testing.assert_close(a.raw_values, b.raw_values, rtol=0, atol=0)
                torch.testing.assert_close(a.values, b.values, rtol=0, atol=0)
        report["checkpoint_roundtrip"] = "bit-identical predictions"
        report["checkpoint_sha256"] = digest(args.checkpoint_output)
    report["elapsed_seconds"] = perf_counter() - start
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
