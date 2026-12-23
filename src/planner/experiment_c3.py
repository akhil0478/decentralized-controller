"""Matched C3 objective correction experiment; never advances the curriculum."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import torch

from .curriculum import SPLITS
from .expert_dataset import DISCOUNT, digest
from .imitation_v2 import joint_log_scores, load_level, make_split_plan, masked_log_probabilities
from .neural_v2 import load_checkpoint, save_checkpoint
from .training_v2 import (
    HORIZON,
    batches,
    candidate_rank,
    gate,
    groups,
    mastery_metrics,
    rate,
    save_json,
    snapshot,
    train_one_epoch,
)

LEVELS = ("C1", "C2", "C3")
MODES = ("soft", "optimal_joint")
SEED = 19
BATCH_SIZE = 128
LR = 0.002
REPLAY_RATIO = 0.30
VALUE_WEIGHT = 1.0
EVAL_EVERY = 10


def distribution(values):
    """A reproducible histogram plus exact quantiles (median is interpolated)."""
    if not values:
        return None
    x = torch.cat(values).double()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite diagnostic samples")
    quantiles = torch.quantile(
        x, torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0], dtype=x.dtype)
    )
    return {
        "count": x.numel(),
        "mean": x.mean().item(),
        "min": quantiles[0].item(),
        "p05": quantiles[1].item(),
        "p25": quantiles[2].item(),
        "median": quantiles[3].item(),
        "p75": quantiles[4].item(),
        "p95": quantiles[5].item(),
        "max": quantiles[6].item(),
        "histogram_0_to_1": torch.histc(x.abs().clamp(0, 1), bins=20, min=0, max=1).int().tolist(),
    }


def probability_metrics(model, prepared, *, samples=False):
    """Raw factorized probability decomposition; never used to normalize a loss."""
    model.eval()
    policy_count = agent_count = value_count = optimal_ok = legal_ok = certified = 0
    soft_sum = nll_sum = entropy_sum = value_sum = 0.0
    masses = {k: [] for k in ("optimal", "legal_suboptimal", "illegal")}
    errors, predictions, targets = [], [], []
    per_state = []
    with torch.inference_mode():
        for batch in batches(prepared, BATCH_SIZE):
            output = model(batch.encoded)
            ve = batch.value_enabled
            v = output.raw_values[ve]
            t = batch.values[ve]
            if v.numel():
                err = v - t
                errors.append(err.cpu())
                predictions.append(v.cpu())
                targets.append(t.cpu())
                value_sum += torch.nn.functional.mse_loss(v, t).item() * v.numel()
                value_count += v.numel()
            pe = batch.policy_enabled
            n = int(pe.sum())
            if not n:
                continue
            policy_count += n
            lp = masked_log_probabilities(output.policy_logits[pe], batch.mask[pe])
            agent_count += lp.shape[0] * lp.shape[1]
            prob = lp.exp()
            entropy_sum += -(prob * lp.masked_fill(~batch.mask[pe], 0.0)).sum().item()
            soft = batch.soft[pe]
            soft_sum += -(soft * lp.masked_fill(soft == 0, 0.0)).sum(-1).mean(-1).sum().item()
            joint = batch.legal_joint[pe]
            legal = batch.legal_joint_enabled[pe]
            optimal = (batch.joint_targets[pe] > 0) & legal
            scores = joint_log_scores(lp, joint)
            # Compute diagnostic probability sums in float64 to limit subtraction error.
            opt_log = torch.logsumexp(scores.masked_fill(~optimal, -torch.inf), -1)
            nll_sum += -opt_log.sum().item()
            probabilities = scores.double().exp().masked_fill(~legal, 0.0)
            z = probabilities.masked_fill(~optimal, 0.0).sum(-1)
            ls = probabilities.masked_fill(optimal, 0.0).sum(-1)
            pl = probabilities.sum(-1)
            ill = 1 - pl
            if (ill < -2e-6).any() or not torch.allclose(
                z + ls + ill, torch.ones_like(z), atol=2e-6, rtol=0
            ):
                raise ValueError("Invalid joint probability decomposition")
            masses["optimal"].append(z.clamp(0, 1).cpu())
            masses["legal_suboptimal"].append(ls.clamp(0, 1).cpu())
            masses["illegal"].append(ill.clamp(0, 1).cpu())
            independent = lp.argmax(-1)
            matches = (joint == independent[:, None]).all(-1) & legal
            correct = (matches & optimal).any(-1)
            optimal_ok += int(correct.sum())
            legal_ok += int(matches.any(-1).sum())
            m = lp.max(-1).values.double().sum(-1).exp()
            certificate = 1 - z + 2e-6 < m
            if (certificate & ~correct).any():
                raise AssertionError("Sufficient argmax certificate contradicted")
            certified += int(certificate.sum())
            if samples:
                for e, zz, uu, ii, cc in zip(
                    (e for e in batch.examples if e.policy_enabled),
                    z.tolist(),
                    ls.tolist(),
                    ill.tolist(),
                    correct.tolist(),
                    strict=True,
                ):
                    per_state.append(
                        {
                            "record_id": e.record_id,
                            "optimal": zz,
                            "legal_suboptimal": uu,
                            "illegal": ii,
                            "argmax_optimal": cc,
                        }
                    )
    result = {
        "policy_records": policy_count,
        "value_records": value_count,
        "optimal_joint_loss": rate(nll_sum, policy_count),
        "soft_cross_entropy": rate(soft_sum, policy_count),
        "individual_policy_entropy": rate(entropy_sum, agent_count),
        "optimal_joint_accuracy": rate(optimal_ok, policy_count),
        "legal_joint_rate": rate(legal_ok, policy_count),
        "argmax_certificate_rate": rate(certified, policy_count),
        "value_mse": rate(value_sum, value_count),
        "probabilities": {k: distribution(v) for k, v in masses.items()},
        "signed_value_error": distribution(errors),
        "absolute_value_error": distribution([x.abs() for x in errors]),
        "predicted_value": distribution(predictions),
        "expert_return": distribution(targets),
    }
    if value_count:
        pred, exact = torch.cat(predictions), torch.cat(targets)
        ids = (pred * 10).long().clamp(0, 9)
        result["value_calibration"] = [
            {
                "prediction_bin": i,
                "count": int((ids == i).sum()),
                "mean_prediction": pred[ids == i].mean().item() if (ids == i).any() else None,
                "mean_expert_return": exact[ids == i].mean().item() if (ids == i).any() else None,
            }
            for i in range(10)
        ]
    if samples:
        result["per_policy_record"] = per_state
        result["value_prediction_pairs"] = (
            [
                {"predicted": a, "expert": b}
                for a, b in zip(
                    torch.cat(predictions).tolist(), torch.cat(targets).tolist(), strict=True
                )
            ]
            if value_count
            else []
        )
    return result


def rollout(model, examples, decoder="independent"):
    return mastery_metrics(model, examples, decoder=decoder, batch_size=BATCH_SIZE)


def matched_candidate(mode, prior, data, prepared, evaluation, configuration, folder):
    model, _ = load_checkpoint(prior)
    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rng = random.Random(SEED)
    folder.mkdir()
    start = perf_counter()
    history = []
    best = None
    best_weights = None
    development = {k: data[k]["train"] + data[k]["validation"] for k in LEVELS}

    def checkpoint(name, epoch, rank=None):
        path = folder / (name + ".pt")
        save_checkpoint(
            path,
            model,
            metadata={
                **configuration,
                "objective": mode,
                "epoch": epoch,
                "candidate_rank": rank,
                "selection": "development only",
                "level": "C3",
            },
        )
        return str(path)

    for epoch in range(configuration["epochs"] + 1):
        train = (
            None
            if epoch == 0
            else train_one_epoch(
                model,
                optimizer,
                prepared,
                "C3",
                BATCH_SIZE,
                rng,
                REPLAY_RATIO,
                mode,
                VALUE_WEIGHT,
                collect_gradients=True,
            )
        )
        fixed = {
            split: probability_metrics(model, evaluation["C3"][split])
            for split in ("train", "validation")
        }
        current = rollout(model, development["C3"])
        current_joint = rollout(model, development["C3"], "joint")
        entry = {
            "epoch": epoch,
            "optimizer": train,
            "fixed": fixed,
            "independent": current,
            "legal_joint": current_joint,
        }
        if epoch == 0 or epoch == 1 or epoch % EVAL_EVERY == 0 or epoch == configuration["epochs"]:
            mastery = {k: rollout(model, development[k]) for k in LEVELS[:-1]}
            mastery["C3"] = current
            entry["development_mastery"] = mastery
            entry["retention_value"] = {
                k: {
                    s: probability_metrics(model, evaluation[k][s]) for s in ("train", "validation")
                }
                for k in LEVELS[:-1]
            }
            rank = candidate_rank(fixed["validation"], mastery)
            entry["rank"] = rank
            entry["checkpoint"] = checkpoint(f"epoch-{epoch:03d}", epoch, rank)
            # Epoch zero is an explicit reference, not an additional selection candidate.
            if epoch and (best is None or rank < tuple(best["rank"])):
                best, best_weights = entry, snapshot(model)
            print(
                f"{mode} epoch {epoch}: C3 development {current['completed']}/{current['solvable_nonterminal_states']} "
                f"optimal={current['optimal_completion_rate']:.4f} "
                f"val Z={fixed['validation']['probabilities']['optimal']['mean']:.4f} "
                f"illegal={fixed['validation']['probabilities']['illegal']['mean']:.4f}",
                flush=True,
            )
        history.append(entry)
    last = checkpoint("last_checkpoint", configuration["epochs"])
    model.load_state_dict(best_weights)
    selected = checkpoint("best_mastery_checkpoint", best["epoch"], best["rank"])
    report = {
        "objective": mode,
        "history": history,
        "best": best,
        "best_checkpoint": selected,
        "last_checkpoint": last,
        "elapsed_seconds": perf_counter() - start,
    }
    save_json(folder / "metrics.json", report)
    return report


def baseline_reproduction(candidate, old_report):
    """Compare matched soft runs at every old validation/rollout observation."""
    old = json.loads(old_report.read_text())
    by_epoch = {x["epoch"]: x for x in candidate["history"]}
    max_accuracy = max_mse = max_policy_loss = 0.0
    mismatches = []
    for prev in old["history"]:
        new = by_epoch[prev["epoch"]]
        a, b = new["fixed"]["validation"], prev["validation"]
        max_accuracy = max(
            max_accuracy, abs(a["optimal_joint_accuracy"] - b["optimal_joint_accuracy"])
        )
        max_mse = max(max_mse, abs(a["value_mse"] - b["value_mse"]))
        max_policy_loss = max(
            max_policy_loss, abs(new["optimizer"]["policy_loss"] - prev["train"]["policy_loss"])
        )
        if "development_mastery" in prev:
            for lev in LEVELS:
                for k in ("completed", "optimal_completions", "illegal_joint_actions"):
                    if new["development_mastery"][lev][k] != prev["development_mastery"][lev][k]:
                        mismatches.append([prev["epoch"], lev, k])
    return {
        "max_validation_accuracy_difference": max_accuracy,
        "max_validation_value_mse_difference": max_mse,
        "max_training_policy_loss_difference": max_policy_loss,
        "rollout_count_mismatches": mismatches,
        "old_selected_epoch": old["best_mastery"]["epoch"],
        "new_selected_epoch": candidate["best"]["epoch"],
        "history_match": not mismatches
        and max_accuracy == 0
        and max_mse < 1e-7
        and max_policy_loss < 1e-7
        and old["best_mastery"]["epoch"] == candidate["best"]["epoch"],
    }


def evaluate_frozen(report, data, evaluation):
    model, _ = load_checkpoint(report["best_checkpoint"])
    result = {}
    for level in LEVELS:
        per_split = {}
        for split in SPLITS:
            per_split[split] = {
                "metrics": probability_metrics(model, evaluation[level][split], samples=True),
                "independent": rollout(model, data[level][split]),
                "legal_joint": rollout(model, data[level][split], "joint"),
            }
        all_states = sum((data[level][split] for split in SPLITS), [])
        ind = rollout(model, all_states)
        result[level] = {
            "splits": per_split,
            "full_independent": ind,
            "full_legal_joint": rollout(model, all_states, "joint"),
            "gate": gate(ind) and ind["illegal_joint_actions"] == 0,
        }
    return result


def write_graphs(output, candidates, final):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for mode, report in candidates.items():
        h = report["history"]
        x = [e["epoch"] for e in h]
        for ax, key, title in [
            (axes[0, 0], "success_rate", "Development completion"),
            (axes[0, 1], "optimal_completion_rate", "Development optimal completion"),
        ]:
            ax.plot(x, [e["independent"][key] for e in h], label=mode)
            ax.set(title=title, ylim=(0, 1.02), xlabel="Epoch")
        for ax, key, title in [
            (axes[0, 2], "optimal", "Validation optimal mass"),
            (axes[1, 0], "illegal", "Validation illegal mass"),
            (axes[1, 1], "legal_suboptimal", "Validation legal suboptimal mass"),
        ]:
            ax.plot(
                x, [e["fixed"]["validation"]["probabilities"][key]["mean"] for e in h], label=mode
            )
            ax.set(title=title, ylim=(0, 1.02), xlabel="Epoch")
        axes[1, 2].plot(x, [e["fixed"]["validation"]["value_mse"] for e in h], label=mode)
        axes[1, 2].set(title="Validation value MSE", xlabel="Epoch")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for mode, report in candidates.items():
        h = report["history"]
        x = [e["epoch"] for e in h]
        axes[0, 0].plot(x, [e["fixed"]["validation"]["optimal_joint_loss"] for e in h], label=mode)
        axes[0, 1].plot(x, [e["fixed"]["validation"]["soft_cross_entropy"] for e in h], label=mode)
        periodic = [e for e in h if "development_mastery" in e]
        for ax, level in ((axes[1, 0], "C1"), (axes[1, 1], "C2")):
            ax.plot(
                [e["epoch"] for e in periodic],
                [e["development_mastery"][level]["optimal_completion_rate"] for e in periodic],
                label=mode,
            )
            ax.plot(
                [e["epoch"] for e in periodic],
                [e["retention_value"][level]["validation"]["value_mse"] for e in periodic],
                linestyle="--",
                label=f"{mode} value MSE",
            )
    for ax, title in zip(
        axes.flat,
        ("Unconditional optimal NLL", "Soft cross-entropy", "C1 retention", "C2 retention"),
        strict=True,
    ):
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "loss_and_retention.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    names = list(candidates)
    axes[0].bar(
        [i - 0.18 for i in range(len(names))],
        [final[m]["C3"]["full_independent"]["success_rate"] for m in names],
        width=0.36,
        label="Completion",
    )
    axes[0].bar(
        [i + 0.18 for i in range(len(names))],
        [final[m]["C3"]["full_independent"]["optimal_completion_rate"] for m in names],
        width=0.36,
        label="Optimal",
    )
    axes[0].set(
        xticks=range(len(names)),
        xticklabels=names,
        ylim=(0, 1.03),
        title="Full C3 historical universe",
    )
    axes[0].legend()
    reasons = (
        "Two agents enter the same cell",
        "Not enough source blocks for simultaneous pickups",
        "Agents swap cells in the same timestep",
    )
    bottoms = [0] * len(names)
    for reason in (*reasons, "deadline", "other incompatibility"):
        counts = []
        for m in names:
            r = final[m]["C3"]["full_independent"]
            illegal = r["illegal_joint_reasons"]
            counts.append(
                r["failures"].get("deadline", 0)
                if reason == "deadline"
                else sum(v for k, v in illegal.items() if k not in reasons)
                if reason == "other incompatibility"
                else illegal.get(reason, 0)
            )
        axes[1].bar(names, counts, bottom=bottoms, label=reason)
        bottoms = [a + b for a, b in zip(bottoms, counts, strict=True)]
    axes[1].set(title="Independent rollout failures", ylabel="States")
    axes[1].legend(fontsize=7)
    fig.savefig(output / "final_comparison.png", dpi=160)
    plt.close(fig)


def write_optimization_graphs(output, candidates, final):
    """Separate optimization measurements and value calibration from policy rollouts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for mode, report in candidates.items():
        h = [e for e in report["history"] if e["optimizer"] is not None]
        x = [e["epoch"] for e in h]
        for ax, key, title in (
            (axes[0, 0], "policy_loss", "Actual training objective (different scales)"),
            (axes[0, 1], "value_mse", "Training value MSE"),
        ):
            ax.plot(x, [e["optimizer"][key] for e in h], label=mode)
            ax.set(title=title, xlabel="Epoch")
        for ax, key, title in (
            (axes[0, 2], "policy_gradient_norm", "Policy gradient norm"),
            (axes[1, 0], "weighted_value_gradient_norm", "Value gradient norm"),
            (axes[1, 1], "total_gradient_norm", "Combined gradient norm"),
            (axes[1, 2], "shared_gradient_cosine", "Shared-trunk policy/value cosine"),
        ):
            ax.plot(x, [e["optimizer"]["gradient_diagnostics"][key] for e in h], label=mode)
            ax.set(title=title, xlabel="Epoch")
    axes[1, 2].axhline(0, color="gray", linewidth=1)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "optimizer_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, split in zip(axes, ("train", "validation", "test"), strict=True):
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Ideal")
        for mode in candidates:
            bins = final[mode]["C3"]["splits"][split]["metrics"]["value_calibration"]
            active = [b for b in bins if b["count"]]
            ax.scatter(
                [b["mean_prediction"] for b in active],
                [b["mean_expert_return"] for b in active],
                s=[12 + b["count"] ** 0.5 for b in active],
                label=mode,
            )
        ax.set(
            title=f"C3 {split}" + (" (historical)" if split == "test" else ""),
            xlabel="Mean prediction",
            ylabel="Mean exact return",
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.02),
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "value_calibration.png", dpi=160)
    plt.close(fig)


def run(dataset, prior_run, output, epochs=80):
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    prior = prior_run / "C2" / "selected_checkpoint.pt"
    plan = make_split_plan(dataset)
    if plan != json.loads((prior_run / "split_plan.json").read_text()):
        raise ValueError("Dataset/split differs from original controlled run")
    model, payload = load_checkpoint(prior)
    meta = payload["metadata"]
    if not (
        meta["level"] == "C2"
        and meta["mastery_gate_passed"]
        and meta["dataset_manifest_sha256"] == plan["dataset_manifest_sha256"]
        and meta["split_version"] == plan["split_version"]
        and payload["discount"] == DISCOUNT
    ):
        raise ValueError("Not the mastery-approved C2 checkpoint for this dataset")
    configuration = {
        "seed": SEED,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "optimizer": "Adam",
        "discount": DISCOUNT,
        "lambda_value": VALUE_WEIGHT,
        "replay_ratio": REPLAY_RATIO,
        "horizon": HORIZON,
        "threads": 1,
        "epoch_selection_interval": EVAL_EVERY,
        "start_checkpoint": str(prior),
        "start_checkpoint_sha256": digest(prior),
        "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
        "split_plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "split_version": plan["split_version"],
        "torch_version": str(torch.__version__),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "selection_criteria": "min development failure count, nonoptimal count, negative val optimal accuracy, val value MSE; matching historical selection epochs",
        "fresh_generalization": "Unavailable: all exhaustive C1-C3 groups were used in previous training, validation or reported test. Historical test is comparison only. A clean C1-C3 retraining with a reserved untouched group is required.",
    }
    save_json(output / "configuration.json", configuration)
    save_json(output / "split_plan.json", plan)
    data = {k: load_level(dataset, k, plan) for k in LEVELS}
    prepared = groups([e for k in LEVELS for e in data[k]["train"]])
    evaluation = {k: {s: groups(data[k][s]) for s in ("train", "validation")} for k in LEVELS}
    candidates = {
        mode: matched_candidate(
            mode, prior, data, prepared, evaluation, configuration, output / mode
        )
        for mode in MODES
    }
    selected = min(MODES, key=lambda m: tuple(candidates[m]["best"]["rank"]))
    # Freeze selection before any historical test evaluation.
    selection = {
        m: {
            "epoch": candidates[m]["best"]["epoch"],
            "rank": candidates[m]["best"]["rank"],
            "checkpoint": candidates[m]["best_checkpoint"],
            "sha256": digest(Path(candidates[m]["best_checkpoint"])),
        }
        for m in MODES
    }
    save_json(output / "selection.json", {"selected": selected, "candidates": selection})
    reproduction = (
        baseline_reproduction(candidates["soft"], prior_run / "C3/soft/metrics.json")
        if epochs == 80
        else None
    )
    for k in LEVELS:
        evaluation[k]["test"] = groups(data[k]["test"])
    final = {m: evaluate_frozen(candidates[m], data, evaluation) for m in MODES}
    report = {
        "configuration": configuration,
        "selection": selection,
        "selected": selected,
        "baseline_reproduction": reproduction,
        "evaluations": final,
        "historical_mastery_gate": all(final[selected][k]["gate"] for k in LEVELS),
        "fresh_generalization_confirmed": False,
        "c4_authorized": False,
        "note": "No curriculum advancement. Historical test is already known; fresh confirmation requires a clean retraining experiment.",
    }
    save_json(output / "report.json", report)
    write_graphs(output, candidates, final)
    write_optimization_graphs(output, candidates, final)
    print("Finished: ", selected, "historical gate", report["historical_mastery_gate"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    run(args.dataset, args.prior_run, args.output, args.epochs)


if __name__ == "__main__":
    main()
