"""Post-training policy-logit geometry diagnostics; no CNN parameter updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .baselines import configuration_key
from .constraints import joint_action_legal
from .imitation_v2 import (
    action_dict,
    legal_actions_for_state,
    load_level,
    make_split_plan,
    masked_log_probabilities,
    optimal_joint_probability_loss,
)
from .neural_v2 import ACTION_KINDS, collate_states, encode_state, load_checkpoint
from .training_v2 import HORIZON, save_json
from .transition import transition


def logit_geometry(logits, mask, optimal_actions, tolerance=1e-7):
    """Project away one constant-shift direction per agent, excluding masked logits."""
    logits = logits.detach().double()
    mask = mask.bool()
    active = logits[mask].clone().requires_grad_()
    target = torch.tensor(optimal_actions, dtype=torch.long)
    expected = int(mask.sum())

    def loss(x):
        full = torch.zeros_like(logits).masked_scatter(mask, x)
        return optimal_joint_probability_loss(full, mask, target)

    g = torch.autograd.functional.jacobian(loss, active)
    h = torch.autograd.functional.hessian(loss, active)
    bases = []
    offset = 0
    for row in mask:
        n = int(row.sum())
        if n > 1:
            difference = torch.eye(n, dtype=logits.dtype)[:, :-1]
            difference[-1] = -1
            q, _ = torch.linalg.qr(difference)
            full = torch.zeros(expected, n - 1, dtype=logits.dtype)
            full[offset : offset + n] = q
            bases.append(full)
        offset += n
    basis = torch.cat(bases, dim=1) if bases else torch.zeros(expected, 0, dtype=logits.dtype)
    projected_g = basis.T @ g
    projected_h = basis.T @ h @ basis
    eigenvalues = torch.linalg.eigvalsh(projected_h)
    return {
        "loss": loss(active).item(),
        "legal_logits": expected,
        "projected_dimensions": basis.shape[1],
        "projected_gradient_norm": projected_g.norm().item(),
        "minimum_eigenvalue": eigenvalues.min().item() if eigenvalues.numel() else None,
        "maximum_eigenvalue": eigenvalues.max().item() if eigenvalues.numel() else None,
        "negative_eigenvalues": int((eigenvalues < -tolerance).sum()),
        "near_zero_eigenvalues": int((eigenvalues.abs() <= tolerance).sum()),
        "eigenvalues": eigenvalues.tolist(),
        "approximately_stationary": projected_g.norm().item() <= tolerance,
        "strict_saddle_evidence": (
            projected_g.norm().item() <= tolerance and bool((eigenvalues < -tolerance).any())
        ),
        "tolerance": tolerance,
    }


def trace_failure(model, root, universe):
    """Trace a failed independent rollout, including current expert alternatives."""
    state = root.state
    seen = {}
    rows = []
    status = "deadline"
    with torch.inference_mode():
        for step in range(HORIZON):
            key = configuration_key(state)
            e = universe[key]
            legal = legal_actions_for_state(state)
            enc = collate_states([encode_state(state, HORIZON - step)])
            logits = model(enc).policy_logits[0]
            lp = masked_log_probabilities(logits, legal.mask)
            choices = tuple(lp.argmax(-1).tolist())
            action = action_dict(legal.ids, choices)
            ok, reason = joint_action_legal(state, action)
            rows.append(
                {
                    "step": step,
                    "configuration_seen_at": seen.get(key),
                    "expert_distance": e.distance,
                    "agents": [
                        {"id": a.agent_id, "position": list(a.position), "carrying": a.has_block}
                        for a in state.agents
                    ],
                    "source": list(state.source),
                    "destination": list(state.destination),
                    "obstacles": sorted(state.obstacles),
                    "proposed": [ACTION_KINDS[a] for a in choices],
                    "optimal": [[ACTION_KINDS[a] for a in j] for j in e.optimal],
                    "probabilities": lp.exp().tolist(),
                    "legal": ok,
                    "reason": reason,
                }
            )
            seen.setdefault(key, step)
            if not ok:
                status = "illegal"
                break
            state = transition(state, action)
            if state.goal_reached:
                status = "completed"
                break
    return {"state_id": root.state_id, "split": root.split, "outcome": status, "steps": rows}


def diagnose(dataset, prior_run, run):
    """Use preselected historical plus post-hoc residual development failures."""
    torch.set_num_threads(1)
    plan = make_split_plan(dataset)
    if plan != json.loads((run / "split_plan.json").read_text()):
        raise ValueError("Dataset split differs")
    historical = json.loads((prior_run / "C3/evaluation.json").read_text())
    failures = historical["evaluations"]["C3"]["splits"]
    # A fixed, development-only set of historical failure state IDs.
    wanted = []
    for split in ("train", "validation"):
        for row in failures[split]["mastery"]["failure_examples"]:
            if row["state_id"] not in wanted:
                wanted.append(row["state_id"])
            if len(wanted) == 8:
                break
        if len(wanted) == 8:
            break
    data = load_level(dataset, "C3", plan)
    examples = {
        e.state_id: e
        for split in ("train", "validation")
        for e in data[split]
        if e.state_id in wanted and e.policy_enabled and e.encoded.remaining_steps == HORIZON
    }
    if not examples:
        raise ValueError("No historical development failure examples")
    original_ids = set(examples)
    selection = json.loads((run / "selection.json").read_text())
    report = json.loads((run / "report.json").read_text())
    current = report["evaluations"]["optimal_joint"]["C3"]["splits"]
    roots_by_id = {
        e.state_id: e
        for part in data.values()
        for e in part
        if e.encoded.remaining_steps == HORIZON
    }
    new_failed = {
        f["state_id"]
        for split in ("train", "validation")
        for f in current[split]["independent"]["failure_examples"]
    }
    for identifier in sorted(new_failed):
        examples[identifier] = roots_by_id[identifier]
    snapshots = {"C2_warm_start": prior_run / "C2/selected_checkpoint.pt"}
    for mode in ("soft", "optimal_joint"):
        for epoch in (10, 40, 80):
            checkpoint = run / mode / f"epoch-{epoch:03d}.pt"
            if checkpoint.exists():
                snapshots[f"{mode}_epoch_{epoch}"] = checkpoint
        snapshots[f"{mode}_selected"] = Path(selection["candidates"][mode]["checkpoint"])
    results = {}
    for identifier, e in examples.items():
        results[identifier] = {
            "split": e.split,
            "historical_development_failure": identifier in original_ids,
            "new_development_failure": identifier in new_failed,
            "optimal_action_count": len(e.optimal),
            "uniform": logit_geometry(
                torch.zeros_like(e.legal.mask, dtype=torch.float64), e.legal.mask, e.optimal
            ),
        }
    for name, checkpoint in snapshots.items():
        model, _ = load_checkpoint(checkpoint)
        for identifier, e in examples.items():
            with torch.no_grad():
                logits = model(collate_states([e.encoded])).policy_logits[0]
            results[identifier][name] = logit_geometry(logits, e.legal.mask, e.optimal)
    model, _ = load_checkpoint(snapshots["optimal_joint_selected"])
    universe = {configuration_key(e.state): e for e in roots_by_id.values()}
    traces = [
        trace_failure(model, roots_by_id[f["state_id"]], universe)
        for part in current.values()
        for f in part["independent"]["failure_examples"]
    ]
    return {
        "failure_traces": traces,
        "note": "Approximate stationary requires small projected gradient; negative eigenvalues alone do not identify stationary saddles. Near-zero curvature does not prove a minimum. Only legal logits, with constant-softmax shifts projected out.",
        "snapshots": {k: str(v) for k, v in snapshots.items()},
        "states": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    save_json(args.output, diagnose(args.dataset, args.prior_run, args.run))


if __name__ == "__main__":
    main()
