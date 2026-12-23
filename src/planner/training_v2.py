"""Milestone 5: expert-only supervised curriculum training with strict mastery gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch

from .baselines import configuration_key
from .constraints import joint_action_legal
from .curriculum import SPLITS
from .imitation_v2 import (
    ExpertExample,
    SupervisedBatch,
    action_dict,
    argmax_joint,
    joint_log_scores,
    load_level,
    make_split_plan,
    masked_log_probabilities,
    pack_examples,
    supervised_losses,
)
from .neural_v2 import (
    ACTION_INDEX,
    FEATURE_SCALES,
    FEATURES,
    AgentPolicyValueCNN,
    collate_states,
    save_checkpoint,
)
from .transition import transition

MODES = ("hard", "soft", "joint")
HORIZON = 16
OPTIMAL_THRESHOLD = 0.95
LEVEL_ORDER = tuple(f"C{i}" for i in range(1, 8))


def rate(n, d):
    return n / d if d else None


def shape_key(e: ExpertExample):
    return (e.state.grid_size, len(e.legal.ids))


def groups(examples: Sequence[ExpertExample]):
    grouped = defaultdict(list)
    for e in examples:
        grouped[shape_key(e)].append(e)
    return {key: pack_examples(items) for key, items in grouped.items()}


def slice_batch(batch: SupervisedBatch, indices: Sequence[int]) -> SupervisedBatch:
    ix = torch.tensor(indices, dtype=torch.long)
    e = batch.encoded
    encoded = replace(
        e,
        policy_grids=e.policy_grids[ix],
        global_grids=e.global_grids[ix],
        features=e.features[ix],
        positions=e.positions[ix],
        goal_reached=e.goal_reached[ix],
        remaining_steps=e.remaining_steps[ix],
        agent_ids=tuple(e.agent_ids[i] for i in indices),
    )
    return replace(
        batch,
        encoded=encoded,
        mask=batch.mask[ix],
        policy_enabled=batch.policy_enabled[ix],
        value_enabled=batch.value_enabled[ix],
        values=batch.values[ix],
        selected=batch.selected[ix],
        soft=batch.soft[ix],
        legal_joint=batch.legal_joint[ix],
        legal_joint_enabled=batch.legal_joint_enabled[ix],
        joint_targets=batch.joint_targets[ix],
        examples=tuple(batch.examples[i] for i in indices),
    )


def batches(prepared, batch_size):
    for batch in prepared.values():
        for start in range(0, len(batch.examples), batch_size):
            yield slice_batch(batch, range(start, min(start + batch_size, len(batch.examples))))


def training_schedule(
    prepared, current: str, batch_size: int, rng: random.Random, replay_ratio: float
):
    current_rows = []
    previous = defaultdict(list)
    for key, batch in prepared.items():
        for i, example in enumerate(batch.examples):
            if example.level == current:
                current_rows.append((key, i))
            else:
                previous[example.level].append((key, i))
    selected = list(current_rows)
    replay_count = round(len(current_rows) * replay_ratio / (1 - replay_ratio)) if previous else 0
    for i, level in enumerate(sorted(previous)):
        count = replay_count // len(previous) + int(i < replay_count % len(previous))
        population = previous[level]
        selected.extend(
            rng.sample(population, count)
            if count <= len(population)
            else rng.choices(population, k=count)
        )
    shape_rows = defaultdict(list)
    rng.shuffle(selected)
    for key, i in selected:
        shape_rows[key].append(i)
    schedule = [
        (key, indices[start : start + batch_size])
        for key, indices in shape_rows.items()
        for start in range(0, len(indices), batch_size)
    ]
    rng.shuffle(schedule)
    return schedule, len(current_rows), replay_count


def decision_metrics(model, prepared, batch_size, mode="hard", lambda_value=1.0):
    counts = Counter()
    sums = Counter()
    slices = defaultdict(Counter)
    model.eval()
    with torch.inference_mode():
        for batch in batches(prepared, batch_size):
            output = model(batch.encoded)
            _, p, v, np, nv = supervised_losses(output, batch, mode, lambda_value)
            sums["policy"] += p.item() * np
            sums["value"] += v.item() * nv
            counts["policy_records"] += np
            counts["value_records"] += nv
            counts["records"] += len(batch.examples)
            if not np:
                continue
            enabled = batch.policy_enabled
            lp = masked_log_probabilities(output.policy_logits[enabled], batch.mask[enabled])
            independent = lp.argmax(-1)
            optimal_support = batch.soft[enabled] > 0
            individual_optimal = optimal_support.gather(-1, independent[..., None]).squeeze(-1)
            selected_correct = independent == batch.selected[enabled]
            legal = batch.legal_joint[enabled]
            matches = (legal == independent[:, None, :]).all(-1) & batch.legal_joint_enabled[
                enabled
            ]
            optimal = batch.joint_targets[enabled] > 0
            independent_legal = matches.any(-1)
            independent_optimal = (matches & optimal).any(-1)
            scores = joint_log_scores(lp, legal).masked_fill(
                ~batch.legal_joint_enabled[enabled], -torch.inf
            )
            joint_optimal = optimal.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            counts["agent_decisions"] += independent.numel()
            counts["selected_correct"] += int(selected_correct.sum())
            counts["individual_optimal"] += int(individual_optimal.sum())
            counts["legal_joint"] += int(independent_legal.sum())
            counts["optimal_joint"] += int(independent_optimal.sum())
            counts["joint_decoder_optimal"] += int(joint_optimal.sum())
            for kind in ("PICKUP", "DROP", "WAIT"):
                idx = ACTION_INDEX[kind]
                eligible = batch.mask[enabled, :, idx]
                marginal = batch.soft[enabled, :, idx]
                required = eligible & (marginal > 0.999999)
                suboptimal = eligible & (marginal == 0)
                available = eligible & (marginal > 0)
                chose = independent == idx
                c = slices[kind]
                c["eligible"] += int(eligible.sum())
                c["eligible_agent_optimal"] += int((eligible & individual_optimal).sum())
                c["optimal_available"] += int(available.sum())
                c["optimal_available_chosen"] += int((available & chose).sum())
                c["required"] += int(required.sum())
                c["required_chosen"] += int((required & chose).sum())
                c["suboptimal_eligible"] += int(suboptimal.sum())
                c["suboptimal_chosen"] += int((suboptimal & chose).sum())
            active_examples = [e for e in batch.examples if e.policy_enabled]
            competition = torch.tensor(
                [
                    int(e.legal.mask[:, ACTION_INDEX["PICKUP"]].sum())
                    > sum(block.status == "SOURCE" for block in e.state.blocks)
                    for e in active_examples
                ],
                dtype=torch.bool,
            )
            congested = torch.tensor(
                [
                    any(
                        abs(a.position[0] - b.position[0]) + abs(a.position[1] - b.position[1]) == 1
                        for i, a in enumerate(e.state.agents)
                        for b in e.state.agents[i + 1 :]
                    )
                    for e in active_examples
                ],
                dtype=torch.bool,
            )
            for name, subset in (("competition", competition), ("congestion", congested)):
                c = slices[name]
                c["records"] += int(subset.sum())
                c["legal_joint"] += int((subset & independent_legal).sum())
                c["optimal_joint"] += int((subset & independent_optimal).sum())
                c["joint_decoder_optimal"] += int((subset & joint_optimal).sum())
    interactions = {}
    for kind, c in slices.items():
        if kind in ("PICKUP", "DROP", "WAIT"):
            interactions[kind] = {
                **dict(c),
                "eligible_accuracy": rate(c["eligible_agent_optimal"], c["eligible"]),
                "required_recall": rate(c["required_chosen"], c["required"]),
                "suboptimal_choice_rate": rate(c["suboptimal_chosen"], c["suboptimal_eligible"]),
            }
        else:
            interactions[kind] = {**dict(c), "optimal_rate": rate(c["optimal_joint"], c["records"])}
    return {
        **dict(counts),
        "policy_loss": rate(sums["policy"], counts["policy_records"]),
        "value_mse": rate(sums["value"], counts["value_records"]),
        "individual_selected_accuracy": rate(counts["selected_correct"], counts["agent_decisions"]),
        "individual_optimal_accuracy": rate(
            counts["individual_optimal"], counts["agent_decisions"]
        ),
        "legal_joint_rate": rate(counts["legal_joint"], counts["policy_records"]),
        "optimal_joint_accuracy": rate(counts["optimal_joint"], counts["policy_records"]),
        "joint_decoder_optimal_accuracy": rate(
            counts["joint_decoder_optimal"], counts["policy_records"]
        ),
        "interactions": interactions,
    }


def balanced_diagnostic_metrics(model, examples, batch_size=256, seed=19):
    """Equal-count diagnostic strata, independent of fitting and checkpoint ranking.

    Use only H=16 policy records. Balance required interactions against legal
    but never optimal interactions; competition/congestion against their
    complements. Keep the full unweighted metrics separately.
    """
    strata = defaultdict(lambda: {0: [], 1: []})
    prepared = groups(
        [e for e in examples if e.policy_enabled and e.encoded.remaining_steps == HORIZON]
    )
    model.eval()
    with torch.inference_mode():
        for batch in batches(prepared, batch_size):
            lp = masked_log_probabilities(model(batch.encoded).policy_logits, batch.mask)
            choices = lp.argmax(-1)
            for i, e in enumerate(batch.examples):
                action = tuple(choices[i].tolist())
                for j, chosen in enumerate(action):
                    for name in ("PICKUP", "DROP", "WAIT"):
                        idx = ACTION_INDEX[name]
                        if not e.legal.mask[j, idx]:
                            continue
                        optimal_count = sum(opt[j] == idx for opt in e.optimal)
                        if optimal_count not in (0, len(e.optimal)):
                            continue
                        required = int(optimal_count > 0)
                        correct = (chosen == idx) == bool(required)
                        strata[name][required].append((f"{e.record_id}:{j}", correct))
                competition = int(e.legal.mask[:, ACTION_INDEX["PICKUP"]].sum()) > sum(
                    block.status == "SOURCE" for block in e.state.blocks
                )
                congested = any(
                    abs(a.position[0] - b.position[0]) + abs(a.position[1] - b.position[1]) == 1
                    for j, a in enumerate(e.state.agents)
                    for b in e.state.agents[j + 1 :]
                )
                for name, condition in (("competition", competition), ("congestion", congested)):
                    strata[name][int(condition)].append((e.record_id, action in e.optimal))
    result = {}
    for name, sides in strata.items():
        n = min(len(sides[0]), len(sides[1]))
        chosen = {}
        for side, population in sides.items():
            ordered = sorted(
                population, key=lambda row: hashlib.sha256(f"{seed}:{row[0]}".encode()).digest()
            )
            chosen[side] = sum(correct for _, correct in ordered[:n])
        result[name] = {
            "negative_population": len(sides[0]),
            "positive_population": len(sides[1]),
            "examples_per_stratum": n,
            "negative_accuracy": rate(chosen[0], n),
            "positive_accuracy": rate(chosen[1], n),
            "balanced_accuracy": rate(chosen[0] + chosen[1], 2 * n),
        }
    return result


def rollout_batch(examples, remaining):
    """Reuse static encoded inputs; only the normalized time feature changes."""
    batch = collate_states([e.encoded for e in examples])
    time_index = FEATURES.index("remaining_steps")
    batch.features[:, time_index] = remaining / FEATURE_SCALES[time_index]
    batch.remaining_steps.fill_(remaining)
    return batch


def mastery_metrics(
    model,
    examples: Sequence[ExpertExample],
    decoder="independent",
    batch_size=256,
    *,
    horizon=HORIZON,
    equivalence_key=None,
):
    """Run from every known-solvable unfinished state at a fixed horizon, not a teacher rollout.

    Deduplicate neural inference per configuration and remaining budget; each
    selected legal transition still goes through the authoritative transition.
    An optional externally certified transition-equivalence key allows identical
    rollouts to be computed once and counted with physical-state multiplicity.
    """
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Rollout horizon must be a positive integer")
    by_key = {}
    roots = {}
    weights = Counter()
    physical_roots = set()
    terminal = set()
    identity = equivalence_key or configuration_key
    for e in examples:
        key = identity(e.state)
        by_key.setdefault(key, e)
        if e.encoded.remaining_steps != horizon or e.status != "SOLVED_OPTIMAL":
            continue
        physical = configuration_key(e.state) if equivalence_key else key
        if e.state.goal_reached:
            terminal.add(physical)
        elif e.distance <= horizon and physical not in physical_roots:
            physical_roots.add(physical)
            roots.setdefault(key, e)
            weights[key] += 1
    active = {root: root for root in roots}
    completed = {}
    failures = {}
    illegal_reasons = Counter()
    first_optimal = 0
    attempted = invalid = 0
    model.eval()
    with torch.inference_mode():
        for step in range(horizon):
            if not active:
                break
            # Group unique states to avoid evaluating identical continuations repeatedly.
            current = defaultdict(list)
            for key in dict.fromkeys(active.values()):
                current[shape_key(by_key[key])].append(key)
            choices = {}
            rejected = {}
            for keys in current.values():
                for start in range(0, len(keys), batch_size):
                    subset = keys[start : start + batch_size]
                    chunk = [by_key[key] for key in subset]
                    enc = rollout_batch(chunk, horizon - step)
                    mask = torch.stack([e.legal.mask for e in chunk])
                    lp = masked_log_probabilities(model(enc).policy_logits, mask)
                    if decoder == "independent":
                        decisions = [tuple(a) for a in lp.argmax(-1).tolist()]
                    else:
                        decisions = [
                            argmax_joint(p, e.legal, decoder)
                            for p, e in zip(lp, chunk, strict=True)
                        ]
                    for key, e, decision in zip(subset, chunk, decisions, strict=True):
                        if decision not in e.legal.tuples:
                            choices[key] = (decision, None, False)
                            allowed, reason = joint_action_legal(
                                e.state, action_dict(e.legal.ids, decision)
                            )
                            if allowed:
                                raise AssertionError(
                                    "Legal-action enumeration omitted a legal tuple"
                                )
                            rejected[key] = reason
                        else:
                            successor = transition(e.state, action_dict(e.legal.ids, decision))
                            child = identity(successor)
                            choices[key] = (decision, child, successor.goal_reached)
            next_active = {}
            for root, key in active.items():
                decision, child, goal = choices[key]
                weight = weights[root]
                attempted += weight
                if step == 0:
                    first_optimal += weight * int(decision in roots[root].optimal)
                if child is None:
                    invalid += weight
                    illegal_reasons[rejected[key]] += weight
                    failures[root] = "illegal_independent_joint"
                elif goal:
                    completed[root] = step + 1
                elif child not in by_key:
                    raise ValueError("Exhaustive rollout left its state universe")
                else:
                    next_active[root] = child
            active = next_active
        failures.update({root: "deadline" for root in active})
    root_count = sum(weights.values())
    completed_count = sum(weights[root] for root in completed)
    optimal_count = sum(
        weights[root] for root, steps in completed.items() if steps == roots[root].distance
    )
    excess = {root: steps - roots[root].distance for root, steps in completed.items()}
    if any(x < 0 for x in excess.values()):
        raise AssertionError("Policy beat exact optimal expert")
    failure_counts = Counter()
    for root, reason in failures.items():
        failure_counts[reason] += weights[root]
    return {
        "decoder": decoder,
        "horizon": horizon,
        "solvable_nonterminal_states": root_count,
        "already_terminal_states": len(terminal),
        "completed": completed_count,
        "optimal_completions": optimal_count,
        "success_rate": rate(completed_count, root_count),
        "optimal_completion_rate": rate(optimal_count, root_count),
        "first_optimal_rate": rate(first_optimal, root_count),
        "mean_successful_steps": rate(
            sum(weights[r] * s for r, s in completed.items()), completed_count
        ),
        "mean_excess_successful_steps": rate(
            sum(weights[r] * s for r, s in excess.items()), completed_count
        ),
        "attempted_joint_actions": attempted,
        "illegal_joint_actions": invalid,
        "illegal_joint_reasons": dict(illegal_reasons),
        "failures": dict(failure_counts),
        "failure_examples": [
            {
                "state_id": roots[root].state_id,
                "reason": reason,
                "optimal_steps": roots[root].distance,
                **({"equivalent_physical_states": weights[root]} if equivalence_key else {}),
            }
            for root, reason in list(failures.items())[:25]
        ],
    }


def gate(result):
    return (
        bool(result["solvable_nonterminal_states"])
        and result["success_rate"] == 1.0
        and result["optimal_completion_rate"] >= OPTIMAL_THRESHOLD
    )


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def train_one_epoch(
    model,
    optimizer,
    prepared,
    level,
    batch_size,
    rng,
    replay_ratio,
    mode,
    lambda_value,
    *,
    collect_gradients=False,
):
    model.train()
    schedule, count, replay = training_schedule(prepared, level, batch_size, rng, replay_ratio)
    ps = vs = 0.0
    np = nv = updates = 0
    norms = Counter()
    norm_counts = Counter()
    parameters = tuple(model.parameters())
    shared_count = len(tuple(model.convolutions.parameters())) if collect_gradients else 0

    def norm_squared(grads):
        return sum(float(g.detach().square().sum()) for g in grads if g is not None)

    for key, ix in schedule:
        batch = slice_batch(prepared[key], ix)
        opt = model(batch.encoded)
        loss, p, v, n_policy, n_value = supervised_losses(opt, batch, mode, lambda_value)
        if not (n_policy or n_value):
            continue
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite supervised loss")
        optimizer.zero_grad(set_to_none=True)
        if collect_gradients:
            pg = torch.autograd.grad(p, parameters, retain_graph=True, allow_unused=True)
            vg = torch.autograd.grad(
                lambda_value * v, parameters, retain_graph=True, allow_unused=True
            )
            for name, grad in (("policy_gradient_norm", pg), ("weighted_value_gradient_norm", vg)):
                norms[name] += norm_squared(grad) ** 0.5
                norm_counts[name] += 1
            p_shared, v_shared = pg[:shared_count], vg[:shared_count]
            denominator = (norm_squared(p_shared) * norm_squared(v_shared)) ** 0.5
            if denominator:
                dot = sum(
                    float((a.detach() * b.detach()).sum())
                    for a, b in zip(p_shared, v_shared, strict=True)
                    if a is not None and b is not None
                )
                norms["shared_gradient_cosine"] += dot / denominator
                norm_counts["shared_gradient_cosine"] += 1
            del pg, vg, p_shared, v_shared
        loss.backward()
        if collect_gradients:
            norms["total_gradient_norm"] += norm_squared(tuple(p.grad for p in parameters)) ** 0.5
            norm_counts["total_gradient_norm"] += 1
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite gradient")
        optimizer.step()
        ps += p.item() * n_policy
        vs += v.item() * n_value
        np += n_policy
        nv += n_value
        updates += 1
    return {
        "policy_loss": rate(ps, np),
        "value_mse": rate(vs, nv),
        "updates": updates,
        "current_examples": count,
        "replay_examples": replay,
        **(
            {
                "gradient_diagnostics": {
                    name: rate(norms[name], norm_counts[name])
                    for name in (
                        "policy_gradient_norm",
                        "weighted_value_gradient_norm",
                        "total_gradient_norm",
                        "shared_gradient_cosine",
                    )
                },
                "gradient_observation_counts": dict(norm_counts),
            }
            if collect_gradients
            else {}
        ),
    }


def tiny_overfit(examples, seed):
    """Separate fresh model, real expert examples; no weights carried into curriculum."""
    selected = {}
    for e in examples:
        if e.encoded.remaining_steps != HORIZON:
            continue
        kind = ("policy", e.selected) if e.policy_enabled else ("value", e.value_target)
        selected.setdefault(kind, e)
    # Fixed-horizon policy labels, goal and proven-unsolvable values. Deadline
    # supervision is tested separately and included in the full training set.
    items = list(selected.values())
    batch = pack_examples(items)
    torch.manual_seed(seed)
    model = AgentPolicyValueCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    prepared = groups(items)
    before = decision_metrics(model, prepared, 64)
    steps = 0
    for steps in range(1, 1001):
        model.train()
        output = model(batch.encoded)
        loss, *_ = supervised_losses(output, batch, "hard", 1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if steps % 20 == 0:
            after = decision_metrics(model, prepared, 64)
            if after["individual_selected_accuracy"] == 1 and after["value_mse"] < 0.005:
                break
    after = decision_metrics(model, prepared, 64)
    return {
        "examples": len(items),
        "updates": steps,
        "before": before,
        "after": after,
        "passed": after["individual_selected_accuracy"] == 1 and after["value_mse"] < 0.005,
    }


def candidate_rank(validation, mastery):
    # Check retainment and improvement on train/validation only; no test result enters rank.
    failed = sum(r["solvable_nonterminal_states"] - r["completed"] for r in mastery.values())
    nonoptimal = sum(
        r["solvable_nonterminal_states"] - r["optimal_completions"] for r in mastery.values()
    )
    return (
        failed,
        nonoptimal,
        -(validation["optimal_joint_accuracy"] or 0),
        validation["value_mse"],
    )


def train_mode(
    initial_weights, level, mode, data_by_level, prepared, validation_prepared, args, plan, folder
):
    torch.manual_seed(args.seed)
    model = AgentPolicyValueCNN()
    model.load_state_dict(initial_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = random.Random(args.seed)
    history = []
    initial_val = decision_metrics(
        model, validation_prepared[level], args.batch_size, mode, args.lambda_value
    )
    best_val = None
    best_mastery = None
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model,
            optimizer,
            prepared,
            level,
            args.batch_size,
            rng,
            args.replay_ratio,
            mode,
            args.lambda_value,
        )
        val = decision_metrics(
            model, validation_prepared[level], args.batch_size, mode, args.lambda_value
        )
        entry = {"epoch": epoch, "train": loss, "validation": val}
        val_rank = (-(val["optimal_joint_accuracy"] or 0), val["value_mse"], val["policy_loss"])
        if best_val is None or val_rank < best_val["rank"]:
            best_val = {
                "rank": val_rank,
                "epoch": epoch,
                "validation": val,
                "weights": snapshot(model),
            }
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            # Use non-test partitions for model selection. C1-C4 are exhaustive.
            mastery = {
                name: mastery_metrics(
                    model, data["train"] + data["validation"], batch_size=args.batch_size
                )
                for name, data in data_by_level.items()
            }
            rank = candidate_rank(val, mastery)
            entry["development_mastery"] = mastery
            if best_mastery is None or rank < best_mastery["rank"]:
                best_mastery = {
                    "rank": rank,
                    "epoch": epoch,
                    "validation": val,
                    "development_mastery": mastery,
                    "weights": snapshot(model),
                }
            now = mastery[level]
            print(
                f"{level} {mode} epoch {epoch}/{args.epochs}: val policy {val['optimal_joint_accuracy']:.3f}, "
                f"MSE {val['value_mse']:.5f}; development completion {now['success_rate']:.3f}, "
                f"optimal {now['optimal_completion_rate']:.3f}",
                flush=True,
            )
        history.append(entry)
    last = {
        "epoch": args.epochs,
        "validation": history[-1]["validation"],
        "weights": snapshot(model),
    }
    folder.mkdir()
    for name, result in (
        ("last_checkpoint", last),
        ("best_validation_checkpoint", best_val),
        ("best_mastery_checkpoint", best_mastery),
    ):
        model.load_state_dict(result["weights"])
        metadata = {
            "training_status": "supervised_expert_imitation",
            "level": level,
            "mode": mode,
            "selection": name,
            "epoch": result["epoch"],
            "training_seed": args.seed,
            "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
            "split_version": plan["split_version"],
            "split_plan_sha256": hashlib.sha256(
                json.dumps(plan, sort_keys=True).encode()
            ).hexdigest(),
            "optimizer": {
                "name": "Adam",
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
            },
            "lambda_value": args.lambda_value,
            "replay_ratio": args.replay_ratio,
            "validation": result["validation"],
        }
        if "development_mastery" in result:
            metadata["development_mastery"] = result["development_mastery"]
        save_checkpoint(folder / f"{name}.pt", model, metadata=metadata)
    report = {
        "initial_validation": initial_val,
        "history": history,
        "best_validation": {k: v for k, v in best_val.items() if k != "weights"},
        "best_mastery": {k: v for k, v in best_mastery.items() if k != "weights"},
        "elapsed_seconds": perf_counter() - start,
    }
    save_json(folder / "metrics.json", report)
    return report, best_mastery["weights"]


def run(args):
    if args.levels != list(LEVEL_ORDER[: len(args.levels)]) or any(
        level not in LEVEL_ORDER[:4] for level in args.levels
    ):
        raise ValueError(
            "This exhaustive mastery run must be a prefix of C1..C4; 3x3 pilots are not mastery suites"
        )
    if min(args.epochs, args.batch_size, args.eval_every, args.threads) < 1:
        raise ValueError("Epochs, batch size, evaluation interval and threads must be positive")
    if (
        not isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not 0 <= args.replay_ratio < 1
        or not isfinite(args.lambda_value)
        or args.lambda_value < 0
    ):
        raise ValueError("Invalid optimizer/replay/loss parameters")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    plan = make_split_plan(args.dataset)
    save_json(args.output / "split_plan.json", plan)
    print("Split corrections:", plan["changes"], flush=True)
    data_by_level = {}
    validation_prepared = {}
    data_by_level["C1"] = load_level(args.dataset, "C1", plan)
    tiny = tiny_overfit(data_by_level["C1"]["train"], args.seed)
    save_json(args.output / "tiny_overfit.json", tiny)
    print("Tiny overfit:", tiny["passed"], "updates", tiny["updates"], flush=True)
    if not tiny["passed"]:
        raise RuntimeError("Tiny expert dataset did not overfit; curriculum prohibited")
    torch.manual_seed(args.seed)
    initial = snapshot(AgentPolicyValueCNN())
    results = {}
    advanced = []
    selected_mode = "hard"
    for level in args.levels:
        if level not in data_by_level:
            data_by_level[level] = load_level(args.dataset, level, plan)
        validation_prepared[level] = groups(data_by_level[level]["validation"])
        prepared = groups([e for data in data_by_level.values() for e in data["train"]])
        level_folder = args.output / level
        level_folder.mkdir()
        modes = MODES if args.compare and (level == "C1" or level == "C3") else ("hard",)
        if level != "C1" and len(modes) == 1:
            modes = (selected_mode,)
        candidates = {}
        weights = {}
        for mode in modes:
            candidates[mode], weights[mode] = train_mode(
                initial,
                level,
                mode,
                data_by_level,
                prepared,
                validation_prepared,
                args,
                plan,
                level_folder / mode,
            )
        # Choose the mode and checkpoint BEFORE reading held-out metrics.
        selected_mode = min(modes, key=lambda m: tuple(candidates[m]["best_mastery"]["rank"]))
        selected_report = candidates[selected_mode]
        model = AgentPolicyValueCNN()
        model.load_state_dict(weights[selected_mode])
        all_reports = {}
        passes = True
        for name, data in data_by_level.items():
            per_split = {}
            for split in SPLITS:
                prep = groups(data[split]) if split != "validation" else validation_prepared[name]
                per_split[split] = {
                    "decisions": decision_metrics(
                        model, prep, args.batch_size, selected_mode, args.lambda_value
                    ),
                    "mastery": mastery_metrics(model, data[split], batch_size=args.batch_size),
                    "balanced_diagnostics": balanced_diagnostic_metrics(
                        model, data[split], args.batch_size, args.seed
                    ),
                }
            entire = sum((data[s] for s in SPLITS), [])
            independent = mastery_metrics(model, entire, batch_size=args.batch_size)
            joint = mastery_metrics(model, entire, decoder="joint", batch_size=args.batch_size)
            passed = gate(independent)
            passes &= passed
            all_reports[name] = {
                "splits": per_split,
                "full_independent_mastery": independent,
                "full_legal_joint_mastery": joint,
                "passed": passed,
            }
        checkpoint = level_folder / "selected_checkpoint.pt"
        save_checkpoint(
            checkpoint,
            model,
            metadata={
                "training_status": "supervised_expert_imitation",
                "level": level,
                "mode": selected_mode,
                "epoch": selected_report["best_mastery"]["epoch"],
                "training_seed": args.seed,
                "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
                "split_version": plan["split_version"],
                "optimizer": {
                    "name": "Adam",
                    "learning_rate": args.learning_rate,
                    "batch_size": args.batch_size,
                },
                "lambda_value": args.lambda_value,
                "replay_ratio": args.replay_ratio,
                "validation": selected_report["best_mastery"]["validation"],
                "mastery_gate_passed": passes,
                "selection": "development mastery then validation, no test",
            },
        )
        report = {
            "level": level,
            "selected_mode": selected_mode,
            "selected_checkpoint": str(checkpoint),
            "comparison": {
                m: {"best_mastery": r["best_mastery"], "best_validation": r["best_validation"]}
                for m, r in candidates.items()
            },
            "evaluations": all_reports,
            "promotion_gate_passed": passes,
        }
        save_json(level_folder / "evaluation.json", report)
        results[level] = report
        full = all_reports[level]["full_independent_mastery"]
        print(
            f"{level} selected {selected_mode}: all-state mastery {full['completed']}/{full['solvable_nonterminal_states']}; "
            f"optimal {full['optimal_completions']}; advance={passes}",
            flush=True,
        )
        if not passes:
            break
        advanced.append(level)
        initial = snapshot(model)
    report = {
        "status": "completed_requested_levels"
        if len(advanced) == len(args.levels)
        else "stopped_at_failed_mastery_gate",
        "completed_levels": advanced,
        "requested_levels": args.levels,
        "levels": results,
        "gate": {
            "horizon": HORIZON,
            "success_rate": 1.0,
            "optimal_completion_rate": OPTIMAL_THRESHOLD,
            "decoder": "independent",
            "retain_all_previous": True,
        },
        "training_seed": args.seed,
        "tiny_overfit_passed": tiny["passed"],
        "held_out_policy_note": "test used only after candidate selection; full-universe test is a promotion gate, not tuning input",
    }
    save_json(args.output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", nargs="+", default=["C1", "C2", "C3", "C4"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--lambda-value", type=float, default=1.0)
    parser.add_argument("--replay-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--compare", action="store_true", help="Compare hard, soft, joint at C1 and C3"
    )
    args = parser.parse_args(argv)
    report = run(args)
    print("Finished:", report["status"], report["completed_levels"], flush=True)


if __name__ == "__main__":
    main()
