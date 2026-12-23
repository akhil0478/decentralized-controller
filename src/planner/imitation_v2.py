"""V2 masked expert-supervision primitives and pre-training split planning."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .actions import Action
from .baselines import configuration_key
from .curriculum import LEVELS, SPLITS, Layout
from .expert_dataset import DISCOUNT, SCHEMA_VERSION, decode_action, decode_state, digest, iter_rows
from .neural_v2 import (
    ACTION_INDEX,
    ACTION_KINDS,
    EncodedBatch,
    EncodedState,
    collate_states,
    encode_state,
)
from .search import legal_joint_actions
from .state import WorldState


@dataclass(frozen=True)
class LegalActions:
    ids: tuple[int, ...]
    tuples: tuple[tuple[int, ...], ...]
    mask: Tensor


def legal_actions_for_state(state: WorldState) -> LegalActions:
    """Marginal support of *complete* legal joint actions, not sequential commitments."""
    ids = tuple(sorted(a.agent_id for a in state.agents))
    tuples = tuple(
        tuple(ACTION_INDEX[action[i].kind] for i in ids) for action in legal_joint_actions(state)
    )
    if not tuples:
        raise AssertionError("Even an all-WAIT action must be legal")
    mask = torch.zeros((len(ids), len(ACTION_KINDS)), dtype=torch.bool)
    for actions in tuples:
        for i, action in enumerate(actions):
            mask[i, action] = True
    return LegalActions(ids, tuples, mask)


def masked_logits(logits: Tensor, legal_mask: Tensor) -> Tensor:
    """Leave every legal logit unchanged; replace illegal logits with -infinity."""
    if (
        logits.ndim < 1
        or not logits.is_floating_point()
        or logits.device != legal_mask.device
        or logits.shape != legal_mask.shape
        or legal_mask.dtype != torch.bool
        or logits.shape[-1] != len(ACTION_KINDS)
        or not legal_mask.any(dim=-1).all()
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Invalid logits or legal action mask")
    return logits.masked_fill(~legal_mask, -torch.inf)


def masked_log_probabilities(logits: Tensor, legal_mask: Tensor) -> Tensor:
    return F.log_softmax(masked_logits(logits, legal_mask), dim=-1)


@dataclass(frozen=True)
class ExpertExample:
    record_id: str
    state_id: str
    level: str
    split: str
    group: str
    state: WorldState
    encoded: EncodedState
    legal: LegalActions
    policy_enabled: bool
    value_target: float | None
    selected: tuple[int, ...] | None
    optimal: tuple[tuple[int, ...], ...]
    complete: bool
    distance: int | None
    status: str


def example_from_record(record: dict, split: str, cache: dict | None = None) -> ExpertExample:
    """Validate record targets and map teacher actions to stable sorted-agent rows."""
    cache = {} if cache is None else cache
    if record["schema_version"] != SCHEMA_VERSION or split not in SPLITS:
        raise ValueError("Unsupported record schema/split")
    sid = record["state_id"]
    if sid not in cache:
        state = decode_state(record)
        cache[sid] = (state, legal_actions_for_state(state))
    state, legal = cache[sid]
    if legal.ids != tuple(record["agent_ids"]):
        raise ValueError("Record order differs from legal mask order")
    remaining = record["remaining_time"]
    status = record["teacher_status"]
    distance = record["optimal_remaining_steps"]
    enabled = record["policy_target_enabled"]
    value_enabled = record["value_target_enabled"]
    value = record["value_target"]
    if type(enabled) is not bool or type(value_enabled) is not bool:
        raise ValueError("Target flags must be booleans")
    if status not in ("SOLVED_OPTIMAL", "PROVEN_UNSOLVABLE", "BUDGET_EXCEEDED"):
        raise ValueError("Unknown expert status")
    if status == "SOLVED_OPTIMAL":
        if type(distance) is not int or distance < 0 or (distance == 0) != state.goal_reached:
            raise ValueError("Invalid solved distance")
        expected = DISCOUNT**distance if distance <= remaining else 0.0
        expected_policy = 0 < distance <= remaining
    elif status == "PROVEN_UNSOLVABLE":
        if state.goal_reached or distance is not None:
            raise ValueError("Invalid unsolvable record")
        expected, expected_policy = 0.0, False
    else:
        if state.goal_reached or distance is not None:
            raise ValueError("Invalid unknown record")
        expected, expected_policy = None, False
    if enabled != expected_policy or value_enabled != (expected is not None):
        raise ValueError("Inconsistent supervision flags")
    if expected is None:
        if value is not None:
            raise ValueError("Budget-exceeded state has an invented value")
    elif (
        type(value) not in (int, float)
        or not isfinite(value)
        or not isclose(value, expected, abs_tol=1e-8)
    ):
        raise ValueError("Incorrect expert value target")

    def indices(raw):
        actions = decode_action(raw)
        if set(actions) != set(legal.ids):
            raise ValueError("Expert action has wrong agents")
        result = tuple(ACTION_INDEX[actions[i].kind] for i in legal.ids)
        if result not in legal.tuples:
            raise ValueError("Expert action is not a legal joint action")
        return result

    optimal = tuple(indices(a) for a in record["optimal_joint_actions"])
    if len(set(optimal)) != len(optimal):
        raise ValueError("Duplicate optimal joint actions")
    chosen = record["selected_expert_joint_action"]
    selected = indices(chosen) if chosen is not None else None
    if enabled and (selected is None or selected not in optimal):
        raise ValueError("Enabled policy needs a verified optimal joint action")
    if not enabled and selected is not None:
        raise ValueError("Disabled policy has a selected expert action")
    if (status != "SOLVED_OPTIMAL" or distance == 0) and optimal:
        raise ValueError("Unsolvable, budget-exceeded or terminal state has optimal actions")
    return ExpertExample(
        record["record_id"],
        sid,
        record["curriculum_level"],
        split,
        record["layout_group_id"],
        state,
        encode_state(state, remaining),
        legal,
        enabled,
        value,
        selected,
        optimal,
        bool(record["complete_optimal_action_set"]),
        distance,
        status,
    )


def make_split_plan(dataset: Path) -> dict:
    """Inspect coverage BEFORE training; repair a policy-empty held-out group assignment.

    Original files and their labels are immutable. A single mapping is shared
    across all 2x2 levels, preserving complete dihedral groups.
    """
    manifest_file = dataset / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    if manifest["schema_version"] != SCHEMA_VERSION or manifest["discount"] != DISCOUNT:
        raise ValueError("Unsupported dataset schema or discount")
    for name, info in manifest["files"].items():
        path = dataset / name
        if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    groups = {}
    by_level = {}
    for level in sorted(manifest["levels"]):
        counts = defaultdict(Counter)
        for split in SPLITS:
            for row in iter_rows(dataset / level / f"{split}.jsonl.gz"):
                group = row["layout_group_id"]
                if groups.setdefault(group, split) != split:
                    raise ValueError("Original dataset contains cross-split group leakage")
                counts[group]["records"] += 1
                counts[group]["policy"] += int(row["policy_target_enabled"])
                counts[group]["unsolvable"] += int(row["teacher_status"] == "PROVEN_UNSOLVABLE")
        by_level[level] = counts
    mapping = dict(groups)
    small = [item for item in ("C1", "C2", "C3", "C4") if item in by_level]
    changes = []
    if small and all(
        not sum(c["policy"] for g, c in by_level[item].items() if mapping[g] == "test")
        for item in small
    ):
        empty = sorted({g for item in small for g in by_level[item] if mapping[g] == "test"})
        eligible = sorted(
            g
            for g in by_level[small[0]]
            if mapping[g] == "train"
            and all(by_level[item].get(g, {}).get("policy", 0) for item in small)
        )
        if len(empty) != 1 or not eligible:
            raise ValueError("Policy-empty held-out split needs an explicit group partition")
        old_test, new_test = empty[0], eligible[0]
        mapping[old_test], mapping[new_test] = "train", "test"
        changes = [
            {"group": old_test, "from": "test", "to": "train", "reason": "no policy examples"},
            {
                "group": new_test,
                "from": "train",
                "to": "test",
                "reason": "lexicographically first eligible group",
            },
        ]
    coverage = {}
    for level, counts in by_level.items():
        actual = {split: Counter() for split in SPLITS}
        for group, totals in counts.items():
            actual[mapping[group]].update(totals)
        coverage[level] = {split: dict(actual[split]) for split in SPLITS}
        if level in small and not all(actual[s]["policy"] for s in SPLITS):
            raise ValueError(f"{level} still has a policy-empty partition")
    return {
        "dataset_manifest_sha256": digest(manifest_file),
        "split_version": "m5-coverage-aware-v1",
        "original_groups": groups,
        "groups": mapping,
        "changes": changes,
        "coverage": coverage,
    }


def load_level(dataset: Path, level: str, plan: dict) -> dict[str, list[ExpertExample]]:
    if level not in LEVELS:
        raise ValueError("Unknown curriculum level")
    examples = {split: [] for split in SPLITS}
    cache = {}
    seen = set()
    for original in SPLITS:
        for record in iter_rows(dataset / level / f"{original}.jsonl.gz"):
            if record["record_id"] in seen:
                raise ValueError("Duplicate dataset record")
            seen.add(record["record_id"])
            split = plan["groups"][record["layout_group_id"]]
            example = example_from_record(record, split, cache)
            grid, agents, blocks = LEVELS[level]
            if (
                (level in ("C1", "C2", "C3", "C4") and not example.complete)
                or example.level != level
                or example.state.grid_size != grid
                or len(example.state.agents) not in agents
                or len(example.state.blocks) not in blocks
                or Layout.from_state(example.state).group_id != example.group
            ):
                raise ValueError("Record does not belong to the declared curriculum/layout group")
            examples[split].append(example)
    for split in SPLITS:
        if len(examples[split]) != plan["coverage"][level][split]["records"]:
            raise ValueError("Unexpected partition coverage")
    return examples


@dataclass(frozen=True)
class SupervisedBatch:
    encoded: EncodedBatch
    mask: Tensor
    policy_enabled: Tensor
    value_enabled: Tensor
    values: Tensor
    selected: Tensor
    soft: Tensor
    legal_joint: Tensor
    legal_joint_enabled: Tensor
    joint_targets: Tensor
    examples: tuple[ExpertExample, ...]


def pack_examples(examples: Sequence[ExpertExample]) -> SupervisedBatch:
    encoded = collate_states([e.encoded for e in examples])
    n = len(examples[0].legal.ids)
    b = len(examples)
    j = max(len(e.legal.tuples) for e in examples)
    legal = torch.zeros((b, j, n), dtype=torch.long)
    support = torch.zeros((b, j), dtype=torch.bool)
    labels = torch.zeros((b, j), dtype=torch.float32)
    selected = torch.zeros((b, n), dtype=torch.long)
    marginals = torch.zeros((b, n, len(ACTION_KINDS)), dtype=torch.float32)
    for i, e in enumerate(examples):
        if e.legal.ids != e.encoded.agent_ids:
            raise ValueError(f"{e.record_id}: legal actions and encoded agents differ")
        if e.policy_enabled and (
            not e.optimal
            or len(set(e.optimal)) != len(e.optimal)
            or e.selected not in e.optimal
            or any(len(a) != n or a not in e.legal.tuples for a in e.optimal)
        ):
            raise ValueError(f"{e.record_id}: missing, duplicate or illegal optimal joint target")
        count = len(e.legal.tuples)
        legal[i] = torch.tensor(e.legal.tuples[0])  # safe padded gather
        legal[i, :count] = torch.tensor(e.legal.tuples)
        support[i, :count] = True
        selected[i] = torch.tensor(e.selected if e.policy_enabled else e.legal.tuples[0])
        if e.policy_enabled:
            for optimal in e.optimal:
                labels[i, e.legal.tuples.index(optimal)] = 1 / len(e.optimal)
                for agent, action in enumerate(optimal):
                    marginals[i, agent, action] += 1 / len(e.optimal)
    return SupervisedBatch(
        encoded,
        torch.stack([e.legal.mask for e in examples]),
        torch.tensor([e.policy_enabled for e in examples], dtype=torch.bool),
        torch.tensor([e.value_target is not None for e in examples], dtype=torch.bool),
        torch.tensor([e.value_target if e.value_target is not None else 0.0 for e in examples]),
        selected,
        marginals,
        legal,
        support,
        labels,
        tuple(examples),
    )


def joint_log_scores(log_probs: Tensor, legal_joint: Tensor) -> Tensor:
    b, j, n = legal_joint.shape
    return (
        log_probs[:, None]
        .expand(b, j, n, -1)
        .gather(-1, legal_joint[..., None])
        .squeeze(-1)
        .sum(-1)
    )


def optimal_joint_probability_loss(
    logits: Tensor,
    legal_masks: Tensor,
    optimal_actions: Tensor,
    validity: Tensor | None = None,
) -> Tensor:
    """Mean -log unconditional optimal mass of independently sampled actions.

    Accept [agents, actions] or [states, agents, actions] logits, with
    [optimal joints, agents] or [states, joints, agents] target indices.
    Optional validity masks exclude padding; distinct active tuples count once.
    Full joint legality and complete-set membership are checked at packing
    against the simulator's authoritative legal tuples.
    """
    if logits.ndim not in (2, 3) or optimal_actions.ndim != logits.ndim:
        raise ValueError("Expected state or batch logits and matching joint-action indices")
    if validity is None:
        validity = torch.ones(optimal_actions.shape[:-1], dtype=torch.bool, device=logits.device)
    if (
        optimal_actions.dtype != torch.long
        or validity.dtype != torch.bool
        or optimal_actions.device != logits.device
        or validity.device != logits.device
        or validity.shape != optimal_actions.shape[:-1]
        or optimal_actions.shape[-1] != logits.shape[-2]
        or optimal_actions.shape[:-2] != logits.shape[:-2]
        or logits.numel() == 0
    ):
        raise ValueError("Invalid joint target shape, dtype or device")
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
        legal_masks = legal_masks.unsqueeze(0)
        optimal_actions = optimal_actions.unsqueeze(0)
        validity = validity.unsqueeze(0)
    if not validity.any(-1).all():
        raise ValueError("Each policy-supervised state needs at least one optimal joint action")
    active = optimal_actions[validity]
    if ((active < 0) | (active >= logits.shape[-1])).any():
        raise ValueError("Optimal action index out of bounds")
    # Padding can contain arbitrary indices and must never enter the gather.
    indices = optimal_actions.masked_fill(~validity[..., None], 0)
    lp = masked_log_probabilities(logits, legal_masks)
    supported = (
        legal_masks[:, None]
        .expand(-1, indices.shape[1], -1, -1)
        .gather(-1, indices[..., None])
        .squeeze(-1)
        .all(-1)
    )
    if (~supported & validity).any():
        raise ValueError("Optimal joint contains an individually illegal action")
    duplicates = (indices[:, :, None, :] == indices[:, None, :, :]).all(-1)
    pairs = validity[:, :, None] & validity[:, None, :]
    if (duplicates & pairs).triu(diagonal=1).any():
        raise ValueError("Duplicate optimal joint action")
    scores = joint_log_scores(lp, indices).masked_fill(~validity, -torch.inf)
    loss = -torch.logsumexp(scores, dim=-1).mean()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite optimal joint probability loss")
    return loss


def policy_loss(logits: Tensor, batch: SupervisedBatch, mode: str) -> tuple[Tensor, int]:
    enabled = batch.policy_enabled
    count = int(enabled.sum())
    if mode not in ("hard", "soft", "joint", "optimal_joint"):
        raise ValueError("Unknown supervision mode")
    if not count:
        return logits.sum() * 0, count
    if mode != "hard" and any(e.policy_enabled and not e.complete for e in batch.examples):
        raise ValueError("Soft or joint supervision requires the complete optimal action set")
    if mode == "optimal_joint":
        optimal = batch.joint_targets[enabled] > 0
        if (optimal & ~batch.legal_joint_enabled[enabled]).any():
            raise ValueError("Optimal target is outside the legal joint set")
        return optimal_joint_probability_loss(
            logits[enabled], batch.mask[enabled], batch.legal_joint[enabled], optimal
        ), count
    lp = masked_log_probabilities(logits[enabled], batch.mask[enabled])
    if mode == "hard":
        loss = -lp.gather(-1, batch.selected[enabled, :, None]).squeeze(-1).mean(-1)
    elif mode == "soft":
        weights = batch.soft[enabled]
        # Never compute 0 * -inf.
        loss = -(weights * lp.masked_fill(weights == 0, 0.0)).sum(-1).mean(-1)
    else:
        scores = joint_log_scores(lp, batch.legal_joint[enabled])
        scores = scores.masked_fill(~batch.legal_joint_enabled[enabled], -torch.inf)
        joint_lp = F.log_softmax(scores, dim=-1)
        weights = batch.joint_targets[enabled]
        loss = -(weights * joint_lp.masked_fill(weights == 0, 0.0)).sum(-1) / lp.shape[1]
    return loss.mean(), count


def supervised_losses(output, batch: SupervisedBatch, mode: str, lambda_value: float):
    p, n_policy = policy_loss(output.policy_logits, batch, mode)
    n_value = int(batch.value_enabled.sum())
    v = (
        F.mse_loss(output.raw_values[batch.value_enabled], batch.values[batch.value_enabled])
        if n_value
        else output.raw_values.sum() * 0
    )
    return p + lambda_value * v, p, v, n_policy, n_value


def action_dict(ids: tuple[int, ...], action: tuple[int, ...]) -> dict[int, Action]:
    return {i: Action(ACTION_KINDS[a]) for i, a in zip(ids, action, strict=True)}


def argmax_joint(log_probs: Tensor, legal: LegalActions, decoder: str) -> tuple[int, ...]:
    independent = tuple(log_probs.argmax(dim=-1).tolist())
    if decoder == "independent":
        return independent
    if decoder != "joint":
        raise ValueError("Unknown decoder")
    # Deterministic first legal action in enumeration order on ties.
    indices = torch.tensor(legal.tuples, dtype=torch.long, device=log_probs.device)
    scores = (
        log_probs[None]
        .expand(len(legal.tuples), -1, -1)
        .gather(-1, indices[..., None])
        .squeeze(-1)
        .sum(-1)
    )
    return legal.tuples[int(scores.argmax())]


def state_group_key(example: ExpertExample) -> tuple:
    return configuration_key(example.state)
