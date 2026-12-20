"""Fixed-probe diagnostics. Never backpropagate through these evaluation records."""

from math import log
from statistics import mean

import torch

from .neural import ACTION_INDEX


def policy_terms(logits, mask, targets, preferred):
    """Per-state sums over agents, averaged over states. Targets have legal support."""
    if not mask.any(-1).all() or not mask.gather(-1, preferred[..., None]).all():
        raise ValueError("Empty mask or illegal coordination action")
    if (targets[~mask] != 0).any():
        raise ValueError("Target outside legal support")
    raw = logits.log_softmax(-1)
    restricted = logits.masked_fill(~mask, -torch.inf)
    conditional = restricted.log_softmax(-1).masked_fill(~mask, 0)
    penalty = (logits.logsumexp(-1) - restricted.logsumexp(-1)).sum(1).mean()

    def terms(lp):
        return (
            -(targets * lp).sum((1, 2)).mean(),
            -lp.gather(-1, preferred[..., None]).squeeze(-1).sum(1).mean(),
        )

    return (*terms(conditional), *terms(raw), penalty)


@torch.no_grad()
def fixed_metrics(model, batch, examples):
    logits, pred = model(batch.grid, batch.features, batch.positions)
    masked, hard, raw, raw_hard, penalty = policy_terms(
        logits, batch.masks, batch.soft, batch.coordination
    )
    p = logits.masked_fill(~batch.masks, -torch.inf).softmax(-1)
    illegal = (logits.softmax(-1) * ~batch.masks).sum(-1)
    mass, valid, information, target_invalid = [], [], [], []
    for row, example in enumerate(examples):
        stats = example.decision.statistics
        visits = sum(item.visits for item in stats)
        indices = torch.tensor(
            [[ACTION_INDEX[item.actions[k].kind] for k in sorted(item.actions)] for item in stats]
        )
        agents = torch.arange(indices.shape[1])
        mass.append(p[row][agents, indices].prod(1).sum().item())
        valid.append((indices == p[row].argmax(1)).all(1).any().item())
        marginal = batch.soft[row]
        target_invalid.append(1 - marginal[agents, indices].prod(1).sum().item())
        joint_h = -sum((s.visits / visits) * log(s.visits / visits) for s in stats if s.visits)
        information.append(torch.special.entr(marginal).sum().item() - joint_h)
    return dict(
        masked_soft=masked.item(),
        masked_coordination=hard.item(),
        raw_soft=raw.item(),
        raw_coordination=raw_hard.item(),
        legality_nll=penalty.item(),
        raw_illegal=illegal.mean().item(),
        entropy_nats=torch.special.entr(p).sum(-1).mean().item(),
        masked_joint_legal_mass=mean(mass),
        masked_argmax_legal=mean(valid),
        target_correlation_nats=mean(information),
        target_product_illegal=mean(target_invalid),
        value_mse=(pred - batch.values).square().mean().item(),
        predicted=pred.mean().item(),
        observed=batch.values.mean().item(),
        examples=len(examples),
    )


def gradient_probe(model, batch, *, coordination=0.25):
    """Compare gradients into the shared convolutional trunk before an update."""
    logits, pred = model(batch.grid, batch.features, batch.positions)
    soft, hard, raw, raw_hard, legal = policy_terms(
        logits, batch.masks, batch.soft, batch.coordination
    )

    def gradient(loss):
        return torch.cat(
            [
                g.flatten()
                for g in torch.autograd.grad(
                    loss, tuple(model.convolutions.parameters()), retain_graph=True
                )
            ]
        )

    terms = dict(
        conditional=soft + coordination * hard,
        raw=raw + coordination * raw_hard,
        legality=legal,
        value=(pred - batch.values).square().mean(),
    )
    grads = {k: gradient(v) for k, v in terms.items()}

    def cosine(a, b):
        return torch.cosine_similarity(grads[a], grads[b], dim=0).item()

    return dict(
        norms={k: g.norm().item() for k, g in grads.items()},
        raw_value_cos=cosine("raw", "value"),
        conditional_value_cos=cosine("conditional", "value"),
        conditional_legal_cos=cosine("conditional", "legality"),
    )
