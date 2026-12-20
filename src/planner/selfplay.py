from __future__ import annotations

import argparse
import json
import random
import sys
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .actions import Action
from .learning_metrics import fixed_metrics, policy_terms
from .mcts import (
    ActionStatistics,
    heuristic_value,
    search_mcts,
)
from .neural import (
    ACTION_INDEX,
    ACTION_KINDS,
    NeuralEvaluator,
    PolicyValueCNN,
    action_masks,
    encode_state,
    load_checkpoint,
    save_checkpoint,
)
from .state import WorldState, make_initial_state
from .transition import transition


@dataclass(frozen=True)
class Decision:
    state: WorldState
    remaining: int
    statistics: tuple[ActionStatistics, ...]
    teacher_action: dict[int, Action]
    executed_action: dict[int, Action]


@dataclass(frozen=True)
class Episode:
    decisions: list[Decision]
    final_state: WorldState


@dataclass(frozen=True)
class Example:
    decision: Decision
    value: float


def make_scenarios(count: int, *, seed: int) -> list[WorldState]:

    rng = random.Random(seed)

    cells = [(x, y) for y in range(1, 5) for x in range(1, 5)]

    layouts = set()
    scenarios = []

    for _ in range(count * 20):
        source, destination = rng.sample(cells, 2)

        obstacle_pool = [cell for cell in cells if cell not in (source, destination)]

        obstacles = frozenset(rng.sample(obstacle_pool, rng.randrange(2)))

        layout = (source, destination, obstacles)

        if layout in layouts:
            continue

        layouts.add(layout)

        starts = tuple(
            rng.sample(
                [cell for cell in cells if cell not in obstacles],
                2,
            )
        )

        scenarios.append(
            make_initial_state(
                grid_size=4,
                agent_positions=starts,
                source=source,
                destination=destination,
                obstacles=obstacles,
                block_count=1,
            )
        )

        if len(scenarios) == count:
            return scenarios

    raise RuntimeError("Could not generate enough distinct layouts")


def play_episode(
    initial: WorldState,
    model: PolicyValueCNN | None,
    *,
    horizon: int,
    simulations: int,
    max_depth: int,
    discount: float,
    rng: random.Random | None = None,
) -> Episode:

    end = initial.timestep + horizon
    state = initial
    decisions = []

    def bounded_heuristic(state: WorldState) -> float:
        return heuristic_value(state) if state.timestep < end else 0.0

    while not state.goal_reached and state.timestep < end:
        evaluator = NeuralEvaluator(model, end) if model is not None else None

        remaining = end - state.timestep

        result = search_mcts(
            state,
            mode="puct",
            simulations=simulations,
            max_depth=min(max_depth, remaining),
            discount=discount,
            leaf_value=(evaluator.value if evaluator is not None else bounded_heuristic),
            policy_prior=(evaluator.priors if evaluator is not None else None),
            episode_end=end,
        )

        teacher = result.actions
        executed = teacher

        if rng is not None and len(decisions) < 4:
            executed = rng.choices(
                result.statistics,
                weights=[item.visits for item in result.statistics],
                k=1,
            )[0].actions

        decisions.append(
            Decision(
                state,
                remaining,
                result.statistics,
                teacher,
                executed,
            )
        )

        state = transition(state, executed)

    return Episode(decisions, state)


def examples_from_episode(
    episode: Episode,
    discount: float,
) -> list[Example]:

    return [
        Example(
            decision,
            discount ** (episode.final_state.timestep - decision.state.timestep)
            if episode.final_state.goal_reached
            else 0.0,
        )
        for decision in episode.decisions
    ]


def marginal_targets(
    decision: Decision,
    agent_ids: tuple[int, ...],
) -> Tensor:

    visits = sum(item.visits for item in decision.statistics)

    if visits <= 0:
        raise ValueError("A policy target needs at least one root visit")

    target = torch.zeros((len(agent_ids), len(ACTION_KINDS)))

    for item in decision.statistics:
        for row, agent_id in enumerate(agent_ids):
            index = ACTION_INDEX[item.actions[agent_id].kind]

            target[row, index] += item.visits / visits

    return target


@dataclass(frozen=True)
class Batch:
    grid: Tensor
    features: Tensor
    positions: Tensor
    masks: Tensor
    soft: Tensor
    coordination: Tensor
    values: Tensor


def pack(examples: list[Example]) -> Batch:

    if not examples:
        raise ValueError("Cannot pack an empty batch")

    encoded = [
        encode_state(
            example.decision.state,
            example.decision.remaining,
        )
        for example in examples
    ]

    masks = []
    soft = []
    coordination = []

    for example, item in zip(
        examples,
        encoded,
        strict=True,
    ):
        decision = example.decision

        candidates = [entry.actions for entry in decision.statistics]

        masks.append(
            action_masks(
                item.agent_ids,
                candidates,
            )
        )

        soft.append(
            marginal_targets(
                decision,
                item.agent_ids,
            )
        )

        coordination.append([ACTION_INDEX[decision.teacher_action[i].kind] for i in item.agent_ids])

    return Batch(
        grid=torch.stack([item.grid for item in encoded]),
        features=torch.stack([item.features for item in encoded]),
        positions=torch.stack([item.positions for item in encoded]),
        masks=torch.stack(masks),
        soft=torch.stack(soft),
        coordination=torch.tensor(
            coordination,
            dtype=torch.long,
        ),
        values=torch.tensor(
            [example.value for example in examples],
            dtype=torch.float32,
        ),
    )


def losses(
    model: PolicyValueCNN,
    batch: Batch,
    ids: Tensor,
    *,
    masked: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:

    logits, values = model(
        batch.grid[ids],
        batch.features[ids],
        batch.positions[ids],
    )

    soft_targets = batch.soft[ids]
    value_targets = batch.values[ids]

    if logits.shape != soft_targets.shape:
        raise ValueError(f"Policy shape mismatch: {logits.shape} vs {soft_targets.shape}")

    if values.shape != value_targets.shape:
        raise ValueError(f"Value shape mismatch: {values.shape} vs {value_targets.shape}")

    conditional, hard, raw, raw_hard, _ = policy_terms(
        logits, batch.masks[ids], soft_targets, batch.coordination[ids]
    )
    soft, coordination = (conditional, hard) if masked else (raw, raw_hard)

    # Value prediction loss.
    value = F.mse_loss(
        values,
        value_targets,
    )

    return soft, coordination, value


def evaluate(
    scenarios: list[WorldState],
    model: PolicyValueCNN | None,
    settings: dict,
) -> dict:

    started = perf_counter()

    completed_steps = []
    delivered = []
    outcomes = []

    for scenario in scenarios:
        episode = play_episode(
            scenario,
            model,
            **settings,
        )

        delivered.append(episode.final_state.stack_height)
        outcomes.append(len(episode.decisions) if episode.final_state.goal_reached else None)

        if episode.final_state.goal_reached:
            completed_steps.append(len(episode.decisions))

    return {
        "successes": len(completed_steps),
        "steps_or_timeout": outcomes,
        "episodes": len(scenarios),
        "mean_completed_steps": (
            sum(completed_steps) / len(completed_steps) if completed_steps else None
        ),
        "mean_delivered": (sum(delivered) / len(delivered)),
        "elapsed_seconds": (perf_counter() - started),
    }


def rank(validation: dict) -> tuple[int, float]:
    """Maximize completions, then minimize mean time. Keep earlier weights on ties."""
    completed = validation["mean_completed_steps"]
    return validation["successes"], -completed if completed is not None else -float("inf")


def objective(model, batch, ids, *, legal, coordination, value):
    logits, pred = model(batch.grid[ids], batch.features[ids], batch.positions[ids])
    soft, hard, raw, raw_hard, penalty = policy_terms(
        logits, batch.masks[ids], batch.soft[ids], batch.coordination[ids]
    )
    # Use the exact original floating-point path when replaying the legacy objective.
    policy = (
        raw + coordination * raw_hard
        if legal is None
        else soft + coordination * hard + legal * penalty
    )
    return policy + value * F.mse_loss(pred, batch.values[ids])


def main() -> None:

    parser = argparse.ArgumentParser(description="Search-guided cooperative CNN training")

    parser.add_argument(
        "--warm-start",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=4)

    parser.add_argument(
        "--train-scenarios",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--validation-scenarios",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--test-scenarios",
        type=int,
        default=12,
    )

    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--eval-simulations", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--replay-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--threads", type=int, default=1)

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--lambda-coordination",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--lambda-value",
        type=float,
        default=1.0,
    )

    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--lambda-legal",
        type=float,
        default=0.0,
        help="Weight on -log legal probability, independent of coordination CE",
    )
    policy.add_argument("--legacy-unmasked", action="store_true")
    parser.add_argument(
        "--test-final",
        action="store_true",
        help="Evaluate selected weights on held-out layouts only after tuning",
    )
    parser.add_argument("--max-updates", type=int, help="Optional optimizer step cap per round")
    args = parser.parse_args()

    # Validate arguments.

    for name, value in vars(args).items():
        if type(value) is int and name != "seed" and value < 1:
            parser.error(f"{name} must be positive")

    for name in (
        "learning_rate",
        "lambda_coordination",
        "lambda_value",
        "lambda_legal",
    ):
        value = getattr(args, name)

        if not isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
            parser.error(f"Invalid {name}")

    if args.warm_start.resolve() == args.output.resolve():
        parser.error("Use a different path for the Milestone 4 checkpoint")

    run_dir = args.output.parent / (args.output.name + ".rounds")
    if args.output.exists() or run_dir.exists():
        parser.error("Use a fresh output path; refusing to overwrite a prior experiment")
    if args.output.suffix != ".pt":
        parser.error("--output must end in .pt")

    # Initialize randomness and the neural network.

    torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)

    rng = random.Random(args.seed)

    shuffle = torch.Generator().manual_seed(args.seed)

    try:
        warm_start, checkpoint = load_checkpoint(args.warm_start)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))

    warm_start.eval()

    model = deepcopy(warm_start)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    replay: deque[Example] = deque(maxlen=args.replay_size)

    # Generate training, validation and test environments.

    train_end = args.train_scenarios

    validation_end = train_end + args.validation_scenarios

    scenarios = make_scenarios(
        validation_end + args.test_scenarios,
        seed=args.seed,
    )

    train = scenarios[:train_end]

    validation = scenarios[train_end:validation_end]

    test = scenarios[validation_end:]

    # Configure search.

    settings = {
        "horizon": args.horizon,
        "simulations": args.simulations,
        "max_depth": args.max_depth,
        "discount": checkpoint["discount"],
    }

    eval_settings = {
        **settings,
        "simulations": args.eval_simulations,
    }

    run_dir.mkdir(parents=True)
    manifest = [
        dict(
            source=s.source,
            destination=s.destination,
            obstacles=sorted(s.obstacles),
            starts=[a.position for a in s.agents],
        )
        for s in scenarios
    ]
    report = {
        "config": {
            key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()
        },
        "settings": settings,
        "layouts": manifest,
        "history": [],
        "policy_loss": "unmasked" if args.legacy_unmasked else "conditional_plus_legality",
        "selected_round": 0,
    }
    # Fix targets, states and returns once using the original validation planner.
    probe = [
        item
        for scenario in validation
        for item in examples_from_episode(
            play_episode(scenario, warm_start, **eval_settings), checkpoint["discount"]
        )
    ]
    fixed = pack(probe)
    best_rank = None
    total_updates = 0
    for number in range(args.rounds + 1):
        model.eval()
        record = {"round": number, "updates": 0}
        if number:
            successes = failures = changed = fresh = 0
            for index, scenario in enumerate(train, 1):
                ep = play_episode(scenario, model, rng=rng, **settings)
                success = ep.final_state.goal_reached
                successes += int(success)
                fresh += len(ep.decisions)
                failures += 0 if success else len(ep.decisions)
                changed += sum(d.teacher_action != d.executed_action for d in ep.decisions)
                replay.extend(examples_from_episode(ep, settings["discount"]))
                print(
                    f"Round {number} | episode {index}/{len(train)} | "
                    f"success={success} steps={len(ep.decisions)}",
                    file=sys.stderr,
                    flush=True,
                )
            batch = pack(list(replay))
            model.train()
            for _ in range(args.epochs):
                for ids in torch.randperm(len(replay), generator=shuffle).split(64):
                    if args.max_updates and record["updates"] >= args.max_updates:
                        break
                    loss = objective(
                        model,
                        batch,
                        ids,
                        legal=None if args.legacy_unmasked else args.lambda_legal,
                        coordination=args.lambda_coordination,
                        value=args.lambda_value,
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    record["updates"] += 1
            model.eval()
            record.update(
                collection_successes=successes,
                collection_episodes=len(train),
                fresh_decisions=fresh,
                failed_decisions=failures,
                exploratory_changes=changed,
                replay_examples=len(replay),
                replay=fixed_metrics(model, batch, list(replay)),
            )
        total_updates += record["updates"]
        record.update(
            total_updates=total_updates,
            probe=fixed_metrics(model, fixed, probe),
            validation=evaluate(validation, model, eval_settings),
        )
        report["history"].append(record)
        score = rank(record["validation"])
        if best_rank is None or score > best_rank:
            best_rank = score
            report["selected_round"] = number
        save_checkpoint(
            run_dir / f"round-{number}.pt",
            model,
            discount=settings["discount"],
            metadata={"record": record, "config": report["config"]},
        )
        print(json.dumps(record), file=sys.stderr, flush=True)
        (run_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    selected, _ = load_checkpoint(run_dir / f"round-{report['selected_round']}.pt")
    if args.test_final:
        report["test"] = {
            name: evaluate(test, planner, eval_settings)
            for name, planner in (
                ("heuristic_puct", None),
                ("milestone3_cnn_puct", warm_start),
                ("selected_cnn_puct", selected),
                ("last_cnn_puct", model),
            )
        }
    save_checkpoint(args.output, selected, discount=settings["discount"], metadata=report)
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
