from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .actions import Action
from .baselines import AStarBudgetExceeded, BFSBudgetExceeded, astar_plan, breadth_first_plan
from .mcts import plan_mcts
from .neural import (
    ACTION_INDEX,
    NeuralPlanner,
    PolicyValueCNN,
    action_masks,
    encode_state,
    load_checkpoint,
    save_checkpoint,
)
from .search import legal_joint_actions
from .simulator import run
from .state import WorldState, make_initial_state
from .transition import transition


@dataclass(frozen=True)
class Demonstration:
    initial_state: WorldState
    actions: list[dict[int, Action]]


@dataclass(frozen=True)
class TrainingExample:
    state: WorldState
    remaining_steps: int
    actions: tuple[int, ...]
    value: float


@dataclass(frozen=True)
class TrainingTensors:
    grid: Tensor
    features: Tensor
    positions: Tensor
    masks: Tensor
    actions: Tensor
    values: Tensor


def generate_demonstrations(
    count: int,
    *,
    seed: int = 7,
    grid_size: int = 3,
    agents: int = 2,
    horizon: int = 16,
    max_states: int = 5000,
    expert: str = "astar",
) -> list[Demonstration]:
    """Collect short exact demonstrations, using each service/obstacle layout once."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if type(grid_size) is not int or grid_size < 2:
        raise ValueError("grid_size must be an integer of at least 2")
    if type(agents) is not int or not 1 <= agents <= grid_size**2 - 1:
        raise ValueError("agents must leave room for up to one obstacle")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    if expert not in {"astar", "bfs"}:
        raise ValueError("expert must be astar or bfs")
    solver = astar_plan if expert == "astar" else breadth_first_plan
    rng = random.Random(seed)
    cells = [(x, y) for y in range(1, grid_size + 1) for x in range(1, grid_size + 1)]
    layouts = set()
    demonstrations = []
    for _ in range(count * 100):
        source, destination = rng.sample(cells, 2)
        available = [cell for cell in cells if cell not in (source, destination)]
        obstacles = frozenset(rng.sample(available, rng.randrange(2)))
        layout = (source, destination, obstacles)
        if layout in layouts:
            continue
        layouts.add(layout)
        state = make_initial_state(
            agent_positions=tuple(
                rng.sample([cell for cell in cells if cell not in obstacles], agents)
            ),
            source=source,
            destination=destination,
            obstacles=obstacles,
            grid_size=grid_size,
            block_count=1,
        )
        try:
            path = solver(state, max_states=max_states)
        except (AStarBudgetExceeded, BFSBudgetExceeded):
            continue
        if path is not None and len(path) <= horizon:
            demonstrations.append(Demonstration(state, path))
        if len(demonstrations) == count:
            return demonstrations
    raise RuntimeError("Could not collect enough solvable layouts within the sampling budget")


def training_examples(
    demonstrations: list[Demonstration], *, horizon: int = 16, discount: float = 0.99
) -> list[TrainingExample]:
    """Pair exact successful continuations with provably insufficient time budgets."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")
    examples = []
    for demonstration in demonstrations:
        if len(demonstration.actions) > horizon:
            raise ValueError("The demonstration exceeds the episode horizon")
        state = demonstration.initial_state
        for index, actions in enumerate(demonstration.actions):
            steps_to_goal = len(demonstration.actions) - index
            targets = tuple(
                ACTION_INDEX[actions[agent.agent_id].kind]
                for agent in sorted(state.agents, key=lambda agent: agent.agent_id)
            )
            examples.append(
                TrainingExample(state, horizon - index, targets, discount**steps_to_goal)
            )
            examples.append(TrainingExample(state, steps_to_goal - 1, targets, 0.0))
            state = transition(state, actions)
        if not state.goal_reached:
            raise ValueError("A demonstration must end at the goal")
    return examples


def encode_examples(examples: list[TrainingExample]) -> TrainingTensors:
    if not examples:
        raise ValueError("At least one training example is required")
    shapes = {(example.state.grid_size, len(example.state.agents)) for example in examples}
    if len(shapes) != 1:
        raise ValueError("A training batch must have one grid size and agent count")
    encoded = [encode_state(example.state, example.remaining_steps) for example in examples]
    masks = [
        action_masks(item.agent_ids, legal_joint_actions(example.state))
        for item, example in zip(encoded, examples, strict=True)
    ]
    actions = torch.tensor([example.actions for example in examples], dtype=torch.long)
    if actions.shape != (len(examples), len(examples[0].state.agents)):
        raise ValueError("Each example must contain one action per agent")
    if not torch.all((actions >= 0) & (actions < len(ACTION_INDEX))):
        raise ValueError("Policy targets must be valid action indices")
    if any(not isfinite(example.value) or not 0 <= example.value <= 1 for example in examples):
        raise ValueError("Value targets must be finite and in [0, 1]")
    mask_tensor = torch.stack(masks)
    if not mask_tensor.gather(-1, actions[:, :, None]).all():
        raise ValueError("Every policy target must participate in a legal joint action")
    return TrainingTensors(
        torch.stack([item.grid for item in encoded]),
        torch.stack([item.features for item in encoded]),
        torch.stack([item.positions for item in encoded]),
        mask_tensor,
        actions,
        torch.tensor([example.value for example in examples], dtype=torch.float32),
    )


def _losses(model: PolicyValueCNN, batch: TrainingTensors, indices: Tensor):
    logits, values = model(batch.grid[indices], batch.features[indices], batch.positions[indices])
    logits = logits.masked_fill(~batch.masks[indices], -torch.inf)
    policy_loss = F.cross_entropy(logits.flatten(0, 1), batch.actions[indices].flatten())
    value_loss = F.mse_loss(values, batch.values[indices])
    accuracy = (logits.argmax(dim=-1) == batch.actions[indices]).float().mean()
    return policy_loss + value_loss, policy_loss, value_loss, accuracy


def model_metrics(model: PolicyValueCNN, batch: TrainingTensors) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        values = _losses(model, batch, torch.arange(len(batch.values)))
    return dict(
        zip(
            ("loss", "policy_loss", "value_mse", "policy_accuracy"),
            (float(value.item()) for value in values),
            strict=True,
        )
    )


def train_model(
    model: PolicyValueCNN,
    training: list[TrainingExample],
    validation: list[TrainingExample],
    *,
    epochs: int = 200,
    batch_size: int = 64,
    learning_rate: float = 0.003,
    seed: int = 7,
    on_epoch: Callable[[dict], None] | None = None,
) -> tuple[list[dict], int]:
    for name, value in (("epochs", epochs), ("batch_size", batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    train_batch, validation_batch = encode_examples(training), encode_examples(validation)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    selected_epoch = 0
    best_weights = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(training), generator=generator)
        for indices in order.split(batch_size):
            optimizer.zero_grad()
            loss, _, _, _ = _losses(model, train_batch, indices)
            if not torch.isfinite(loss):
                raise RuntimeError("Training produced a nonfinite loss")
            loss.backward()
            optimizer.step()
        validation_metrics = model_metrics(model, validation_batch)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            selected_epoch = epoch
            best_weights = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        if epoch == 1 or epoch == epochs or epoch % 25 == 0:
            report = {
                "epoch": epoch,
                "training": model_metrics(model, train_batch),
                "validation": validation_metrics,
            }
            history.append(report)
            if on_epoch is not None:
                on_epoch(report)
    model.load_state_dict(best_weights)
    model.eval()
    return history, selected_epoch


def evaluate_planning(
    model: PolicyValueCNN, demonstrations: list[Demonstration], *, horizon: int, simulations: int
) -> dict:
    """Compare the frozen CNN with heuristic PUCT on held-out layouts."""
    results = {}
    for name in ("heuristic_puct", "cnn_puct"):
        steps = []
        started = perf_counter()
        for demonstration in demonstrations:
            episode_end = demonstration.initial_state.timestep + horizon

            def heuristic_planner(state):
                return plan_mcts(
                    state,
                    mode="puct",
                    simulations=simulations,
                    max_depth=16,
                    episode_end=episode_end,
                )

            planner = (
                NeuralPlanner(model, episode_end=episode_end, simulations=simulations)
                if name == "cnn_puct"
                else heuristic_planner
            )
            outcome = run(
                demonstration.initial_state,
                max_steps=horizon,
                planner=planner,
                stop_on_stall_or_cycle=False,
            )
            if outcome.success:
                steps.append(len(outcome.steps))
        results[name] = {
            "successes": len(steps),
            "scenarios": len(demonstrations),
            "simulations_per_move": simulations,
            "max_depth": 16,
            "episode_horizon": horizon,
            "mean_successful_steps": sum(steps) / len(steps) if steps else None,
            "elapsed_seconds": perf_counter() - started,
        }
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Warm-start the shared CNN from tiny exact plans.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/v2/legacy-architecture-astar.pt")
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--train-scenarios", type=int, default=32)
    parser.add_argument("--validation-scenarios", type=int, default=8)
    parser.add_argument("--test-scenarios", type=int, default=8)
    parser.add_argument("--grid-size", type=int, default=3)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--expert", choices=("astar", "bfs"), default="astar")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--eval-simulations", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.checkpoint.exists():
        parser.error("Use a fresh checkpoint path; refusing to overwrite an existing model")
    counts = (args.train_scenarios, args.validation_scenarios, args.test_scenarios)
    if any(count < 1 for count in counts) or args.threads < 1 or args.eval_simulations < 1:
        parser.error("Scenario counts, threads, and evaluation simulations must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    print("Generating tiny exact demonstrations", file=sys.stderr, flush=True)
    try:
        demonstrations = generate_demonstrations(
            sum(counts),
            seed=args.seed,
            grid_size=args.grid_size,
            agents=args.agents,
            horizon=args.horizon,
            expert=args.expert,
        )
        first, second = counts[0], counts[0] + counts[1]
        train, validation, test = (
            demonstrations[:first],
            demonstrations[first:second],
            demonstrations[second:],
        )
        training = training_examples(train, horizon=args.horizon)
        validating = training_examples(validation, horizon=args.horizon)
        testing = training_examples(test, horizon=args.horizon)
        model = PolicyValueCNN()
        initial = model_metrics(model, encode_examples(training))

        def report_epoch(report):
            print(
                f"Epoch {report['epoch']} training loss {report['training']['loss']:.4f} "
                f"validation loss {report['validation']['loss']:.4f}",
                file=sys.stderr,
                flush=True,
            )

        history, selected_epoch = train_model(
            model, training, validating, epochs=args.epochs, seed=args.seed, on_epoch=report_epoch
        )
        report = {
            "seed": args.seed,
            "epochs": args.epochs,
            "expert": args.expert,
            "selected_epoch": selected_epoch,
            "grid_size": args.grid_size,
            "agents": args.agents,
            "blocks": 1,
            "horizon": args.horizon,
            "split_scenarios": list(counts),
            "training_examples": len(training),
            "initial_training": initial,
            "training": model_metrics(model, encode_examples(training)),
            "validation": model_metrics(model, encode_examples(validating)),
            "test": model_metrics(model, encode_examples(testing)),
            "history": history,
        }
        save_checkpoint(args.checkpoint, model, metadata=report)
        reloaded, _ = load_checkpoint(args.checkpoint)
        report["planning"] = evaluate_planning(
            reloaded, test, horizon=args.horizon, simulations=args.eval_simulations
        )
        report["checkpoint"] = str(args.checkpoint)
        save_checkpoint(args.checkpoint, reloaded, metadata=report)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
