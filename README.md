# Decentralized Multi-Agent Planner

A deterministic simulation baseline for coordinating autonomous mobile robots (AMRs).
The default scenario uses three agents on a 7×7 grid to move four blocks from a source
to a destination stack. The simulator, safety rules, evaluator, and coordinator are
separate modules so future planning methods can be compared against the same rules.

## Run

Python 3.11 or newer is required. The text demo and core tests use only the standard library:

```bash
python3 -m src.planner.main --quiet
python3 scripts/run_demo.py --json
python3 -m unittest discover -s tests -v
```

The default scenario completes all four deliveries in 39 timesteps. Omitting `--quiet`
or `--json` prints each grid state, decision, priority order, and communication event.
The direct script also works when invoked by absolute path from another directory.

For animation and development checks, create an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m src.planner.main --animate --quiet
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

Animation tests skip when Matplotlib is absent; CI installs it and runs them without a GUI.
Install `requirements.txt` instead if you need animation without the development tools.

## Exact planning: A*

A* is the primary exact planner and demonstration expert. It minimizes **joint
timesteps**, allowing agents to move, wait, pick up, and drop simultaneously. It
uses obstacle-aware lower bounds while retaining every legal joint action. BFS
remains an independent reference for small problems and historical experiments.

```bash
python3 -m src.planner.main --planner astar --grid-size 3 --blocks 1 --max-states 30000 --json
python3 -m src.planner.main --planner bfs --grid-size 3 --blocks 1 --max-states 30000 --json
python3 scripts/benchmark_v2.py --include-mcts --output outputs/v2/baseline-run.json
```

An exact search can prove a task unsolvable or exhaust its distinct-configuration
budget without proving anything about solvability. Those outcomes are reported
separately. A* chooses a minimum-makespan plan when it finishes successfully; it
does not guarantee a solution within an arbitrary search budget. The simulation
executes its selected plan through the same transition checks as every other planner.
See [V2 baseline verification](docs/V2_BASELINE.md) for measured results.

## V2 expert curriculum (Milestone 3)

Generate exact 2×2 data and optional sampled 3×3 pilot demonstrations without
PyTorch. Each record includes exact teacher status, optimal cost and action
labels, deadline-aware value and policy enable flags, and stable layout-group
partitions. Previous models and experiment outputs remain untouched.

```bash
python -m src.planner.expert_dataset generate --output outputs/v2/curriculum-repeat \
  --levels C1 C2 C3 C4 C5 C6 C7 --seed 19
python -m src.planner.expert_dataset verify --output outputs/v2/curriculum-repeat
```

Omit `--levels` to generate only C1–C4. Larger pilots do not authorize
advancement through training. Existing output directories cannot be overwritten.
See [V2 curriculum and coverage](docs/V2_CURRICULUM.md) for the schema,
horizon conventions, splits, and measured results.

## V2 agent-specific policy/value CNN (Milestone 4)

The new model is separate from the V1 CNN. It uses nine spatial channels, seven
normalized scalar inputs, shared convolutional weights, seven raw action logits
per agent and an ego-independent team-value head. It accepts different grid sizes
and fleet sizes without architecture changes. The Milestone 4 checkpoint is untrained;
Milestone 5 below trains a separate model.

```bash
python -m unittest tests.test_neural_v2 -v
python scripts/verify_neural_v2.py --dataset outputs/v2/curriculum-m3-seed19
```

See [V2 neural architecture](docs/V2_NEURAL_ARCHITECTURE.md) for shapes,
normalizers, checkpoint compatibility and the full dataset audit.

## V2 masked expert supervision (Milestone 5)

Train the same CNN directly on exact demonstrations, without MCTS or self-play.
Illegal action logits are replaced with negative infinity before softmax; legal
logits are not changed. The trainer supports selected hard labels, uniform
optimal-action marginals, and a complete legal joint-action objective.

```bash
python -m unittest tests.test_imitation_v2 -v
python -m src.planner.training_v2 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --output outputs/v2/m5-repeat --levels C1 C2 C3 C4 \
  --epochs 80 --batch-size 128 --eval-every 10 --compare
```

Use a fresh output directory. A level must pass the independent masked-argmax
mastery gate (100% completion and at least 95% exact-optimal completion at
horizon 16) along with retention of previous levels; failures stop advancement.
See [V2 supervised training](docs/V2_SUPERVISED_TRAINING.md) for objectives,
the corrected layout-group split, checkpoint selection and measured results.

### C3 objective correction experiment

The standalone matched experiment compares the original soft targets with
unconditional optimal joint probability (negative log of the total probability
of all optimal full joint actions under independent sampling). Start both from
the approved C2 checkpoint; see [C3 objective correction](docs/V2_C3_OBJECTIVE.md)
for reproduction, mathematical details, diagnostics and measured results. No
automatic C4 progression.

### Exploratory C4 continuation

C4 introduces two agents with two or three blocks in the exhaustive 2×2
curriculum. The C3 recovered checkpoint is the warm start. This continuation
requires an explicit override if C3 has not passed mastery; it does not
weaken the gate or automatically progress to C5. See
[C4 pilot](docs/V2_C4_PILOT.md) for protocol and results. The eight-epoch pilot
completed with 93.98% independent success and 93.58% optimal completion over
18,848 solvable nonterminal C4 states. C1/C2 retained mastery, but C3 and C4
did not pass the strict gate.

### Exploratory C5 continuation

C5 introduces one agent, one to three blocks, and up to two obstacles on 3×3
layouts. An independent, checksum-verified expansion of the original pilot
provides complete optimal-action sets on selected layout groups. The C5
trainer explicitly continues from the C4 checkpoint, first on open layouts,
then mixed obstacles with C1–C4 replay. See
[C5 pilot](docs/V2_C5_PILOT.md) for the dataset, protocol, and results.

### Exploratory C6 continuation

C6 introduces two cooperating agents, one to three blocks, and up to three
obstacles on 3×3 layouts. Its independent dataset expands the C6 pilot to
23 oriented layouts, with closed exact physical graphs and verified
block-identity equivalence classes. Train one representative per class/time
and retain weighted physical-state rollout accounting. See
[C6 pilot](docs/V2_C6_PILOT.md) for protocol, reproduction, and results.

## Scenarios and results

```bash
python3 -m src.planner.main --grid-size 10 --blocks 6 --max-steps 500 --json
```

`--json` emits a summary containing success, termination reason, attempted and executed
step counts, stack height, block count, grid size, and agent count. Exit codes are `0`
for completion, `1` for an unfinished simulation, and `2` for invalid command arguments.

The Python API also accepts custom agents, obstacles, source, and destination:

```python
from src.planner.simulator import run
from src.planner.state import make_initial_state

state = make_initial_state(
    agent_positions=((1, 1), (5, 5)),
    source=(1, 5),
    destination=(5, 1),
    obstacles=frozenset({(3, 3)}),
    grid_size=5,
    block_count=2,
)
result = run(state, max_steps=250)
print(result.success, result.termination_reason)
```

Grids must be at least 2×2, agent positions must be distinct, and block counts must be
nonnegative. Default source and destination are opposite corners; default agents use
the other corners and center, with duplicate positions omitted on very small grids.

Runs stop on `goal_reached`, `step_limit`, `rejected`, `stalled` (all agents wait), or
`cycle_detected` (a repeated task configuration). Repeat detection ignores time and
previous velocity. Time-dependent evaluators that intentionally revisit configurations
may therefore require a different stopping policy.

`result.steps` retains attempted decisions, including rejected proposals.
`result.states` contains only the initial state and executed transitions, and is the
trajectory used by animation. A rejection never changes the world. Alternative evaluators
can be passed as `run(state, evaluator=my_evaluator)` and receive `(state, movement_cost)`.
The simulator independently recomputes each accepted proposal's successor with
the authoritative transition function, rejecting illegal actions and mismatched states.

## Planning and safety rules

- Actions are up, down, left, right, wait, pickup, and drop. Movement is one cell per step.
- Pickup and drop require an adjacent cell; an agent can carry at most one block.
- Transitions reject boundary crossings, obstacles, cell collisions, simultaneous swaps,
  missing or extra agent actions, and competing pickups that exceed available stock.
- World states validate unique IDs, positions, reciprocal block ownership, and contiguous
  destination stack levels. Source and destination must be distinct and unobstructed.
- Simultaneous pickups assign the lowest available block IDs in agent-ID order; simultaneous
  drops assign stack levels in agent-ID order. Dictionary insertion order has no effect.
- Carriers receive priority, followed by distance to their target and then agent ID.
- The coordinator commits actions sequentially and conservatively holds uncommitted
  agents stationary. The exact transition model applies the resulting joint action simultaneously.
- Scores compare lexicographically: stack height, carried blocks, negative task distance,
  negative proximity risk, and negative movement cost. Logged tuples are authoritative;
  the optional weighted `Score.scalar()` display is not equivalent to that ordering.

## Legacy shared policy-value CNN (V1 architecture)

Install the optional training dependency in the project's environment:

```bash
python -m pip install -r requirements-ml.txt
python -m src.planner.training --expert astar --checkpoint outputs/v2/legacy-architecture-astar.pt
```

The warm-start command generates short, exact A* demonstrations on seeded 3×3 grids
with two agents and one block. Its default split uses 32 training, 8 validation, and
8 test scenarios with disjoint source/destination/obstacle layouts. Each successful
continuation supplies a discounted value target. The same position with a time budget
shorter than its exact solution supplies a zero-value target. The command reports losses,
policy accuracy, and held-out planning results after reloading the saved checkpoint.
It selects weights using validation loss and evaluates the test split at the end.
Use `--expert bfs` and a fresh checkpoint path to reproduce the old expert pipeline.
The training CLI refuses to overwrite an existing checkpoint. This is not yet the V2
curriculum or its new agent-specific CNN.

Five spatial channels describe obstacles, source, destination, empty agents, and carrying
agents. Four global features describe inventory, stack progress, block count, and time
remaining. Two convolutional layers feed a shared seven-action policy head at each agent
cell and one team-value head. The architecture accepts different grid sizes and fleet sizes.
The initial training distribution covers tiny one-block tasks.

Run a saved model through the standard simulation entry point:

```bash
python -m src.planner.main --planner cnn-puct \
  --checkpoint outputs/milestone3/policy_value.pt \
  --grid-size 3 --blocks 1 --max-steps 16 --simulations 128 --json
```

Add `--animate` to show the executed trajectory. `--planner uct` and `--planner puct`
run the search baselines with heuristic leaf values. Both honor the episode deadline;
a terminal success has value 1, a nonterminal timeout has value 0, and backup applies
the discount once per joint edge. Search controllers can wait or revisit configurations.

CNN action masks come from full legal joint-action enumeration, preserving moves into
simultaneously vacated cells. Products of the agents' policy probabilities form joint
priors, which are normalized over legal joint moves. Exact simulator checks validate
execution. A per-search prediction cache shares policy and value inference results.
Checkpoints include encoding and action-order metadata and use atomic writes.

```bash
python -m unittest tests.test_neural -v
```

These tests include tiny-batch overfitting, checkpoint round trips, independent model
copies, deadline handling, legal action masks, and training/inference CLI smoke runs.
CNN and self-play tests skip when PyTorch is absent. Legacy search-guided self-play
is implemented in `src/planner/selfplay.py`; it is retained for reference, not yet
the revised V2 training system.

## Current limits

This remains an **in-process coordination prototype**. A single coordinator implements
the priority sequence; state and decision broadcasts are log events, not peer-to-peer
network messages. It does not yet implement a decentralized consensus protocol.

The evaluator uses Manhattan distance and one-step greedy decisions. It can stall or
reject useful detours around obstacles and other robots; it does not guarantee task
completion for every solvable map or prevent every cooperative deadlock. Agents may
occupy source and destination cells because those cells are service locations, not obstacles.

Joint-action UCT and PUCT and a warm-started policy-value CNN run through the same simulator.
Legacy self-play is implemented, but robust curriculum learning and decentralized
agreement are not. Learned world models, physical robot control, communication faults,
and real-time sensing remain future development stages.

## Development direction

The proposed path toward the decentralized Edge-AI objective is documented in
[docs/ROADMAP.md](docs/ROADMAP.md). V2 stabilizes the simulator and replaces BFS with A* as the principal expert before
introducing a new curriculum, model, training pipeline, and decentralized agreement.

CI runs lint, formatting, unit and animation tests, and both demo entry points on
Python 3.11 and 3.14.
