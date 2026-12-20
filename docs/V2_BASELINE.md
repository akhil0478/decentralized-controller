# V2 simulator and exact-expert baseline

This is the Milestone 1 stabilization baseline, with the A* expert implemented
early. No V2 CNN training or new curriculum generation is performed here.

## Reproduce

From the repository root, with Python 3.11+:

```bash
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python scripts/benchmark_v2.py --include-mcts --output outputs/v2/baseline-repeat.json
```

Install `requirements-dev.txt` for lint and rendering tests and
`requirements-ml.txt` for legacy CNN/self-play tests. Exact search and the
benchmark do not require PyTorch or Matplotlib. The JSON file records scenario
coordinates, search budgets, counts, movement, waits, delivery outcomes, and
latency. Output paths must be fresh; historical outputs are not overwritten.
The initial run is stored locally in `outputs/v2/baseline-2026-12-20.json`
(ignored by Git, as are all experiment outputs).

## A* objective and lower bound

One joint action costs one timestep, regardless of the number of concurrently
moving agents. A* prioritizes configurations by g + h, where g is the elapsed
number of joint actions and h is a lower bound on the remaining makespan. Its
configuration key includes the agents, positions, carried block IDs, inventory,
stack levels, and layout. The clock and previous velocity do not affect legal
transitions under the current simulator rules.

Multi-source obstacle-aware distance fields give the minimum movement distance
from each traversable cell to a cell adjacent to the source or destination, called
D_S and D_D. Let L be the minimum movement distance between those service
regions, B the remaining source blocks, and N the number of agents.

- Carrying bound: the maximum D_D + 1 over carriers (zero when none).
- Schedule bound: an empty agent cannot finish its next source delivery earlier
  than D_S + L + 2, accounting for pickup and drop. A loaded agent must first
  deliver its carried block, then return to the source and deliver another block,
  requiring at least D_D + 1 + 2L + 2. Every subsequent source delivery by the
  same agent needs at least 2L + 2 additional timesteps. Merge these optimistic
  schedules across agents and take the B-th delivery time.
- Workload bound: ceil((sum of carrier minimum delivery costs + B*(L+2))/N).
  At most N individual actions can occur per joint timestep; the bound excludes
  empty repositioning and many other necessary actions.

The maximum of these lower bounds is still admissible. All bounds relax
agent-agent interference, so they cannot overestimate completion time. Infinite
static distances may prove impossibility; finite bounds do not prove solvability.
A* does not force pickups, drop waits, prune detours, or exclude moves into
simultaneously vacated cells. It tracks best costs and permits reopening, and
only returns a successful plan when the goal is popped. The first such goal is
optimal under the unit joint-action cost. An explicit budget exception is not
a proof of unsolvability.

The independent reverse-graph oracle enumerates the valid 2×2 configurations
for one or two agents, zero to three blocks, every distinct source/destination
pair, every obstacle subset excluding service cells, and every valid carried
or stacked assignment. The solver and heuristic were checked on **30,672**
configurations: 28,912 solvable, 1,760 unsolvable. Every returned plan was
replayed through the transition function. All exact costs and unreachable
classifications matched; no admissibility violations were observed.

A separate 3×3 regression proves optional pickup matters: source (2,3),
destination (1,1), obstacles (1,2) and (3,3), agents at (1,3) and (2,1), one
block. The optimum is four timesteps, but the best continuation after any
immediate pickup requires five. Directional pruning and compulsory pickups are
therefore excluded.

## Measured results (20 December 2026)

Exact search state budget: 30,000 distinct configurations. Online controllers:
48 joint timesteps, UCT/PUCT 64 simulations per decision, depth 16, discount 0.99,
heuristic leaf evaluation and default uniform joint prior for PUCT. These are
fixed low-budget comparisons, not tuned competitive performance tests.

| Scenario | Optimal steps (both exact solvers) | A* expanded | BFS expanded | Greedy steps | UCT steps | PUCT steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×2 zero blocks | 0 | 0 | 0 | 0 | 0 | 0 |
| 2×2 one agent | 2 | 2 | 4 | 2 | 2 | 2 |
| 2×2 two agents, two blocks | 2 | 2 | 14 | 2 | 2 | 48 |
| 3×3 one agent | 5 | 5 | 15 | 5 | 5 | 5 |
| 4×4 one block | 6 | 6 | 610 | 6 | 48 | 40 |
| 4×4 two blocks | 6 | 6 | 1,063 | 6 | 48 | Fail |
| 4×4 detour | 14 | 14 | 22 | Fail | 14 | 14 |
| 5×5 wall, near starts | 8 | 11 | 1,923 | 8 | Fail | Fail |
| 5×5 wall, split starts | 14 | 17 | 2,709 | 14 | Fail | Fail |
| 5×5 corridor | 8 | 17 | 193 | Fail | 10 | Fail |
| 3×3 disconnected | Unsolvable | 0 | 1 | Fail | Fail | Fail |
| 2×2 joint congestion | Unsolvable | 2 | 2 | Fail | Fail | Fail |

A* and BFS agree on all 12 scenarios, including both unsolvable cases.
A* expands 82 search states in total versus BFS's 6,556 (98.75% fewer).
On the ten solvable cases, greedy and UCT each complete eight, and PUCT completes
six. Failures are retained. Online algorithms are not given the expert plan or
an optimality certificate. The original 7×7 greedy scenario still completes four
deliveries in 39 steps. Exact search is not benchmarked on that larger default
scenario; exhaustive joint branching can still be expensive.

## Stabilization and compatibility

- Simulator recomputes every accepted successor using its own transition rules.
  A planner cannot bypass them by submitting a fabricated state.
- Joint legality rejects missing or extra agents and invalid action objects.
- UCT, PUCT, CNN-guided search and legacy self-play share the absolute episode
  deadline. Successful terminal values are 1; nonterminal deadline values are
  0; backup discounts once per joint edge. No intermediate reward was added.
- Movement costs in search logs use the actual selected joint action.
- Legacy CNN checkpoint validation is stricter; historical models remain
  readable. Legacy warm-start training now defaults to A* and preserves an
  explicit BFS option. New results use fresh files.
- Core tests run without PyTorch, and optional CNN and self-play tests run in
  the ML dependency job. Headless visualization is tested with Matplotlib.

Local verification: 87 tests passed in Python 3.14 with PyTorch and Matplotlib;
the Python 3.14 core environment with Matplotlib passed with 13 ML skips;
Python 3.11 without optional dependencies passed with ML/rendering skips.
Ruff lint and formatting, dependency consistency, both CLI demos, and a small
legacy self-play smoke run also passed. The smoke run only exercises the training
pipeline; it is not evidence of learning improvement. SHA-256 checks confirmed
all 71 pre-existing historical output and archive files remained identical.

This establishes a reproducible software baseline, not a guarantee of general
learned cooperation. The existing CNN and self-play architecture remains V1;
V2 data generation, architecture, learning, and decentralized agreement are not
implemented by this milestone. Local tests do not certify the remote CI run.
