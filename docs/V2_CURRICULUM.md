# V2 Milestone 3 — Expert curriculum and dataset

Implemented on `research/curriculum-expert-v2`, without changing the simulator,
legacy neural architecture, models or prior experiment outputs. There is no new
CNN training in this milestone.

## Generate and verify

From the repository root using Python 3.11 or newer (no PyTorch required):

```bash
python -m src.planner.expert_dataset generate \
  --output outputs/v2/curriculum-m3-repeat \
  --levels C1 C2 C3 C4 C5 C6 C7 \
  --seed 19 --max-states 30000
python -m src.planner.expert_dataset verify \
  --output outputs/v2/curriculum-m3-repeat
python -m unittest tests.test_curriculum -v
```

The actual first run is stored locally in
`outputs/v2/curriculum-m3-seed19/`. Every run must use a new output directory;
generation refuses to overwrite an existing directory. A manifest is written
only at the end of successful generation. The data and manifest are
deterministic for the same seed, configuration and runtime; compressed files
omit gzip timestamps and filenames and have SHA-256 checksums. The integration
tests reproduce a small run byte-for-byte and deliberately exhaust an A* budget.

The default command (no `--levels`) only generates C1–C4. C5–C7 are explicit
sampled pilot levels, not automatic advancement through training. Optional C8
(4×4) and C9 (initial 5×5 pilot) are selectable but were not generated for the
delivered dataset. The generator supports increasing pilot size with
`--samples-per-stratum`. No generated dataset by itself certifies mastery.

## Curriculum definitions

| Level | Grid | Agents | Total blocks | Coverage |
| --- | --- | --- | --- | --- |
| C1 | 2×2 | 1 | 0–1 | Exhaustive |
| C2 | 2×2 | 1 | 2–3 | Exhaustive |
| C3 | 2×2 | 2 | 0–1 | Exhaustive |
| C4 | 2×2 | 2 | 2–3 | Exhaustive |
| C5 | 3×3 | 1 | 1–3 | Open maps, then 1–2 obstacles |
| C6 | 3×3 | 2 | 1–3 | Open maps, then 1–3 obstacles |
| C7 | 3×3 | 3 | 1–3 | Open maps, then obstacles and congestion |
| C8 | 4×4 | 1–3 | 1–4 | Optional sampled pilot |
| C9 | 5×5 | 1–3 | 1–4 | Optional starting larger-grid pilot |

C1–C4 enumerate every valid assignment of positions, source, destination,
obstacles, carrying status, source stock, delivered blocks, block identities
and contiguous stack ordering using consecutive IDs. Previous velocity and
absolute timestep are deliberately excluded from the task identity because the
current transition rules are independent of them. We do not claim to enumerate
arbitrary numerical IDs or irrelevant historical velocities.

For each layout, agent count and block count, the teacher builds actual forward
legal transitions, inverts the adjacency lists, and runs multi-source BFS from
every successful terminal. Unreachable vertices are proven unsolvable within
the closed finite graph. All legal actions with successor distance exactly
one less than the current exact distance form the complete optimal action set.
Every enumerated state is independently checked with A*; successful A* paths
are replayed through the authoritative simulator.

For larger maps, the teacher runs A* with a 30,000-configuration search budget
(default), saves each returned exact trajectory, and replays it through the
simulator. All suffix costs are exact under time-independent unit joint-action
cost rules. It also solves new states obtained by legal random walks, valid
partially completed snapshots, clustered agent arrangements, perturbations of
expert decisions and alternative pickups. A pickup alternative is only
classified as bad when the resulting exact solution cost increases or the
successor is proven unsolvable.

## Data layout and schema

Each generated level has three gzip-compressed newline-delimited JSON files:

```
C1/train.jsonl.gz
C1/validation.jsonl.gz
C1/test.jsonl.gz
...
C5/train.episodes.jsonl.gz
...
manifest.json
```

The sampled levels also include complete trajectory/attempt logs in the
`*.episodes.jsonl.gz` files. A log contains the initial configuration, joint
actions in chronological order, teacher outcome, exact cost (if known), search
counts, origin, parent/alternative-action metadata, and record references.
The manifest records coverage counts, budgets, seeds, per-level splits,
origins, outcomes, and SHA-256 checksums of all compressed datasets.

Each training record has a schema version, level, partition, layout ID,
canonical layout-group ID, origin, episode ID, label-provenance episode ID,
random seed, full configuration including block IDs and carrier/stack
assignments, resource counts, remaining time, exact remaining steps if known,
teacher status, value/policy enable flags, value target, unconstrained optimal
joint-action set, and selected expert joint action. Joint actions are maps
from stringified agent IDs to primitive action names. Use
`decode_state(record)` and `decode_action(action)` to reconstruct them.

State IDs hash the canonical serialization of the task snapshot;
record IDs hash the state ID and remaining time. Duplicate sampled state/time
records are deduplicated. If an initially unknown label is independently proven
by a different episode, its exact supervision is recovered with the proof
episode ID; the original budget-exhausted attempt remains in the logs.

- `SOLVED_OPTIMAL`: exact `optimal_remaining_steps` is known.
- `PROVEN_UNSOLVABLE`: no successful continuation exists; value is zero.
- `BUDGET_EXCEEDED`: exact distance and value are null, and both target enable
  flags are false. No zero-value or successful expert policy is invented.

`complete_optimal_action_set` is true for exhaustive records; sampled
nonterminal solved states store one verified optimal joint action and mark
their set incomplete. For terminal or proven-unsolvable states the set is
empty and complete. **Training must consult the enable flags**, not treat a
nonempty unconstrained optimal action set as policy supervision when time is
insufficient. `selected_expert_joint_action` is null whenever policy is disabled.

For the exhaustive dataset every configuration is paired with the same fixed
remaining-time horizons (0, 2, 4, 8, 16). For 3×3 sampled episodes, initial
horizons are 4 and 32, decrementing once per action until each deadline, with
additional zero-horizon snapshots at each decision and terminal. No horizon
is derived from the expert solution length. Optional larger pilots use 8 and
64. All records use gamma = 0.99. Successful continuations within the budget
have value gamma raised to exact remaining joint timesteps; completed tasks
have value 1 even at time zero; known deadline-infeasible and unsolvable states
have value 0. Only feasible, unfinished states receive policy supervision.

## Splits and mastery

Layout IDs identify oriented source, destination and obstacles. Layout-group
IDs canonicalize all eight grid rotations/reflections (with service roles
preserved). A seeded split assigns entire groups to train, validation or test.
Each episode and all its recovery states inherit the same layout-group
partition, including across curriculum levels. Sampled open and obstructed
pools are separately partitioned before sampling, and each sampling stratum
contains one base episode per split, phase, agent count and block count in this
pilot.

The 2×2 universe has only seven symmetry groups, so state counts are uneven
across group-level partitions. Do not claim an IID state-level 70/15/15 split.
All three splits can later be evaluated together for exhaustive mastery, but
training on the union and measuring it again is a mastery test, not a held-out
generalization result. Preserve separate held-out results before any full-universe
mastery training. No model or automatic mastery promotion is implemented here.

## Verified dataset coverage — seed 19

| Level | Unique states | State/time records | Solvable states (including completed) | Proven unsolvable | Unknown states | Policy-enabled records | Maximum optimal steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 576 | 2,880 | 560 | 16 | 0 | 968 | 4 |
| C2 | 5,760 | 28,800 | 5,504 | 256 | 0 | 12,096 | 12 |
| C3 | 1,560 | 7,800 | 1,504 | 56 | 0 | 3,304 | 4 |
| C4 | 22,776 | 113,880 | 21,344 | 1,432 | 0 | 60,232 | 8 |
| C5 | 224 | 869 | 224 | 0 | 0 | 432 | 13 |
| C6 | 335 | 1,033 | 325 | 10 | 0 | 461 | 8 |
| C7 | 435 | 1,243 | 420 | 15 | 0 | 568 | 26 |
| Total | 31,666 | 156,505 | 29,881 | 1,785 | 0 | 78,061 | 26 |

Of these, C1–C4 alone contain 30,672 exact configurations and 153,360
state/time records. All 28,912 solvable states have exact distance labels, and
14,528 states have more than one optimal joint action. The maximum optimum in
the exhaustive universe is 12 timesteps, so the fixed 16-step horizon covers
all solvable roots. The five horizons provide 76,600 policy-enabled examples
and 76,760 value-only examples. Across all levels, 46,303 records are solvable
without a deadline but infeasible at their given remaining time; 4,717 unique
states are successful terminal states. All 156,505 records have known value
labels in this run.

| Partition | C1–C4 records | C5–C7 records | All records |
| --- | ---: | ---: | ---: |
| Train | 124,480 | 1,065 | 125,545 |
| Validation | 24,000 | 1,017 | 25,017 |
| Test | 4,880 | 1,063 | 5,943 |

The 3×3 pilot contains 272 A* attempts: 245 optimal trajectories and 27
proven-unsolvable attempts. The attempt distribution is 54 initial states,
54 random partial snapshots, 54 legal random walks, 49 expert perturbations,
36 congestion arrangements, and 25 alternative pickups. Thirteen of the pickup
alternatives were certified worse than the original expert continuation or
unsolvable. Attempts and unique states are different quantities because
episodes have multiple decisions and overlapping configurations. Unknown
budget labels were exercised in separate forced-exhaustion integration tests.

A full saved-data verification checks file hashes, reconstructs records,
validates IDs, labels, horizons, action legality, duplicate records,
layout-group separation and replay/provenance of sampled trajectories. The
dataset has 30 compressed files (about 12.8 MB of compressed data), with the
manifest kept in the same directory. No past output was overwritten.

Local verification results: all 156,505 records passed validation, covering 40
distinct symmetry groups across all levels without cross-split leakage. A full
second generation in a separate process with a different Python hash seed
produced an identical manifest and byte-identical compressed files. All 96
automated tests passed with PyTorch; Python 3.11 core tests passed with the
16 expected optional dependency skips. Ruff lint and formatting passed. SHA-256
checks confirmed all 72 pre-existing historical output files remained unchanged.
Remote CI has not yet been verified for these changes.

## Next milestone

Build the agent-specific nine-channel shared CNN in Milestone 4. Dataset loading
and tensor batching should honor the schema and loss enable flags above.
Milestone 5 should train one curriculum level at a time and separately measure
mastery and held-out performance before advancing. These are not part of
Milestone 3.
