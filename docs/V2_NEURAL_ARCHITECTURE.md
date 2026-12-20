# V2 Milestone 4 — Agent-specific policy/value CNN

Implemented on `research/curriculum-expert-v2`. This is a **new, untrained**
architecture. No optimizer steps, curriculum advancement, search integration,
or V1 model changes were performed. The previous five-channel CNN, training
and self-play implementations in `neural.py`, `training.py`, and `selfplay.py`
remain available as V1 baselines.

## Nine spatial channels

Coordinates follow the simulator: position (x,y) maps to tensor [y-1,x-1].

| Index (zero based) | Channel |
| ---: | --- |
| 0 | Obstacles |
| 1 | Source |
| 2 | Destination |
| 3 | All empty agents |
| 4 | All carrying agents |
| 5 | Static source-distance field |
| 6 | Static destination-distance field |
| 7 | Current (ego) agent if empty |
| 8 | Current (ego) agent if carrying |

Each agent gets the same first seven channels and exactly one spatial marker
in the final two channels. The global view has both ego channels zero.
The distance fields are the same obstacle-aware, other-agent-occupancy-relaxed
fields used by A*. The source field measures moves to a legal pickup position
and the destination field to a legal drop position, not movement to service
cell centers. Reachable distances are divided by grid_size² - 1, an upper bound
on any finite shortest simple path. Unreachable cells, including obstacles,
use -1. The obstacle channel disambiguates obstacles and disconnected free
cells. Distance zero exists at service-adjacent positions; no infinity enters
the model.

There is deliberately no numerical agent ID input. Sorted agent IDs map the
policy rows back to real agents, but renumbering IDs only permutes the
corresponding policy rows. Carrying block identities, stack order and old
velocities are omitted from the network because the physical task and
unit-time movement rules do not depend on those identities. That reduction
is not a claim that the CNN uniquely represents every simulator record.
In particular, a perfectly symmetric situation may still require
coordination/tie-breaking beyond independent policy predictions.

## Scalar inputs

Seven scalar features are identical for all views of one world. The scales
are fixed, not per-state fractions; values above 1 are permitted.

| Feature | Divide by |
| --- | ---: |
| Grid size | 8 |
| Agent count | 4 |
| Total blocks | 4 |
| Source blocks remaining | 4 |
| Carrying agents | 4 |
| Delivered blocks | 4 |
| Remaining joint timesteps | 64 |

This preserves actual counts and distinguishes different total inventories
with the same completed fraction. The time feature comes only from the
execution budget, not the expert's optimal remaining steps.

## Architecture and tensor shapes

```
N agent-conditioned views (N × 9 × H × W)
1 ego-free view             (9 × H × W)
                  |
        Same convolutional trunk
           Conv2d(9,32,3,padding=1), ReLU
           Conv2d(32,32,3,padding=1), ReLU
           Conv2d(32,32,3,padding=1), ReLU
                  |
          +-------+--------+
          |                |
      Ego features      Ego-free features
      local 32          pooled 32
      pooled 32         scalars 7
      scalars 7             |
          |                 |
      Linear(71,64)     Linear(39,64)
         ReLU              ReLU
      Linear(64,7)      Linear(64,1), sigmoid
          |                 |
     7 raw logits      1 global team value
       per agent        per world
```

Default parameter counts:

| Component | Trainable parameters |
| --- | ---: |
| Shared convolutions | 21,120 |
| Shared policy head | 5,063 |
| Global value head | 2,625 |
| Total | 28,808 |

The convolutions are applied in a single batched pass to N ego views plus
the ego-free view, with the same trainable weights for every view. The policy
head gathers the spatial features at each agent's actual cell, combines them
with global mean-pooled features of that ego view and the common scalars,
and emits seven **raw logits** in simulator action order:
UP, DOWN, LEFT, RIGHT, WAIT, PICKUP, DROP. There is no softmax, action
mask, or policy loss inside the model. The finalized masking and supervision
are intentionally delegated to Milestone 5.

The team-value head uses global mean pooling of the separate ego-free spatial
features plus the same scalars, regardless of agent of interest. The model
itself zeros the value view's ego channels, in addition to the encoder.
There is one shared value prediction per world, not one value per agent.

`PolicyValueOutput.raw_values` is the differentiable sigmoid output for
future value supervision (including terminal training examples).
`PolicyValueOutput.values` additionally enforces exact execution/search
semantics: goal = 1, unfinished at remaining time zero = 0, otherwise the
sigmoid output. Goal takes precedence at the deadline. An unfinished
positive-horizon world proven unsolvable by the expert is not an automatic
terminal override; the network needs to learn its zero target.

No fixed-size spatial flatten is used. In the batch API, B = number of
worlds, N = agents per world; the inputs and outputs are:

| Tensor | Shape |
| --- | --- |
| `batch.policy_grids` | [B, N, 9, H, W] |
| `batch.global_grids` | [B, 9, H, W] |
| `batch.features` | [B, 7] |
| `batch.positions` | [B, N, 2] |
| `output.policy_logits` | [B, N, 7] |
| `output.raw_values`, `output.values` | [B] |

Collate equal grid sizes and agent counts; a different batch can use a
different N and grid size without changing model parameters. No padded cells
enter the global pooling computation.

## API for Milestone 5

```python
from src.planner.expert_dataset import decode_state, iter_rows
from src.planner.neural_v2 import AgentPolicyValueCNN, collate_states, encode_state
from pathlib import Path

records = iter_rows(Path("outputs/v2/curriculum-m3-seed19/C1/train.jsonl.gz"))
examples = [next(records) for _ in range(8)]
batch = collate_states([encode_state(decode_state(row), row["remaining_time"]) for row in examples])
model = AgentPolicyValueCNN()
output = model(batch)
print(output.policy_logits.shape)  # [8, 1, 7]
print(output.values.shape)  # [8]
```

For the later expert loss, the policy logits must be masked against full
legal joint actions before softmax (illegal logits set to -inf, legal logits
unchanged). Apply policy targets only to records with
`policy_target_enabled`; apply value supervision to the trainable
`raw_values` only for records with `value_target_enabled`. Do not use the
exact terminal override as the differentiable value output. No loss or
optimizer is introduced by this milestone.

## Versioned checkpoint

The V2 checkpoint has encoding version 2, its own architecture identifier
and architecture version 1, channel and feature ordering, normalizers,
distance sentinel/coordinate conventions, convolution structure, hidden
width, action order, discount, metadata and a float32 state dictionary.
Loading requires compatible metadata and finite shape-compatible parameters;
the loader uses CPU weights-only loading. V1 and V2 readers reject each
other's checkpoints. Saves use a new path and refuse to overwrite files;
model initialization during load preserves the CPU RNG.

The locally generated artifact, **not a trained policy**, is
`outputs/v2/m4-untrained-seed19.pt`. It contains the random initialization
for seed 19 and metadata `training_status: untrained_random_initialization`.
The documentation and tests are tracked by Git; experiment artifacts remain
under the ignored `outputs/` directory.

## Verification and reproduction

From the repository root with the optional PyTorch dependencies installed:

```bash
python -m unittest tests.test_neural_v2 -v
python scripts/verify_neural_v2.py
python scripts/verify_neural_v2.py \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --output outputs/v2/m4-repeat-report.json \
  --checkpoint-output outputs/v2/m4-repeat-untrained.pt
```

The full architecture audit used CPU, one PyTorch computation thread, seed 19,
and batches of up to 128 worlds. It validated saved dataset checksums and ran
forward inference on every record without training or accessing target outcomes
as neural inputs. Results in `outputs/v2/m4-architecture-report-seed19.json`:

| Check | Result |
| --- | ---: |
| Expert state/time records evaluated | 156,505 |
| Agent-specific views evaluated | 281,704 |
| Exact successful-terminal records | 23,266 |
| Exact unfinished timeout records | 26,949 |
| Number of grid sizes in representative tests | 4 (2, 3, 5, 7) |
| Incompatible/nonfinite outputs | 0 |
| Checkpoint round-trip | Bit-identical predictions |
| Model weights changed by audit | No |
| Initial full audit time on local machine | 9.71 s |

Tests also verify exact channel coordinates, coherent empty/carrying and ego
markers, finite disconnected fields, absolute inventory normalization, mixed
shape rejection, raw policy logits, ID renumbering equivariance, value-ego
independence, gradient flow to every convolution layer and both heads,
dataset decoding, checkpoint metadata validation and refusal to overwrite.
These tests establish representation and model correctness, not useful
cooperation or generalization. Learning is a separate milestone.

Local regression verification: 109 tests passed with PyTorch, including 13
new V2-specific tests. Python 3.11 core discovery passed with 29 expected
optional ML/rendering skips. All 103 pre-existing historical output files
(including the full Milestone 3 dataset and V1 models) remained byte-identical
by SHA-256. A final repeated audit returned the same counts and identical
untrained checkpoint weights. Remote CI has not yet been run for these changes.
