# V2 — C6 exploratory two-agent continuation

The user's explicit request to continue authorizes an exploratory C6 training
run from the development-selected C5 epoch 8. C3–C5 do not pass the original
mastery gate. This is not certified progression, and the standard sequential
trainer and previous checkpoints are not overwritten.

## Dataset and correctness

C6 covers two agents, one to three blocks, and zero to three obstacles on 3×3
grids. Retain all 16 original oriented C6 pilot layouts and their split
assignments. Use the original seeded layout pools, adding deterministic
orientations until training has at least four open symmetry groups and two
groups per obstacle count (1–3), and validation/test have at least one group
per count (0–3). Existing groups and orientations are retained. All common
C1–C5 and C7 group assignments remain unchanged.

For each selected layout and block count, build the closed graph of every
valid physical configuration with actual legal forward transitions, and obtain
exact remaining distances and all optimal actions via reverse-graph search.
C6 has many distinct block ID and stack-order arrangements that the network
cannot distinguish. For each class with the same oriented layout, ordered
agent positions and carrying flags, total block count and stack height:

- Verify every physical member has the same goal condition, exact distance,
  teacher status, complete optimal action set, and each legal joint action
  leads to the same successor observation class. Thus no action compatibility
  distinction is lost by merging these equivalent observations.
- Independently solve **every class representative** with A*, verify its first
  action and exact cost, and replay any returned plan through the simulator.
  All 1,033 original sampled records were also checked against the exact labels.
  This is not an independent A* run for every labeled block identity.
- Keep H48 records for every physical state, plus 0, 4, 8, 16 and 32 records
  for one representative per class. Use one representative per class/time in
  C6 fitting and probability diagnostics. Retain physical-state counts in
  policy rollouts by weighting equivalent rollouts by class membership.
  The regression test compares weighted results to direct physical rollouts
  for independent and legal-joint decoders on an actual exact graph.
- All rejected joint proposals remain rejected; no repair or coordination
  mechanism is introduced into the independent policy executor.

| Partition | Oriented layouts | Symmetry groups | Physical configurations | Observation classes | Saved records | Unique fitting/diagnostic inputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 10 | 10 | 41,888 | 13,056 | 107,168 | 78,336 |
| Validation | 7 | 6 | 25,564 | 7,968 | 65,404 | 47,808 |
| Test | 6 | 5 | 23,254 | 7,248 | 59,494 | 43,488 |
| Total | 23 | 21 | 90,706 | 28,272 | 232,066 | 169,632 |

All 90,706 physical configurations were classified, with 6,258 proven
unsolvable and 84,448 solved (including already terminal). All solvable
nonterminal states have exact distance at most 13, within the fixed H48
rollout horizon inherited from C5. This is exact coverage within the selected
oriented layouts, **not exhaustive coverage of all 3×3 layouts**. Its validation
and test partitions contain group-disjoint layouts. Some groups may have already
been measured in C5; therefore do not call these independently fresh geometry
tests. None of the reserved group records were used for training or checkpoint
selection.

## Training

- Same 28,808-parameter CNN, unconditional optimal-joint probability loss,
  masked logits and raw value MSE; gamma 0.99 and value coefficient 1.
- Fresh Adam optimizer with learning rate 0.001, batch size 128 and seed 19.
  Three open-only C6 epochs then five mixed-obstacle epochs. Previous levels
  C1–C5 supply 30% replay, balanced among the five old levels.
- C1–C4 retain their H16 rollout convention; C5 and C6 use H48. Primary
  evaluation is independent masked argmax; the legal-joint decoder is only
  a coordination diagnostic, not the decentralized execution policy.
- Every epoch, including the warm start, is saved. Select by total physical
  development failures across all six levels, then total nonoptimal
  completions, negative C6 unique-input validation optimal-action accuracy
  and validation value MSE. Freeze before any test evaluation.
- The original success = 100%, optimal completion ≥ 95%, illegal proposals = 0
  gate is not weakened. C6's selected-layout gate does not certify global
  mastery even if passed. C7 is not authorized automatically.

## Reproduce

```bash
python -m src.planner.c6_dataset \
  --source outputs/v2/curriculum-m3-seed19 \
  --source-plan outputs/v2/m5-c5-pilot-seed19/prior_split_plan.json \
  --c5-plan outputs/v2/m5-c5-pilot-seed19/c5_split_plan.json \
  --output outputs/v2/c6-exact-layouts-repeat

python -m src.planner.experiment_c6 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --expanded-c5 outputs/v2/c5-exact-layouts-seed19 \
  --expanded-c6 outputs/v2/c6-exact-layouts-repeat \
  --source outputs/v2/m5-c5-pilot-seed19 \
  --output outputs/v2/m5-c6-pilot-repeat \
  --open-epochs 3 --mixed-epochs 5 --learning-rate .001 --allow-unmastered-c5
```

Use new output directories. The explicit experimental override is required
because C5 global mastery has not been certified.

## Results

The complete eight-epoch run performed 5,767 optimizer updates. Epoch 4 was selected (earlier than the final epoch) because it minimized combined development failures.

| Partition | Solvable nonterminal roots | Warm-start success | Warm-start optimal | Selected success | Selected optimal | Selected legal-joint optimal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 33,114 | 16,370 | 14,420 | 33,092 | 33,006 | 33,028 |
| Validation | 22,236 | 12,748 | 11,730 | 14,668 | 13,816 | 17,672 |
| Test | 18,496 | 9,510 | 8,044 | 10,834 | 9,096 | 11,304 |
| Full | 73,846 | 38,628 | 34,194 | 58,594 | 55,918 | 62,004 |

Independent full-universe (selected-layout) success changed from 52.31% to 79.35%; optimal completion changed from 46.30% to 75.72%.
The selected legal-joint decoder completes 69,120/73,846 (93.60%) and achieves 62,004 optimal completions (83.96%), with 0 illegal proposals. This is a diagnostic, not independent execution.
Training optimal completion was 99.67%, validation optimal completion 62.13%, and reserved-test optimal completion 49.18% (warm-start test 43.49%). The reserved layouts still show substantial generalization error; the training split dominates the aggregate counts.

Independent failures: {'deadline': 1564, 'illegal_independent_joint': 13688}. Illegal proposal breakdown: {'Agents swap cells in the same timestep': 2136, 'Not enough source blocks for simultaneous pickups': 826, 'Two agents enter the same cell': 10726}.

### Selected C6 results by obstacle count

| Obstacles | Solvable nonterminal roots | Independent success | Independent optimal | Legal-joint optimal |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 39,168 | 33,928 | 32,854 | 35,334 |
| 1 | 15,232 | 13,164 | 12,594 | 14,038 |
| 2 | 11,016 | 7,748 | 6,960 | 7,704 |
| 3 | 8,430 | 3,754 | 3,510 | 4,928 |

### Retention

| Level | Physical roots | Before optimal | Selected success | Selected optimal |
| --- | ---: | ---: | ---: | ---: |
| C1 | 272 | 272 | 272 | 272 |
| C2 | 4,352 | 4,352 | 4,352 | 4,352 |
| C3 | 880 | 866 | 862 | 858 |
| C4 | 18,848 | 17,728 | 18,248 | 17,776 |
| C5 | 19,890 | 18,534 | 18,837 | 18,693 |

C1–C4 gate: False; C5 selected-layout gate: False; C6 selected-layout gate: False. Global C6 mastery is not established. C7 is not automatically authorized.
Unique-input validation value MSE changed from 0.067940 to 0.041341.

Artifacts: `outputs/v2/c6-exact-layouts-seed19/` and `outputs/v2/m5-c6-pilot-seed19/`.
Selected checkpoint: `epoch-004.pt`; all nine checkpoints, `report.json`, `history.json`, `selection.json` and learning curves are retained.

Verification: 147 ML tests passed, 145 core tests ran (64 dependency-related skips), focused weighted-rollout tests passed, and the expansion regenerated byte-for-byte from a different hash seed. Ruff checks and formatting passed.
All 239 prior output files match their pre-run SHA-256 checksums.
