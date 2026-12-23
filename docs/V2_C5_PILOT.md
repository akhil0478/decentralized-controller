# V2 — C5 exploratory continuation

The explicit request to continue to C5 permits an exploratory 3×3 run from the
development-selected C4 epoch 8. It does not declare C3/C4 mastered or change
the original independent mastery criteria. All earlier run files are retained.

## Scope and exact dataset expansion

C5 has one agent, one to three blocks, and zero, one or two obstacles.
The original C5 pilot provided 869 state/time records (288 train, 248
validation, 333 test). Its nonterminal optimal-action sets were incomplete,
so they were unsuitable for the unconditional optimal-joint loss without
additional exact supervision. Its sampled trajectories were not closed under
arbitrary legal policy actions, so the exhaustive rollout evaluator could
not directly use them.

The independent C5 expansion keeps every original oriented C5 layout and
uses the same deterministic 3×3 open and obstructed layout pools and their
original group-level partitions. All open canonical symmetry groups are
represented (two orientations per group where available); for each of one
and two obstacles, select six train, three validation and three test groups.
Preserve all original orientations, and add deterministic orientations until
there are at least two per selected group where available. Group assignment
is not fitted to any CNN performance. Groups shared with the existing
curriculum must keep their original split, including C6/C7.

For each selected orientation and each block count, enumerate all physical
states (including block IDs, carrying and stack order). Construct legal
forward transitions and exact reverse-graph labels. Independently check
every state with A* and replay its solution through the simulator. Confirm
the 869 original sampled labels are consistent with the exact labels.
All optimal first actions, not only one teacher decision, are available.
Each state is paired with remaining-time values 0, 4, 8, 16, 32 and 48.
The fixed rollout horizon 48 was chosen conservatively before training to
cover the selected layout universe; verify that all exact distances fit.

| Partition | Layouts | Symmetry groups | Unique configurations | Records |
| --- | ---: | ---: | ---: | ---: |
| Train | 44 | 22 | 15,480 | 92,880 |
| Validation | 15 | 7 | 5,031 | 30,186 |
| Test | 14 | 7 | 4,644 | 27,864 |
| Total | 73 | 36 | 25,155 | 150,930 |

Every selected state is solvable in this expansion (including terminals);
the maximum exact distance is 26, and deadline-infeasible states still
supply zero-value supervision. No 3×3 proven-unsolvable layouts were selected,
so this does not establish performance on disconnected 3×3 tasks.
Exhaustive coverage within these orientations is not exhaustive coverage
of every 3×3 layout. Physical states that differ only by block identities
or stack order can have identical network encodings, as in C1–C4.

## Training protocol

- Start from the checksum-verified C4 selected checkpoint, with the recorded
  source dataset and split plan. Keep the shared 28,808-parameter CNN, masks,
  unconditional optimal-joint objective and value targets unchanged.
- Fresh Adam optimizer, learning rate 0.001, seed 19, batch size 128,
  gamma 0.99, value-loss coefficient 1.0, one CPU thread. These are pilot
  protocol choices, not results of a new hyperparameter comparison.
- Three epochs on open C5 training layouts; five epochs on all C5 training
  layouts, preserving open-layout exposure. Train all eligible current
  records per epoch with 30% earlier-level replay, balanced across C1–C4.
- Preserve C1–C4 at fixed H16 and evaluate the expanded C5 at fixed H48,
  starting from every known-solvable nonterminal physical configuration
  within the selected layouts. For C5 a single agent has no joint-action
  compatibility constraint; legal masked argmax is also legal-joint argmax.
- Every epoch (including epoch zero) is checkpointed. Use the original
  aggregate development rank across all five levels (total failed, then
  nonoptimal completions, then negative C5 validation optimal action
  accuracy, then C5 validation value MSE). Validation participates in
  selection, test does not. Freeze the selected checkpoint before any
  test evaluation. C1–C4 test groups are historical; C5 reserved layouts
  have not participated in model fitting or selection.
- Report independent rollout counts separately for train/validation/test
  and by obstacle count. Report prior-level independent and legal-joint
  retention. Keep 100% success, at least 95% optimal completion and zero
  illegal actions as the selected-layout gate. Even if it passes, it is
  not proof of global C5 mastery, and C6 is not automatically authorized.

## Reproduce

From the repository root, use new directories:

```bash
python -m src.planner.c5_dataset \
  --source outputs/v2/curriculum-m3-seed19 \
  --source-plan outputs/v2/m5-c4-pilot-seed19/split_plan.json \
  --output outputs/v2/c5-exact-layouts-repeat

python -m src.planner.experiment_c5 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --expanded outputs/v2/c5-exact-layouts-repeat \
  --source outputs/v2/m5-c4-pilot-seed19 \
  --output outputs/v2/m5-c5-pilot-repeat \
  --open-epochs 3 --mixed-epochs 5 --learning-rate .001 --allow-unmastered-c4
```

The strict sequential trainer is unchanged in scope. The exploratory C5
command requires explicit authorization if the prior mastery gate failed.

## Results

Epoch 8 was selected after 6,747 optimizer updates. The full saved report
was recovered after the local workspace reconnected.

| Partition | Solvable nonterminal roots | Warm-start success | Warm-start optimal | Selected success | Selected optimal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 12,240 | 5,462 | 4,920 | 12,240 | 12,240 |
| Validation | 3,978 | 2,025 | 1,822 | 3,251 | 3,105 |
| Test | 3,672 | 2,497 | 2,288 | 3,452 | 3,189 |
| Total | 19,890 | 9,984 | 9,030 | 18,943 | 18,534 |

Full independent success improved from 50.20% to 95.24%, and optimal
completion from 45.40% to 93.18%. Test optimal completion improved to
86.85%; validation optimal completion was 78.05%. All 947 unfinished C5
rollouts hit the deadline; none proposed an illegal action. Earlier
levels C1 and C2 retained perfect completion (272/272 and 4,352/4,352).
C3 achieved 866/880 optimal and C4 achieved 17,728/18,848 optimal;
neither recovered the strict gate. Consequently C5 also fails the
selected-layout gate, and automatic C6 is not authorized.

Actual dataset: `outputs/v2/c5-exact-layouts-seed19/`.
Actual training run: `outputs/v2/m5-c5-pilot-seed19/` (selected
`epoch-008.pt`, `report.json`, `history.json`, `learning_curves.png`).
The explicit subsequent request to continue experimentally is documented
in [V2_C6_PILOT.md](V2_C6_PILOT.md).
