# V2 Milestone 5 — Masked expert supervision

Branch: `research/curriculum-expert-v2`. This milestone trains the unchanged
28,808-parameter V2 CNN through supervised imitation of the exact curriculum
labels, not self-play, MCTS, or PUCT. No V1 code, simulator rules, expert labels,
or earlier checkpoints are replaced. The training command accepts exhaustive
levels C1–C4 in order; C5–C7 pilot datasets cannot certify exhaustive mastery.

## Reproduce

From the repository root, with the ML requirements installed and the Milestone 3
dataset generated:

```bash
python -m unittest tests.test_imitation_v2 -v
python -m src.planner.training_v2 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --output outputs/v2/m5-repeat \
  --levels C1 C2 C3 C4 --epochs 80 --batch-size 128 \
  --eval-every 10 --seed 19 --compare
```

The output directory must not exist. The default CPU training uses one PyTorch
thread, Adam at 0.002, one value-loss coefficient, and 30% previous-level replay
(70% current-level). Each earlier level receives an equal share of the replay
budget, sampling with replacement only when necessary. All current-level records
are visited once per epoch, with shape-homogeneous minibatches and seeded order.
Each target-mode comparison begins at identical weights and uses identical sample
schedules. Hard, soft and joint are compared at C1 and C3; C2/C4 inherit the
selected objective. No sampling weights or over-sampling of pickup/drop cases
were applied.

## Dataset partition correction

The original Milestone 3 seed-19 layout partition placed the single disconnected
2×2 layout group in test. For C1–C4 it had zero policy-supervised records; there
was no held-out policy accuracy to measure. Before any model fitting, the loader
checks every manifest file size and SHA-256 checksum, scans group coverage and
builds a separate split mapping shared by all four levels. It exchanges:

- Original test group `fc169166934ea608fa2dcd5ace4f9a71415e676c4f0457fabfa2572bb7e072ce`
  (no policy labels) → train.
- Lexicographically first original training group with valid policy examples at
  all four levels,
  `14e340ce0f4d06c86df2ac0205f6335e630b62474d3adc868f52cccd447861d3`
  → test.

Validation and all other group assignments remain unchanged. No physical state,
time variant, or rotated/reflected layout group crosses splits. Original
datasets remain read-only. The new test split is connected; it does not exercise
the original disconnected unsolvable states. Those are still supervised for value
in training. Treat the revised split as a new evaluation protocol, not a result
directly comparable against the original split. The plan is saved as
`split_plan.json` with manifest digest and coverage counts.

## Supervised objective

For every state, enumerate all legal simultaneous joint actions using the
authoritative simulator. Agent i's mask is the union of its actions across
these legal tuples. A movement into another agent's currently occupied cell can
be legal if that agent leaves concurrently. A sequential commitment mask would
incorrectly exclude such actions.

For each raw logit z(i,a), keep it exactly if supported by at least one legal
joint action and replace it with negative infinity otherwise. Apply log-softmax
only after masking. Illegal actions have zero probability and zero policy
gradient with respect to their raw logits.

The three compared training modes:

1. **Hard:** cross-entropy against the first verified optimal full joint action's
   individual components. Mean over agents, then over policy-enabled states.
2. **Soft:** uniform distribution over the complete optimal joint set, marginalized
   into independent per-agent probability targets. Cross-entropy against each
   marginal, with the same agent/state averaging.
3. **Joint:** score every fully legal joint tuple by the sum of corresponding
   per-agent masked log probabilities. Normalize over those legal tuples only.
   Cross-entropy against a uniform distribution over the complete optimal joint
   set, divided by fleet size and averaged over policy-enabled states. This does
   not add a new network head and does not imply independent action compatibility.

The implementation avoids multiplying zero target probabilities by negative
infinity. Soft and joint supervision reject incomplete optimal action sets.
With one agent, soft and joint objectives are mathematically equivalent.

The value head predicts one raw scalar per world. Discount gamma = 0.99. A
proved solvable state with exact distance d and remaining time h has value
gamma^d if d ≤ h; otherwise 0. Terminal completed states have value 1;
proven-unsolvable states have value 0. Budget-exceeded states have unknown
value, not a fabricated zero. Policy supervision requires an unfinished, known
solvable state with enough time for an optimal solution. Mean squared error is
computed only on known *raw* value predictions (including terminal and timeout
records); it does not train on the model's forced execution overrides.
The combined loss is policy cross-entropy + lambda × value MSE.

## Evaluation and promotion

Each run performs a separate tiny fixed-H16 training-only overfit check using
one representative per selected primitive action and known goal/unsolvable
value labels. Its weights are discarded before curriculum training. Deadline
and unknown-target gradients are covered by unit tests and the full dataset.
The tiny check requires exact selected-action accuracy and raw value MSE below
0.005.

Validation is unweighted. Every epoch reports decision and value metrics,
including pickup/drop/wait legal eligibility, required-action recall,
suboptimal eligible-action selection, pickup competition and adjacency
congestion. Balanced H16 diagnostic subsets sample equal counts of required
versus never-optimal eligible actions (or competition/congestion versus their
complements); missing strata are reported as unavailable. These subsets are
not used to fit or rank checkpoints.

- Identify the best validation checkpoint by optimal-joint accuracy, then raw
  value MSE, then policy loss.
- Identify the best mastery checkpoint by failed and nonoptimal completions
  across all current and earlier train+validation states, then validation
  optimal-joint accuracy and raw value MSE.
- Save last, best validation, and best mastery checkpoints separately with
  architecture, seed, dataset checksum, split, optimizer, objective and
  validation metadata.
- Choose the mode/checkpoint **before** evaluating the held-out test split.
  No test result is used in model or epoch selection.
- At H16, independently choose masked argmax actions for every agent. Execute
  only an authoritative legal action; conflicting independent decisions count
  as failures (not repaired via coordination). Run from every known-solvable,
  unfinished state with exact remaining distance ≤ 16.
- Also report a distinct legal-joint product argmax decoder. It performs no
  lookahead, and its results cannot substitute for independent mastery.
- Permit advancement only at 100% independent completion and at least 95%
  optimal completion across each exhaustive level, including all earlier levels.
  The full-universe gate includes the test split and is a promotion decision,
  not training feedback.

Outputs: `split_plan.json`, `tiny_overfit.json`, per-level/per-mode
`metrics.json` and three checkpoints, per-level `evaluation.json` and
`selected_checkpoint.pt`, and final `report.json`. A selected checkpoint at
a failed mastery gate is diagnostic, not authorized for the next curriculum
stage. All generated outputs are locally ignored by Git.

## Actual run

Run: `outputs/v2/m5-seed19-run1/`. Seed 19, 80 epochs per candidate,
batch size 128, one CPU thread. The complete training pipeline executed, but
the curriculum is **blocked at C3**. C4 and larger levels were not trained.

The first smoke check mixed H0 and short positive horizons and reached 100%
selected-action accuracy but value MSE 0.12561 after 400 updates. The tiny
overfit test was revised to use a fixed H16 and structurally different known
goal/unsolvable examples, so it tests basic representational/training capacity
separately from deadline calibration. On the eight-example fixed-H16 test,
selected-action accuracy rose from 50% to 100%, with final raw value MSE
0.000338 after 60 updates. The full curriculum still includes all deadline
records and raw deadline supervision was independently unit tested.

| Stage | Selected objective | Best mastery epoch | Independent completions | Exact optimal completions | Gate |
| --- | --- | ---: | ---: | ---: | --- |
| C1 | Joint | 80 | 272/272 | 272/272 | Pass |
| C2 | Joint | 40 | 4352/4352 | 4352/4352 | Pass |
| C3 | Soft | 80 | 800/880 (90.91%) | 800/880 (90.91%) | Fail |
| C4 | — | — | Not trained | Not trained | Blocked |

At C2 selection, C1 retained 272/272 optimal completions. At C3 selection,
both C1 and C2 retained all optimal completions, but earlier raw value MSE
regressed (C2 validation 0.000445 → 0.049157). This means policy retention is
not equivalent to value retention.

| Stage selected checkpoint | Validation optimal-joint accuracy before → after | Validation raw value MSE before → after |
| --- | ---: | ---: |
| C1 | 59.52% → 100% | 0.226580 → 0.039336 |
| C2 | 100% → 100% | 0.165103 → 0.000445 |
| C3 | 42.42% → 95.45% | 0.000151 → 0.106537 |

For C3, the selected model's train raw value MSE was 0.000192, validation
0.106537 and held-out test 0.120892. This is substantial value generalization
failure. Policy accuracy and value calibration must be examined separately.

### C3 controlled comparison

Each candidate was selected on development (train + validation) mastery with
retention of earlier levels; held-out test was then evaluated only for the
chosen soft model. Post-training diagnostics use the frozen candidate weights.

| Objective | Epoch | Validation optimal-joint decisions | Development independent mastery | Development legal-joint mastery |
| --- | ---: | ---: | ---: | ---: |
| Hard | 80 | 74.24% | 652/736 (88.59%) | 734/736 (99.73%) |
| Soft | 80 | 95.45% | 682/736 (92.66%) | 720/736 (97.83%) |
| Joint | 20 | 46.97% | 294/736 (39.95%) | 736/736 (100%) |

The joint objective can assign high scores to both agents' conflicting actions:
it is normalized over *legal* joint tuples, so does not require independent
argmax decisions to form a legal tuple. It is therefore effective with a legal
joint decoder on development but not with independent execution. No test result
for that alternative was used or measured for model selection.

For the chosen soft model:

- Held-out C3: 118/144 exact-optimal completions (81.94%); legal-joint decoder
  144/144. Held-out per-record independent joint decision accuracy 84.09%.
- Full C3 independent: 64 rollouts failed immediately upon an incompatible
  proposal (40 same-cell collisions, 24 simultaneous pickups for insufficient
  stock); 16 expired without completion. No illegal action was executed.
- Full C3 legal-joint decoder: 864/880 (98.18%) optimal completions, with 16
  timeouts and zero illegal actions. Not a pass under the required independent
  mastery gate.
- Held-out pickup/drop required-action recall was 100% each, but required WAIT
  recall only 62.5% over all policy-enabled horizons. Training pickup-competition
  optimal independent joint rate was 0/80 vs legal-joint 80/80. Thus good
  individual action accuracy is not sufficient for coordinated execution.

The results show an independent coordination failure and value overfitting,
not a masking defect. Do not automatically train C4, deploy the C3 checkpoint,
or start search-guided imitation as if C3 were mastered. The next research
iteration should use development-only coordination diagnostics, a consistent
joint tie-breaking target or a coordination-aware execution protocol, and
explicit value validation/retention. Reserve a fresh untouched test group for
any new candidate selection after this report.

Reproduce the frozen-model diagnostics without retraining:

```bash
python -m src.planner.diagnose_v2 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --run outputs/v2/m5-seed19-run1 \
  --output outputs/v2/m5-seed19-run1/diagnostics-repeat.json
```

Actual diagnostics are in `post_training_diagnostics.json`, including
balanced subsets, per-split rollouts, exact legality rejection reasons and
development comparisons. All 24 generated checkpoint files remain local.
The C2 `selected_checkpoint.pt` is the last gate-approved model; C3's selected
checkpoint is retained as an experimental failure for future analysis.

Verification: 119 ML-enabled tests passed (10 new tests); Python 3.11
core-only discovery passed 117 tests with 39 optional-dependency skips.
Ruff lint and formatting passed. The 105 files in the pre-existing outputs
directory were checked against pre-training SHA-256 hashes; all were unchanged.


## Follow-up

The matched unconditional optimal joint probability objective experiment is documented
in [V2_C3_OBJECTIVE.md](V2_C3_OBJECTIVE.md). The results above remain the original run.
