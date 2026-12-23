# V2 Milestone 5 — C3 unconditional optimal-joint probability

This controlled experiment changes only the policy objective. It preserves the
existing 28,808-parameter shared CNN, simulator, expert labels, legality masks,
value supervision, optimizer, training budget, replay and independent execution.
No communication, new heads, centralized primary decoder, PUCT, MCTS, or
self-play are introduced.

## Objective

Let (p_i(a_i | s)) be agent i's masked softmax probability. The mask is
derived from the complete set of simulator-legal simultaneous actions, not
only optimal actions. Individually illegal logits are replaced with negative
infinity; legal logits are untouched.

    q(a | s) = product_i p_i(a_i | s)
    Z(s) = sum_{a in complete optimal joint set} q(a | s)
    L_policy(s) = -log Z(s)

The implementation uses masked log-softmax, gathers the log probabilities for
each full joint action, **sums** over agents, and computes negative logsumexp over
the optimal tuples. A tuple contributes exactly once. Padded tuples receive
negative infinity before logsumexp. The loss is averaged over supervised worlds,
not over agents or the number of optimal actions. There is no legal-joint
renormalization. Both incompatible and merely suboptimal actions reduce Z.

The loader/packer verifies complete expert targets, distinct full tuples and
membership in the simulator-legal joint set. Tensor checks reject malformed
shapes, indices, masks, types, devices, duplicate tuples and nonfinite losses.
Terminal, impossible, deadline-infeasible and budget-exceeded policy targets
remain excluded; known raw value targets retain the existing MSE supervision.
Lambda remains 1.0.

The former hard, soft marginal and conditional joint objectives remain
available. The former losses averaged per agent; this objective does not.
A two-agent state's policy term therefore has a different numerical scale from
the one-agent replay terms. This is an inherent consequence of the proposed
objective rather than an additional hyperparameter change. Gradient norms
and shared-layer policy/value cosine are measured to characterize it.

For two actions per agent (pickup/wait), with exactly one pickup optimal,
uniform predictions give Z=0.5 and loss ln(2). Complementary 0.99/0.01
predictions give Z=0.9802; two 0.99 pickup predictions give Z=0.0198.
At the uniform symmetric point the projected policy gradient is zero, but
the projected logit Hessian eigenvalues are -0.5 and +0.5. This is a strict
saddle in that unrestricted logit example, not a guarantee that the shared
CNN will reach a coordinated optimum.

## Controlled protocol

Run from the exact original C2 mastery-approved checkpoint, not from either
failed C3 checkpoint. The original split plan is verified byte-for-content
against an independently reconstructed checksum-checked plan. Fixed settings:
seed 19, Adam 0.002, 80 epochs per candidate, 128 batch, 30% earlier-level
replay, 0.99 discount, value coefficient 1, horizon 16, one CPU thread.
Both candidates use the same seeded training schedule; gradient
instrumentation observes separately differentiated losses without updating
weights. The original soft baseline runs again, rather than being compared only
with its previously reported results.

```bash
python -m src.planner.experiment_c3 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --prior-run outputs/v2/m5-seed19-run1 \
  --output outputs/v2/m5-c3-objective-repeat
```

Epoch zero is saved for both modes. Fixed train and validation probability
diagnostics, and both development rollout decoders, are evaluated every epoch.
C1/C2 development mastery and value retention are evaluated at epoch zero,
one, each multiple of ten and final epoch. These same historical selection
epochs are used for selecting the best checkpoint: minimize failed rollouts
across C1/C2/C3 development; then nonoptimal rollouts; then maximize C3 validation
independent optimal joint decision accuracy; then minimize validation raw
value MSE. Epoch zero is a reference, not a selection candidate. All selection
is frozen in `selection.json` before historical test evaluation of either
candidate. Each periodic checkpoint, best mastery and last model is saved to
a new immutable path. C4 is never started by this experiment.

Metrics include mean/median/minimum and quantiles of optimal joint mass,
20-bin absolute-magnitude histograms on [0,1], legal suboptimal and illegal
mass, policy entropy, sufficient independent argmax certificate, both policy
losses, value MSE and signed/absolute error quantiles, calibration bins,
optimizer updates, whole-model gradient norms and shared convolution gradient
cosine. The certificate uses a small numerical margin and is diagnostic only.
At the selected checkpoints, reports contain per-policy-record probabilities
and predicted/exact value pairs for all three splits. The old soft run's
validation and rollout histories are compared numerically against the rerun.

Post-training logit geometry (historical development failure examples only):

```bash
python -m src.planner.c3_objective_diagnostics \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --prior-run outputs/v2/m5-seed19-run1 \
  --run outputs/v2/m5-c3-objective-repeat \
  --output outputs/v2/m5-c3-objective-repeat/logit_geometry.json
```

The small Hessian is computed only over the legal action logits, then projected
onto the zero-sum subspace for each agent. The gradient norm must be near zero
before negative curvature is evidence for a stationary saddle. This is not a
CNN parameter-space Hessian or a proof that parameter-space optimization is
unimpeded.

## Fresh confirmation limitation

There are precisely seven 2×2 dihedral layout groups in the existing exhaustive
C1–C3 universe. Five were used for training/replay, one for validation/selection
and one for the previously reported historical test. There is no untouched
group in the existing universe. The initial comparison deliberately uses the
unchanged split as requested; its test results are historical comparison,
not independent fresh confirmation.

A clean follow-up design is to pre-register a new group-level split and
restart from random initialization at C1 (do not use the C2 warm-start from
this experiment). Reserve an entire connected layout group in all C1–C3
levels, a different connected group for selection, and assign the other five
to training/replay. Freeze training settings and selection rules before the
run, record group IDs and checksums, never use the reserved group even in
pretraining or replay, and evaluate once after freezing the selected model.
Use multiple pre-registered group folds/seeds to assess sensitivity, with the
same partition for both objectives in each fold. This gives clean
out-of-training evaluations of newly trained weights but cannot erase
previous knowledge of the finite benchmark. Truly novel 3×3 layouts can
provide additional external generalization evidence, not replace the
required exhaustive 2×2 mastery test. No C4 promotion is authorized by the
current matched experiment alone.

## Results

The actual matched run is `outputs/v2/m5-c3-objective-seed19/`.
Both candidates used 4,960 optimizer updates (62 per epoch) and selected
epoch 80 using the original periodic development rank. The baseline reproduced
**exactly**: zero recorded differences in per-epoch training policy loss,
validation accuracy or value MSE; all periodic rollout counts matched, and
all selected checkpoint tensors were bitwise identical to the prior soft run.

| Split (C3) | Soft optimal independent rollouts | Optimal-joint independent rollouts |
| --- | ---: | ---: |
| Train | 546/592 (92.23%) | 592/592 (100%) |
| Validation | 136/144 (94.44%) | 140/144 (97.22%) |
| Development combined | 682/736 (92.66%) | 732/736 (99.46%) |
| Historical test | 118/144 (81.94%) | 142/144 (98.61%) |
| Full universe | 800/880 (90.91%) | 874/880 (99.32%) |
| Full legal-joint decoder | 864/880 (98.18%) | 878/880 (99.77%) |

All completed rollouts were optimal. Independent failures fell from 80 to 6
(92.5% relative reduction), but the original gate still fails at the selected
matched checkpoint: 100% completion and zero incompatibilities remain mandatory.

| Full universe failure | Soft | Optimal joint |
| --- | ---: | ---: |
| Same destination cell | 40 | 0 |
| Simultaneous pickup, insufficient stock | 24 | 4 |
| Deadline | 16 | 2 |

All six residual trajectories were traced. The four validation failures are
two physical cases with agent-order permutations: both agents try PICKUP for a
single source block. Both historical test failures are permutations of a
single physical case; both agents choose WAIT at every one of the 16 steps
despite two equally optimal movement/wait alternatives. No illegal actions were
executed. The legal-joint decoder repairs the four pickup incompatibilities
but cannot fix the repeated waits.

### Probability diagnostics (selected checkpoints)

| Split / metric | Soft | Optimal joint |
| --- | ---: | ---: |
| Train mean optimal mass | 0.916771 | 0.999997 |
| Train illegal mass | 0.066789 | 0.000002 |
| Validation mean optimal mass | 0.912974 | 0.977232 |
| Validation legal suboptimal mass | 0.042241 | 0.000033 |
| Validation illegal mass | 0.044786 | 0.022734 |
| Validation median optimal mass | 0.999280 | 1.000000 |
| Validation minimum optimal mass | 0.203437 | 0.000012 |
| Validation argmax optimal joint accuracy | 95.45% | 97.73% |
| Validation sufficient argmax certificate | 90.91% | 97.73% |
| Validation unconditional optimal NLL | 0.125618 | 0.245159 |
| Historical test mean optimal mass | 0.848823 | 0.983606 |
| Historical test illegal mass | 0.151058 | 0.002471 |

The new objective substantially increases optimal joint mass and improves
actual independent execution, especially in conflict states. But validation
unconditional NLL worsens because four confidently wrong states have tiny
optimal mass; mean probability improvement does not imply mean negative log
probability improvement. The trained policy is substantially more peaked
(validation individual entropy 0.01183 versus 0.13939). The marginalized soft
cross-entropy diagnostic is higher (1.04015 versus 0.55543), consistent with the
new objective allowing commitment to any one optimal joint combination rather
than requiring reproduction of uniform expert marginals.

### Value generalization and optimization

| Validation raw value MSE | C2 warm start | Soft selected | Optimal joint selected |
| --- | ---: | ---: | ---: |
| C1 | 0.000169 | 0.045177 | 0.003454 |
| C2 | 0.000445 | 0.049157 | 0.006477 |
| C3 | 0.000151 | 0.106537 | 0.012317 |

Both candidates retain all 272/272 C1 and 4352/4352 C2 optimal root completions.
The new value head generalizes much better than the soft baseline on C3
(historical test MSE 0.009193 vs 0.120892), but deteriorates relative to the
warm start and has worse train C3 MSE (0.015389 vs 0.000192). No value mastery
claim is made.

Policy-gradient norm was 1.526 at the new objective's first epoch and
0.00005595 at epoch 80, while the value-gradient norm was 0.01392 at epoch 80.
These are means across optimizer minibatches. Near-zero average whole-CNN
training policy gradient is consistent with near-perfect training mass.
Shared-gradient mean cosine at epoch 80 was -0.00386, not evidence of strong
systematic opposition. The remaining development failures are confidently
wrong predictions, not stationary symmetric legal-logit points:
projected gradient norms 1.093–1.203, minimum Hessian eigenvalues -0.699 to
-0.369. Negative curvature alone does not establish a saddle here.
The full model parameter-space landscape remains unknown.

At epochs 33–35 the new objective briefly reached 736/736 optimal development
rollouts. These were not original periodic selection epochs and had no saved
weights or C1/C2 retention measurement. At epoch 36 development completion
fell to 660/736 (640 optimally) and the mean policy gradient norm spiked from
0.000762 to 1.125; value gradient norm also increased. This is observed
optimization instability, not proof of its cause. The last 40 epochs
plateaued at 732/736. It motivates a separate deterministic checkpoint
recovery, and potentially a pre-registered learning-rate or value-weight
ablation if further work is requested. No optimizer change was introduced into
the matched experiment.

### Artifacts

- `report.json`: both frozen candidates, complete evaluations and baseline replay verification.
- `selection.json`, `configuration.json`, `split_plan.json`: candidate selection and provenance.
- `soft/metrics.json`, `optimal_joint/metrics.json`: all 81 epoch measurements.
- `logit_geometry.json`: projected Hessians and all six residual traces.
- `learning_curves.png`, `loss_and_retention.png`, `final_comparison.png`,
  `optimizer_diagnostics.png`, `value_calibration.png`: plotted diagnostics.
- Both candidates' epoch 0/1/10…80, last and selected checkpoints.

### Separate exploratory checkpoint recovery

Because intermediate development mastery was observed, a deterministic replay
of the proposed objective from the C2 warm start recovers all three
development-perfect epochs (33, 34 and 35). It verifies bitwise equality of
all preceding periodic weights, measures C1/C2 retention, and selects with the
same development rank. It does not change or replace the initial controlled
experiment. Historical test evaluation occurs after freezing the recovery
selection; it is not fresh generalization.

```bash
python -m src.planner.recover_c3 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --original outputs/v2/m5-c3-objective-seed19 \
  --output outputs/v2/m5-c3-epoch-recovery-repeat
```

Actual recovery: `outputs/v2/m5-c3-epoch-recovery-seed19/`.
Weights were bitwise equal at epochs 1, 10, 20 and 30. Recovered epochs
33, 34 and 35 all achieved 736/736 C3 development optimal rollouts and
perfect C1/C2 development retention. Epoch 35 was frozen (lowest validation
value MSE among the three: 0.015910); no alternate recovered candidate was
evaluated on the historical test.

| Evaluation | Matched optimal joint (epoch 80) | Recovered (epoch 35) |
| --- | ---: | ---: |
| C1 independent optimal | 272/272 | 272/272 |
| C2 independent optimal | 4352/4352 | 4352/4352 |
| C3 training optimal | 592/592 | 592/592 |
| C3 validation optimal | 140/144 | 144/144 |
| C3 historical test success | 142/144 | 142/144 |
| C3 historical test optimal | 142/144 | 140/144 |
| C3 full success | 874/880 | 878/880 |
| C3 full optimal | 874/880 | 876/880 |
| C3 legal-joint success | 878/880 | 880/880 |
| C3 legal-joint optimal | 878/880 | 878/880 |

Recovered independent failures are two same-cell conflicts on the historical
test; two additional successful roots took nonoptimal time. All development
states were solved optimally, but the independent gate remains unmet. The
legal-joint decoder is diagnostic only, so 880/880 legal-joint success does not
authorize advancement. C1/C2 value retention at the recovered checkpoint
(validation MSE 0.001374/0.003399) is better than the matched epoch-80 model but
not equal to C2 warm-start calibration. This is exploratory checkpoint recovery,
not an additional matched training trial or independent test confirmation.

The final result supports the new objective but does not authorize C4.
A defensible subsequent experiment would pre-register all-epoch snapshots and
development retention checks, then test a reduced learning rate or value
coefficient separately under a clean retraining split. The evidence suggests
optimization instability and layout generalization are distinct problems; it
does not demonstrate that a new architecture is necessary.

## Verification

- 134 ML-enabled automated tests passed, including 15 new tests.
- Core-only Python discovery ran 132 tests with 54 optional-dependency skips.
- Ruff checks, formatting and Git whitespace checks passed.
- SHA-256 verified every one of 143 historical output files unchanged.
- All experimental artifacts remain under new, Git-ignored output directories.
- No changes were committed or pushed.


