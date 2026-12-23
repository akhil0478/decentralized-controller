# V2 — C4 exploratory continuation

C4 is the next curriculum level after two-agent C3. It covers the exhaustive
2×2 universe with two agents and two or three blocks. The user's request to
move on authorizes an exploratory C4 run from the recovered C3 model; it is
not a declaration of C3 mastery. The previous C3 full-universe result was
878/880 successful and 876/880 optimal.

## Protocol

- Warm start from the development-selected C3 recovery epoch 35, verified
  against its checksum, original split plan, and checkpoint metadata.
- Keep the same CNN architecture (28,808 parameters), authoritative transition,
  action masks, exact full optimal-action labels and unconditional optimal-joint
  objective. No MCTS, self-play, communication, or centralized primary decoder.
- Train all 78,840 C4 training state/time records once per epoch; add 30% replay
  sampled from C1–C3 training partitions with the existing seeded schedule.
  This is 33,789 replay records per epoch, approximately one third per prior
  level. Validation and test layouts never participate in training; validation
  participates in checkpoint selection and test does not.
- Adam with a fresh optimizer, learning rate 0.001, batch size 128, seed 19,
  discount 0.99 and value coefficient 1.0. The lower learning rate is a
  deliberate stability-oriented choice after the C3 optimization spike,
  not a controlled learning-rate comparison.
- Eight full epochs for this bounded pilot. Judge the model on measured
  performance, not on an assumption that eight epochs guarantee convergence.
- Save and evaluate every epoch, including the warm start (epoch zero).
  Select the checkpoint by the existing development rank: total failures
  across C1–C4, then total nonoptimal completions, then negative C4 validation
  independent-optimal accuracy, then C4 raw value MSE. Epoch zero is eligible
  so a harmful continuation cannot automatically replace the original model.
- Freeze checkpoint selection before evaluating the historical test partition.
  Independently evaluate all four levels with both independent masked argmax
  and legal-joint argmax as a diagnostic. All legal transitions use the
  existing authoritative simulator. The exhaustive total aggregates disjoint
  layout partitions; this accounting is tested against full-universe rollouts.
- Keep the strict gate (100% completion, at least 95% optimal, no illegal
  joint actions) and earlier-level retention. This explicit experiment
  override does not change the standard curriculum trainer or authorize C5.
- The C4 test records are excluded from training, but their 2×2 layout group
  has already been examined in C1–C3. Do not claim a completely fresh layout
  generalization test.

## Reproduce

```bash
python -m src.planner.experiment_c4 \
  --dataset outputs/v2/curriculum-m3-seed19 \
  --matched outputs/v2/m5-c3-objective-seed19 \
  --recovery outputs/v2/m5-c3-epoch-recovery-seed19 \
  --output outputs/v2/m5-c4-pilot-repeat \
  --epochs 8 --learning-rate .001 --allow-unmastered-c3
```

Use a new output directory. Without the explicit override, the experiment
rejects a failed source mastery gate. The original strict sequential command
remains unchanged.

## Results

The eight-epoch pilot completed 7,040 optimizer updates. Epoch 8 was selected
using development results, not test results. The complete C4 dataset contains
113,880 state/time records (78,840 train, 17,520 validation, 17,520 test).
Exhaustive rollouts start from every solvable nonterminal physical state at
horizon 16; their denominators are therefore different from the record counts.

### Independent masked argmax

| C4 partition | States | Warm-start success | Warm-start optimal | Epoch 8 success | Epoch 8 optimal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 12,608 | 10,612 | 7,720 | 12,608 | 12,608 |
| Validation | 3,120 | 2,292 | 1,232 | 2,748 | 2,748 |
| Historical test | 3,120 | 2,908 | 2,318 | 2,358 | 2,282 |
| Full universe | 18,848 | 15,812 | 11,270 | 17,714 | 17,638 |

Overall success increased from 83.89% to 93.98%; optimal completion rose from
59.79% to 93.58%. Development (train + validation) optimal completion rose
from 8,952/15,728 to 15,356/15,728 (97.63%). This is not mastery or evidence
of equivalent held-out improvement: historical-test success fell from 93.21%
to 75.58%, historical-test optimal completion fell from 74.29% to 73.14%, and
validation value MSE rose from 0.09228 to 0.14717. The model fits its training
layouts much better than its reserved layouts.

Of the 1,134 remaining C4 independent failures, 1,102 involved two agents
proposing actions that would enter the same cell and 32 involved simultaneous
pickups exceeding the source inventory. These are rejected proposals, not
executed illegal transitions. Another 76 completed tasks took longer than
their optimal makespan.

### Retention and coordination diagnostic

| Level | Solvable nonterminal states | Warm-start independent optimal | Epoch 8 independent success | Epoch 8 independent optimal | Epoch 8 legal-joint optimal | Independent gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| C1 | 272 | 272 | 272 | 272 | 272 | Pass |
| C2 | 4,352 | 4,352 | 4,352 | 4,352 | 4,352 | Pass |
| C3 | 880 | 876 | 864 | 864 | 880 | Fail |
| C4 | 18,848 | 11,270 | 17,714 | 17,638 | 18,232 | Fail |

Legal-joint argmax completes all 18,848 C4 states, with 96.73% optimal
completion and zero illegal actions. It likewise completes every C3 state
optimally. This diagnostic selects the highest-scoring legal joint action,
not each agent's action independently; it is not the primary decentralized
mastery result or a PUCT result. C1/C2 retain perfect independent scores,
but C3 regresses from 876 optimal completions to 864 and has 16 illegal
proposals. The unchanged combined independent mastery gate fails, and C5 is
not automatically authorized. A single seed cannot establish comparative
robustness, and another run should not use the historical test for selection.

### Artifacts and verification

All artifacts are in `outputs/v2/m5-c4-pilot-seed19/`:

- `epoch-008.pt`: selected checkpoint; epoch 0–8 checkpoints are retained.
- `report.json`: full partition metrics, failures, diagnostics and gates.
- `selection.json`, `history.json`, `configuration.json`: selection,
  learning history and protocol.
- `split_plan.json`: reproducible group split.
- `learning_curves.png`: six-panel training and evaluation plot.

Validation: 137 ML-environment unit tests passed; the core environment ran
135 tests with 57 dependency-related skips. Ruff checks and formatting
passed. SHA-256 verification confirmed that all 186 pre-existing output
files were unchanged.
