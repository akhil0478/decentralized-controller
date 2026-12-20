# Planner development roadmap

## V2: curriculum-based expert learning

Development follows the revised curriculum/expert specification. Preserve V1
checkpoints, reports and reproducible references. Work on an independent branch
(`research/curriculum-expert-v2`) before reviewing any merge into main.

1. **Stabilize the simulator and baselines.** Enforce authoritative legal transitions
   independently of planner proposals; retain all seven actions, optional pickups,
   simultaneous unit time costs, terminal/deadline values and the 0.99 default
   discount. Verify optional dependencies and deterministic regression cases.
2. **Optimal A* expert.** Implemented early at the user's request, using static
   obstacle-aware distance fields and admissible makespan lower bounds, preserving
   BFS as an independent reference. The fixed benchmark and exhaustive 2×2 oracle
   verification are documented in [V2_BASELINE.md](V2_BASELINE.md). Further,
   broader validation and scalability measurements should precede large data runs.
3. **Curriculum and expert dataset.** Implemented and verified locally: exact
   reverse-graph enumeration for C1–C4, with every state independently checked
   against A*, and sampled A* recovery episodes for C5–C7. See
   [V2_CURRICULUM.md](V2_CURRICULUM.md) for coverage, data schema, and reproduction.
   Generating later-level pilot data does not authorize training advancement.
4. **Agent-specific model.** Implemented and verified locally: nine-channel ego
   views, shared three-layer convolutional trunk, raw seven-action policy head,
   ego-independent global value head, and V2 checkpoint metadata. See
   [V2_NEURAL_ARCHITECTURE.md](V2_NEURAL_ARCHITECTURE.md). No training yet.
5. **Masked expert supervision.** Set illegal logits to negative infinity before
   softmax, leaving legal logits unchanged; learn policy and value under the new
   expert dataset, compare expert target modes, evaluate held-out tasks, and
   enforce strict curriculum and retention gates. See
   [V2_SUPERVISED_TRAINING.md](V2_SUPERVISED_TRAINING.md). Implementation and
   the first measured run are complete; C1/C2 passed, but C3 failed independent
   mastery (800/880 optimal), so C4 and Milestone 6 remain blocked.
Later milestones follow the detailed V2 specification for search-guided learning,
evaluation and decentralized cooperation; this page summarizes only the first five.

Milestones 6 onward are future work: the retained five-channel model, training and
self-play modules are V1 references, not implementations of the V2 curriculum.

## Original V1 roadmap (historical context)


The current implementation provides a deterministic transition model, safety checks,
an interchangeable evaluator, and replayable simulation traces. The remaining work
should be validated in small stages; the abstract's intended architecture is not yet
an implemented distributed controller.

## 1. Establish measurable planning baselines

Create fixed scenarios for obstacle detours, narrow corridors, competing service
locations, unreachable goals, different fleet sizes, and different block counts.
Compare completion rate, makespan, movement count, waiting, and planning latency.
Keep failed cases as benchmarks rather than removing them to improve reported results.

Add obstacle-aware shortest-path distances and a planner interface so greedy planning
and joint-action search use identical simulator rules. Keep legal-action enumeration
and transition validation authoritative. Demonstrate improvement on solvable detours
without regressing replay determinism or collision safety.

## 2. Separate proposals from agreement

Have each agent generate a local ranked action list (initially top three). Construct
candidate joint actions, reject conflicts using the exact safety rules, and select one
joint action for simultaneous execution. Measure candidate pruning against exhaustive
small-grid enumeration so local top-three pruning does not silently hide every solution.

## 3. Introduce peer-to-peer communication

Define versioned messages with agent IDs, timestep IDs, self-state, candidate proposals,
and a deterministic state digest. Reconstruct the shared snapshot at every peer.
Specify agreement, duplicate handling, timeout behavior, and safe waiting when snapshots
or decisions disagree. Test delay, reordering, missing messages, and agent failure in the
simulator before using separate processes or robots.

## 4. Add learned policy and value guidance

Generate cooperative self-play data with deterministic seeds and separate training,
validation, and held-out scenarios. Train policy/value estimates to guide candidate
ranking. Compare against the fixed baselines and report failures as well as successes.
Learned scores must never bypass exact legality checks.

## 5. Evaluate decentralized PUCT

Implement bounded-depth PUCT first in one process, then exchange branch statistics
between peers. Specify shared action encoding, visit accounting, synchronization, and
agreement on the final joint action. Compare search quality and message overhead with
the same compute and communication budgets.

## 6. Move toward robot integration

Add a robot adapter (for example, ROS), measured execution feedback, localization
uncertainty, and interruption/replanning. Discrete collision safety alone is insufficient
for physical motion: validate timing, footprints, and a separate emergency-stop path.

Each milestone should end with a reproducible demo, documented limits, and a tested
commit. Push completed checkpoints with their actual timestamps. GitHub currently
requires pull requests before changes can enter `main`.
