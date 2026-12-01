# RQ3 Phase 1, interventions in the tabular grid world: design

> **Status: approved by Bilal on 2026-11-30.** Nothing here is built yet. Items marked **(Claude's call)** were filled in during design and approved with it. Items marked **(builder's call)** may be settled during implementation and logged in `docs/DECISIONS.md`.

## 1. Intent

RQ3 asks which interventions create capability gain (blueprint §2.6). For the tabular setting the blueprint predicts:

- **Prediction:** with no shared parameters, on-policy training cannot create capability gain. Only imported information can, meaning teacher data or hint states (blueprint §6.4).
- **Contradicted if:** Phase 1 on-policy training gives lasting Δcap.

The goal is to **test that prediction**, not to fill in the blueprint's Target table. It is the Phase 1 half of RQ3; Phase 2 (`docs/report.md`) tested the shared-parameter half. The on-policy arm's curves also give the RQ2 "training dynamics" picture for one algorithm (Δrel and Δcap at each checkpoint, 20 seeds).

Owner: Bilal. Scope agreed on 2026-11-30: one world size, no Q-learning.

## 2. What exists

- **Harness** (`src/capsplit/harness/`): grid task (`tasks/grid.py`), per-prompt tabular grid policy (`policies/tabular_grid.py`), exact backend with the Δrel/Δcap split and H12/H39 labels (D2 reported alongside, F-1), run manifests, `--workers`. The RQ4 grid sweep (5×5, H = 8, 20 seeds, 4 arms, 400 updates) took about 3 minutes with 8 workers.
- **Trainers:** `rloo`, `rl_entropy` (constant entropy bonus), `sft_rl` (SFT for a fraction of the budget, then RL), `hints` (re-rolls groups from a forced demonstration prefix; `hint_when` is `all_fail` or `always`), `none`. All take a prompt subset. The grid policy already supports forced prefixes (`sample(..., prefixes=)`) and `log_prob(..., start=)`, so SFT should run on grids, but it hasn't been run on one.
- **Worlds:** RQ2's W3 (`experiments/rq2_time_to_cross.py`): 5×5, H = 8, walls at rows 1–3 × columns 1–3, exactly 2 correct routes that share only the start and goal cells.
- **What RQ2 already found** (`docs/rq2-time-to-cross.md` §2, P4): under exact PG, a rarer competing route never crossed in the disjoint worlds. With 2 shared moves (W2) it rose temporarily (10–27 × its start) and then collapsed. RQ2-5 records that W2's base also put the rare-route bonus on the shared moves, which moved q₀(common).

**Gaps:** the base recipes plant one favoured route per prompt, not a common route plus a calibrated rare one. `GridTask.demonstrations` returns every shortest route, so teacher data can't be pointed at the rare route. The entropy bonus can't be switched off part way through training. Training logs count successes, not which route succeeded.

## 3. Goals, non-goals, anti-goals

**Goals**
- A verdict on the tabular prediction, with routes that share no cells as the clean case and shared-prefix routes as a covariate (D9).
- A positive control (teacher data) showing that the measurement does see capability gain when one is certain to exist.
- A frozen pre-registration before the main run, as RQ2 and RQ4 did.

**Non-goals**
- Q-learning, exact PG and REINFORCE as separate RQ2 algorithms.
- The 4×4 and 6×6 worlds.
- Anything in Phase 2.

**Anti-goals** (failures even if everything runs)
- **A test that can't fail.** If the rare route is so rare that plain RL never samples it, "no capability gain" is true by construction (the D8 concern). The design sets one q₀ level where the rare route *is* sampled a few times during training (§5.2).
- **Tuning after seeing results.** Worlds, bases, learning rate and thresholds freeze before the main run. Any pilot uses seeds outside the main 20 and never looks at whether the rare route crosses.
- **Changing earlier results.** New parameters default to the old behaviour, and every existing config produces identical output.

## 4. Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. Harness configs** (one JSON config, `python -m capsplit.harness run`) | Reuses the grid task, exact split, labels, manifests, seeds, trainers and report generator. New code is a base recipe and a few trainer parameters | **Chosen** (Bilal, 2026-11-30) |
| B. Standalone script with exact gradients, like `rq2_time_to_cross.py` | Noise-free, but rebuilds measurement, manifests, teacher data and hints | Rejected: duplicates the harness |
| C. Exact PG for the on-policy arm, harness for the interventions | Two pipelines whose numbers must be reconciled | Rejected: little gain for the extra work |

Running on AWS was also considered and rejected: the runs take minutes locally, and the time goes into design, calibration and review.

## 5. Worlds, base and seeds

### 5.1 Worlds

One size: **5×5, H = 8**, start (0, 0), goal (4, 4). This matches RQ2 and RQ4. With H equal to the shortest path length, only shortest routes are correct, and any wasted move fails.

Each layout has a **common** route and a **rare** route that share their first k moves and then split into cells only one route uses:

| Layout | Shared moves k | Construction |
|---|---|---|
| D0 | 0 | RQ2's W3: the two routes share only start and goal |
| D2 | 2 | Walls chosen so the routes share the first 2 moves |
| D4 | 4 | Walls chosen so the routes share the first 4 moves |

Each layout should have exactly 2 correct routes. If a k-layout can't be built that way on 5×5, a few extra background routes with no bonus are allowed; they are listed and their q₀ reported. **(builder's call: the wall sets for D2 and D4; a test checks the route count and k.)**

The policy is `tabular_grid`, with one logit table per prompt, so prompts never affect each other. All layouts and q₀ levels go in one config as separate prompts, all tagged `split: train`, with tags `overlap` (0/2/4) and `q0_level` (seen/unseen).

### 5.2 Base: `grid_rare_route` (new recipe)

Per prompt and seed:

1. Start from Gaussian noise on all logits (std σ, seeded by the run seed), as RQ2's R1 draws did. σ = 0.5 **(Claude's call)**.
2. Add bonus θc to the common route's action at each of its cells, and bisect θc so that **q₀(common) = 0.2**. J₀ then has room to rise, as blueprint §7.3 asks.
3. Add bonus θr **only at the rare route's own cells** (after the split), and bisect θr to the target q₀(rare). The shared cells carry only the common bonus, which avoids RQ2-5's drift. θr may be negative. In D2 and D4 the shared prefix already carries the common bonus, so hitting a low target there needs rare-route moves below uniform. Training sees only the resulting per-step probabilities, not the sign of the bonus, so this is acceptable. The bisection bracket allows negative values, and `info` reports the rare route's per-step probabilities for each layout **(Claude's call)**.
4. Report achieved q₀(common), q₀(rare), J₀, θc, θr, and every background route's q₀ in `info`.

**q₀(rare) levels.** These are set by E, the number of training episodes per prompt (budget × group = 400 × 32 = 12,800):

| Level | Target q₀(rare) | Expected rare samples, q₀ × E, at the base | Role |
|---|---|---|---|
| unseen | 2.3 × 10⁻⁵ | ≈ 0.3 | Rarely sampled: the prediction is close to automatic here |
| seen | 2.3 × 10⁻⁴ | ≈ 3 | Sampled a few times: **the case that can contradict the prediction** |

Both sit far below the reach line c/N = 1/64 ≈ 0.016 at the primary N = 64, c = 1. **(Claude's call: the targets and σ.)** The bisection must hit each target within 1% relative, a validity check.

### 5.3 Seeds

20 seeds (0–19). The seed sets both the base noise draw and the training stream, using the harness's existing separate streams.

**Pilot rules** (seeds 1000–1004, before the freeze) **(Claude's call)**. The pilot may look at:
- q₀ targets and J on the common route, to pick the learning rate;
- whether the **positive-control arm** (`teacher`) crosses at all. They must be able to, or P1 and P2 are void. Checking this doesn't touch the arms under test;
- the number of rare-route samples (not crossings) in the `rloo` arm. Under RLOO the common route rises and the rare route falls, so realised samples can be well below q₀ × E. If the median number of realised rare samples at the "seen" level is below 1, raise both q₀(rare) targets by the same factor until it is at least 1, and record the change before the freeze.

The pilot never looks at crossings in `rloo` or the entropy arms.

## 6. Arms

Every arm is RLOO, group 32, budget 400 updates, with one learning rate for all arms (chosen in the pilot, then frozen) **(builder's call)**. Each intervention is **active for updates 1–200 and off for 201–400**. "Lasting" then has one meaning across arms: still there at update 400, after 200 updates of plain on-policy training.

| Arm | Updates 1–200 | Updates 201–400 | Imported information? |
|---|---|---|---|
| `none` | no training | — | — |
| `rloo` | RLOO | RLOO | No |
| `entropy_low` | RLOO + λH, λ = 0.01 | RLOO (λ = 0) | No |
| `entropy_high` | RLOO + λH, λ = 0.1 | RLOO (λ = 0) | No |
| `teacher` | SFT on the rare route (`sft_rl`, `sft_fraction` 0.5) | RLOO | Yes |

Teacher data uses **only the rare route** as its demonstration. It is the positive control: imported information about that route. **(Claude's calls: rare-route-only demos, step-off rather than linear anneal, sft_rl's sequential form instead of the blueprint's mixed supervised term.)**

**No hint arm (Bilal, 2026-11-30).** The hint trainer forces a prefix that gets no gradient (H4), so in a tabular world the rare route can't rise above the base probability of the hinted moves. With a 5-move hint on D0 that is about 0.0025, below the line, so hints would fail as a control by construction. Dropping the arm also saves the trainer changes. The report states this limit, and notes that Phase 2 already has a hint arm.

Runs: 5 arms × 20 seeds = 100, each with 6 prompts.

**Checkpoints:** 0, 25, 50, 100, 200, 300, 400. **Measure:** N ∈ {16, 64}, c ∈ {0.5, 1, 2}, grouped by `overlap` and `q0_level`. Primary: N = 64, c = 1.

**Training log addition:** per prompt and checkpoint, the number of times each correct route was sampled. This shows whether a crossing happened after the rare route was sampled or without it.

## 7. Pre-registered predictions and decision rule

**Unit:** one (seed, prompt). **Crossing:** q(rare) ≥ c/N (H12's beyond-reach event for the rare route). **Lasting crossing:** crossing at update 400. Each count is out of 20 seeds per (arm, layout, q₀ level).

| | Prediction | Supported if | Contradicted if |
|---|---|---|---|
| **P1** (core) | Plain RLOO creates no lasting capability on disjoint routes | D0, both levels: lasting crossing ≤ 2/20 | D0, either level: ≥ 10/20 |
| **P2** | The entropy bonus creates none that lasts | D0, both levels, both λ: lasting crossing ≤ 2/20 | Any of them ≥ 10/20 |
| **P3** (positive control) | Imported information crosses while it is active | D0, both levels: crossing at 200 ≥ 18/20 for `teacher` | < 10/20 at either level |
| **P4** | Imported information's gain lasts | D0: lasting crossing ≥ 10/20 for `teacher` | ≤ 2/20 |

Counts between the two bands are **inconclusive**.

**If P3 fails, P1 and P2 get no verdict:** the measurement couldn't see a capability gain that was certain to exist.

**Reported, no verdict:**
- **Overlap.** D2 and D4 for every arm: peak q(rare)/q₀(rare), crossing at 200 and 400, compared with RQ2's temporary lifts.
- **Mechanism.** For each crossing under `rloo` and the entropy arms, whether the rare route had been sampled before it. In a tabular policy, failed episodes that wander into the rare route's cells get negative advantage. That pushes down their wrong moves and so can raise the rare route without it ever being sampled. If crossings happen without samples, the report says so.
- **Labels and numbers.** Δcap and Δrel at every checkpoint, with D2 beside H12; entropy arms at update 200 against 400; c ∈ {0.5, 2} and N = 16.

**Validity checks before any verdict:**
- `none` gives exactly zero gain.
- Δrel + Δcap = ΔJ on every unit.
- Every base hits its q₀ targets within 1%.
- Every layout has the route count and k it claims.
- Teacher data and the entropy bonus are off after update 200, according to the training logs.

The thresholds, worlds, arms and q₀ levels are frozen in `docs/rq3-phase1-preregistration.md`, tagged `rq3p1-prereg-frozen`, before the main run.

## 8. Code changes

| File | Change |
|---|---|
| `harness/bases/grid_rare.py` (new) | `grid_rare_route` recipe (§5.2). Routes are given per prompt in the config |
| `harness/tasks/grid.py` | Optional per-variant `demos` (a list of routes) that overrides "every shortest route". Default unchanged |
| `harness/trainers/rl.py` | `entropy_until` on `rl_entropy`: λ = 0 after that update. Default: never |
| `harness/trainers/rl.py` (`SampleLog`) | Per-route sample counts by checkpoint |
| `configs/rq3_grid.json` (new) | §5–6 |
| `experiments/rq3_phase1.py` (new) | Validity checks, P1–P4 tables, overlap and mechanism tables, figures, written from saved metrics and logs |
| `tests/test_rq3_phase1.py` (new) | Layout route counts and k. Base hits targets. The entropy bonus really stops at its update. `demos` override. Route counts in the log match a hand count. SFT runs on the grid policy. Existing configs unchanged (byte-identical outputs on `grid_example.json`) |
| Docs | `docs/rq3-phase1-preregistration.md`; results in `docs/rq3-phase1.md`; DECISIONS entries; TASKS row; README status |

## 9. Constraints

- No change to frozen results: new parameters default to old behaviour.
- Same environment as the RQ4 grid runs; runs local, with `--workers`.
- Figures must regenerate from one command, which fits issue #10.
- Order: build, then pilot (seeds 1000–1004), then freeze the pre-registration, then the main run, then an independent re-derivation of the P1–P4 counts from saved policies, then the write-up.

## 10. Left to the builder

- Wall sets for D2 and D4 (§5.1).
- The learning rate, from the pilot.
- How routes are written in the config.
- Figure layout. Suggested: q(rare)/q₀ over updates per arm and layout, plus a crossing-count heatmap of arm × layout × level at 200 and 400.
