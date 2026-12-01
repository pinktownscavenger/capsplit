# Pre-registration: RQ3 Phase 1, interventions in the tabular grid world

**Status:** frozen before the main run of `configs/rq3_grid.json` (git tag `rq3p1-prereg-frozen`). Changes after the freeze go in `docs/DECISIONS.md`, and affected runs are redone. Design: `docs/rq3-phase1-design.md`.

Before the freeze, only the pilot ran, on seeds 1000–1004 (§4). No run used seeds 0–19.

## 1. Question and prediction

The blueprint (§2.6, §6.4) predicts that with no shared parameters, on-policy training can't create capability gain; only imported information can. The prediction is contradicted if Phase 1 on-policy training gives lasting Δcap. This study tests that prediction with plain RLOO and an entropy bonus, using teacher data as the positive control. There is no hint arm (design §6).

## 2. Settings

All values are the constants at the top of `experiments/rq3_phase1.py` at the tagged commit; `configs/rq3_grid.json` is generated from them.

| Setting | Value |
|---|---|
| World | 5×5, H = 8, start (0, 0), goal (4, 4) |
| Layouts | D0, D2 and D4: a common and a rare route sharing 0, 2 or 4 moves, and no other correct route (walls in `LAYOUTS`) |
| Policy | `tabular_grid`, one logit table per prompt |
| Base | `grid_rare_route`: noise σ = 0.5, q₀(common) = 0.2, rare-route bonus only after the split |
| q₀(rare) | "unseen" 6.9 × 10⁻⁵, "seen" 6.9 × 10⁻⁴ (raised ×3 from the design's values by the pilot rule, §4) |
| Prompts | 6 = 3 layouts × 2 levels, all `split: train` |
| Training | RLOO, group 32, lr 0.03, 400 updates; interventions active in updates 1–200 |
| Arms | `none`; `rloo`; `entropy_low` (λ = 0.01 until update 200); `entropy_high` (λ = 0.1 until update 200); `teacher` (SFT on the rare route for updates 1–200, sft lr 0.03, then RLOO) |
| Seeds | 0–19 (base noise and training stream) |
| Checkpoints | 0, 25, 50, 100, 200, 300, 400 |
| Measure | N ∈ {16, 64}, c ∈ {0.5, 1, 2}; primary N = 64, c = 1; groups by overlap and level |

## 3. Predictions and decision rule

**Unit:** one (seed, prompt). **Crossing:** q(rare) ≥ c/N, computed exactly from the saved policy. **Lasting crossing:** crossing at update 400. Counts are out of 20 seeds per (arm, layout, level). All four predictions use layout D0.

| | Prediction | Supported if | Contradicted if |
|---|---|---|---|
| **P1** (core) | Plain RLOO creates no lasting capability on disjoint routes | lasting crossing ≤ 2/20 at both levels | ≥ 10/20 at either level |
| **P2** | The entropy bonus creates none that lasts | lasting crossing ≤ 2/20 at both levels, both λ | ≥ 10/20 in any |
| **P3** (positive control) | Teacher data crosses while it is active | crossing at update 200 ≥ 18/20 at both levels | < 10/20 at either level |
| **P4** | Teacher data's gain lasts | lasting crossing ≥ 10/20 at both levels | ≤ 2/20 at either level |

Anything between supported and contradicted is inconclusive.

**If P3 is contradicted, P1 and P2 get no verdict.** If any validity check fails, no prediction gets a verdict.

**Validity checks** (`experiments/rq3_phase1.py report`):
- `none` gives exactly zero change;
- Δrel + Δcap = ΔJ on every record (within 1e-9);
- every base hits its q₀ targets within 1%;
- every layout has its stated routes and overlap;
- the teacher arm samples nothing up to update 200 and samples after it.

The entropy bonus switching off at update 200 is covered by unit tests (`test_entropy_until_*`).

**Reported with no verdict:**
- D2 and D4 for every arm: crossings at 200 and 400, and peak and final q(rare)/q₀;
- crossings in `rloo` and the entropy arms that happened without the rare route ever being sampled;
- Δcap and Δrel at every checkpoint, with the D2 label beside H12;
- N = 16 and c ∈ {0.5, 2}.

## 4. Pilot (seeds 1000–1004)

The pilot looked only at what design §5.3 allows:
- base targets;
- the common route's q under `rloo`;
- teacher crossings at update 200;
- the median number of rare-route samples in `rloo` on D0 by update 400.

It never computed crossings for `rloo` or the entropy arms.

| Run | Base targets | Mean q(common) under `rloo` at 25 / 100 / 400 | Teacher crossing at 200 (unseen, seen) | Median rare samples in `rloo` (unseen, seen) |
|---|---|---|---|---|
| lr 0.03, design targets | within 0.1% | 0.618 / 0.936 / 0.990 | 5/5, 5/5 | 0, 0 |
| lr 0.1, design targets | within 0.1% | 0.945 / 0.991 / 0.998 | 5/5, 5/5 | 0, 0 |
| lr 0.3, design targets | within 0.1% | 0.997 / 0.999 / 1.000 | 5/5, 5/5 | 0, 0 |
| lr 0.03, targets ×3 | within 0.1% | (as above) | 5/5, 5/5 | 0, **1** |
| lr 0.03, targets ×9 | within 0.1% | | 5/5, 5/5 | 0, 1 |
| lr 0.03, targets ×27 | within 0.1% | | 5/5, 5/5 | 0, 9 |

**Learning rate (RQ3P1-1).** At every rate, q(common) rises and the base targets hold. 0.03 is chosen, not the largest rate the plan's pilot step names. A faster rate makes the common route take over sooner, so the rare route is sampled less and the test is less able to fail.

**Targets (RQ3P1-2).** At the design's targets the rare route is never sampled, so "seen" would behave like "unseen". The pilot rule raises both targets by ×3 steps until the median is at least 1, and it stops at ×3. The ×9 and ×27 runs were part of the same check and are disclosed here. Even at ×3, plain RL sees the rare route only about once in 400 updates on D0.
