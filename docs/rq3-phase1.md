# RQ3 Phase 1: interventions in the tabular grid world

Results of the pre-registered RQ3 Phase 1 experiment. The pre-registration is `docs/rq3-phase1-preregistration.md` (git tag `rq3p1-prereg-frozen`), and the design is `docs/rq3-phase1-design.md`. All 100 runs used commit `90dc87c` (the tag) with a clean tree, as every run manifest records.

**Where the numbers come from.** The verdicts, crossing counts, overlap ratios and mechanism counts come from the generated files in `docs/rq3/` (`verdicts.md`, `tables/*.csv`, `figures/`), written by `experiments/rq3_phase1.py report`. These numbers in §2–§5 come from ad-hoc reads of the same rows (`load_rows`), not from the report command:
- the realised rare-sample counts;
- the mean q(common);
- the fold-lift ranges at update 200.

The Δcap/Δrel means and label counts come from `tables/split.csv`.

Every count behind the P1–P4 verdicts was re-derived independently from the saved policies (§6).

## 1. Question

The plan predicts that when parameters aren't shared (one logit table per grid cell), on-policy training can't create capability gain: it can only make a policy more reliable on routes it already takes. Only imported information, such as teacher data, can make an out-of-reach route reachable. The prediction is contradicted if plain RL or an entropy bonus gives **lasting** capability gain.

**Setup.**
- **World and routes.** A 5×5 grid, H = 8, with three wall layouts. Each has exactly two correct routes: a common one with base probability 0.2, and a rare one far below the reach line c/N = 1/64. The routes share 0 (D0), 2 (D2) or 4 (D4) moves.
- **Rare-route levels.** q₀ is 6.9 × 10⁻⁵ ("unseen") or 6.9 × 10⁻⁴ ("seen").
- **Arms.** Five arms trained from the same base, 20 seeds each:
  - no training;
  - plain RLOO;
  - RLOO with an entropy bonus (λ = 0.01 or 0.1) that switches off at update 200;
  - teacher data: SFT on the rare route for 200 updates, then RLOO.
- **What "lasting" means.** Still above the reach line at update 400, after 200 updates of plain RL.

## 2. Verdicts

All five validity checks pass:
- the untrained arm doesn't move;
- Δrel + Δcap = ΔJ on every record;
- every base hits its targets within 1%;
- every layout has its stated routes;
- teacher data stops at update 200.

Counts are seeds (of 20) whose rare route is reachable (q ≥ 1/64), on layout D0 at the primary N = 64, c = 1.

| | Prediction | Counts (unseen, seen) | Verdict |
|---|---|---|---|
| **P1** | Plain RLOO creates no lasting capability | 0, 0 at update 400 | **Supported** |
| **P2** | The entropy bonus creates none that lasts | λ = 0.01: 0, 0. λ = 0.1: 1, 1 | **Supported** |
| **P3** | Teacher data crosses while active (positive control) | 20, 20 at update 200 | **Supported** |
| **P4** | Teacher data's gain lasts | 20, 20 at update 400 | **Supported** |

![Seeds crossing c/N at updates 200 and 400](rq3/figures/crossings.png)

**P1 is a weak test, and this is the main limitation.**
- Plain RL quickly makes the common route dominant (mean q(common) 0.62 at update 25 and 0.975 at update 200), and on D0 the rare route's probability falls 250–450-fold by update 400 (median).
- On D0, 14 of 20 seeds at the "seen" level, and 20 of 20 at "unseen", never sampled the rare route at all in 12,800 episodes.
- So for most seeds, "no capability gain" follows from never seeing the route. The seeds that did sample it still never crossed: 6 on D0 at "seen", 12 each on D2 and D4 at "seen", and 3 on D4 at "unseen".
- The pilot rule raised the targets only to the first level giving a median of 1 sample (pre-registration §4). A larger q₀ would test P1 harder.

## 3. What the entropy bonus does

The weak bonus (λ = 0.01) is indistinguishable from plain RLOO on every layout.

The strong bonus (λ = 0.1) behaves differently:
- **While active,** it flattens the policy. Mean q(common) is 0.35 at update 200, against 0.975 under RLOO. In some seeds both routes become rare.
- **After it switches off,** RLOO locks onto whichever correct route it samples. In 4 of 120 (seed, prompt) pairs that was the rare route:
  - seed 9 D0-seen, seed 12 D0-unseen and seed 4 D2-seen rose to q ≈ 0.98 and lasted;
  - seed 4 D4-seen crossed at update 200 and fell back below the line.
- Each of these crossings came after the rare route had been sampled. None happened without a sample (`tables/mechanism.csv`).

This is exploration, not imported information. It produced lasting capability gain in 3 of 120 pairs, below P2's contradiction band but not zero. Under the blueprint's own reading, the bonus raises the chance of sampling a route; it doesn't add information about it. At update 400 the λ = 0.1 arm has mean Δcap 0.024 (group `all`), against −0.0004 for RLOO.

## 4. Overlap (D2, D4)

No arm under test crossed on the overlapping layouts at update 400, except the one λ = 0.1 seed on D2 above.

![Median q(rare)/q₀ over updates](rq3/figures/rare_ratio.png)

- **Shared moves slow the decline but don't lift the route.** Under RLOO, the median final q(rare)/q₀ is 0.004 and 0.002 on D0, 0.008 and 0.017 on D2, and 0.027 on D4 (`tables/overlap.csv`). Training the common route also trains the shared moves, which keeps the rare route from falling as far. The split cell's rare move still loses.
- **There was no temporary lift like RQ2's W2.** The largest RLOO peak was 1.34 × q₀. In RQ2 the rare route's own moves also carried a bonus; here they don't (RQ2-5).

## 5. Teacher data, and a label caveat

Teacher data lifts the rare route about 1,250–12,000-fold by update 200 in every seed and layout. It keeps rising, to about 1,430–14,350-fold by update 400. After the SFT phase, the rare route is the policy's main route (mean q(common) 0.018 at 200 and 0.001 at 400), so RL reinforces it instead of the common one.

Under the primary H12/H39 label, every teacher unit is **compounded sharpening**, not **capability**. Beyond reach holds: a route that was unreachable becomes reachable. Beyond temperature doesn't: sharpening the base also reaches J ≈ 1 through the common route. The temperature axis compares success rates, not which route succeeds, so it can't tell "a different route" from "the same success rate". P3 and P4 are about crossing, which is exactly the beyond-reach event, so the verdicts are unaffected. But a reader of the 2×2 label alone would miss this.

At update 400, group `all`:

| Arm | Mean Δcap | Mean Δrel | Mean ΔJ | Labels (20 seeds) |
|---|---|---|---|---|
| `rloo` | −0.0004 | 0.791 | 0.790 | 20 pure sharpening |
| `entropy_low` | −0.0004 | 0.791 | 0.790 | 20 pure sharpening |
| `entropy_high` | 0.024 | 0.736 | 0.760 | 17 pure, 3 compounded sharpening |
| `teacher` | 0.988 | −0.199 | 0.789 | 20 compounded sharpening |

**Temperature frontier at its boundary.** In every arm, the β search for the temperature frontier ends at its upper limit, β = 8 (`boundary_hit` is set on all 200 records at updates 200 and 400, group `all`). The base's most likely route is correct, so sharpening it as far as the grid allows maximises J, as in Phase 2 (`docs/pilot-report.md`, D3). The frontier is therefore a lower bound. A larger β could only raise it, which makes "beyond temperature" even less likely. No label above would change.

`tables/split.csv` gives Δcap, Δrel and labels for every arm, checkpoint and group, with the D2 label beside H12, as the pre-registration lists. The two labels agree in every row except four:
- At update 200, one λ = 0.1 unit is compounded sharpening under H12 but pure sharpening under D2 (groups `all` and `seen`).
- At update 25, the teacher's "unseen" units are compounded under H12 in 20 seeds but in only 6 under D2.
- At update 25, on D2 "unseen", the counts are 12 against 11.

Both are early, small-Δcap cases. At update 400 the two labels agree on every row.

## 6. Independent check

A separate agent recomputed the crossing counts from the saved policies with its own code. Its code numbers states by hand and multiplies the 8 per-step softmax probabilities along each route, importing nothing from `experiments/rq3_phase1.py` or the library.

- **Base check.** Its step-0 q(rare) matched the targets within 0.098% on all 600 (run, prompt) pairs.
- **Crossing counts.** All 48 counts at N = 64, c = 1 (4 arms × 6 prompts × updates 200 and 400) match `tables/crossings.csv` exactly. So do the P1–P4 counts and verdicts in `verdicts.json`.
- **Stored metrics.** For seed 0 at update 400, Δrel + Δcap = ΔJ holds on the stored records.
- **Untrained arm.** The `none` arm's logits are bit-identical to step 0 at every saved step, for all 20 seeds.

It did not check the N = 16 and c ∈ {0.5, 2} counts. It also did not recompute Δcap itself, although the plan (Task 8, step 3) asked for one Δcap per arm. The Δcap numbers in §3 and §5 rest on the library's split, checked here only for Δrel + Δcap = ΔJ.

## 7. Limitations and deviations

- **One world size** (5×5, H = 8), and no Q-learning, exact PG or REINFORCE comparison (scope agreed 2026-11-30).
- **No hint arm.** The hint trainer gives no gradient to the forced prefix, so in a tabular world hints can't lift the moves before the hint point. On D0 they would have failed as a control by construction (design §6). Phase 2 has a hint arm.
- **Teacher data is sequential** (200 updates of SFT, then RL), not the blueprint's supervised term mixed into RL.
- **The entropy bonus stops in one step** at update 200 rather than fading out.
- **The learning rate is the slowest piloted (0.03),** not the largest (RQ3P1-1).
- **The rare-route targets were raised ×3** by the pilot rule (RQ3P1-2). Even so, plain RL rarely samples the rare route (§2).
- **Pilot runs** (seeds 1000–1004) looked at sample counts and teacher crossings only. They are in the pre-registration, §4.

## 8. Reproduce

```bash
pip install -e ".[dev,deep,viz]"
python experiments/rq3_phase1.py config                                      # writes configs/rq3_grid.json
python -m capsplit.harness run configs/rq3_grid.json --out results --workers 8   # about 80 s on 8 cores
python experiments/rq3_phase1.py report --results results/rq3_grid --out docs/rq3
```

`results/published/rq3_phase1/` holds the index, config, manifests, base info, training logs and the 100 saved policy files, all committed (2.8 MB; `.gitignore` makes an exception to its `*.pt` rule for this folder). The metrics files (84 MB) are left out; the run command regenerates them. If the package isn't importable after `pip install -e` (Python 3.14 skips `.pth` files that macOS marks hidden), prefix the commands with `PYTHONPATH=src`.
