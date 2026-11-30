# RQ1: do the split and the 2×2 label recover planted ground truth?

Results of the final planted sweep. The pre-registration is `docs/rq1-preregistration.md` (git tag `rq1-frozen`). All runs used commit `ce99906` (the tag) with a clean tree. Numbers come from `results/published/rq1/`, except the base probabilities in §4, which were recomputed from the frozen generators.

## 1. Verdict

**Supported on the planted cases.** Under the primary label (H12/H39, decision F-1) at c = 1, all 624 cases landed in their expected cell, and the planted new route crossed c/N in all 156 `c_*` cases.

**This is a confirmation, not a blind test.** The pilot had already run these generators, sizes and seeds, and the primary rule was chosen with its results known (pre-registration §1).

## 2. Setup

| Size | H | N | Seeds | Cases |
|---|---|---|---|---|
| 4×4 | 6 | 20 | 50 | 400 |
| 5×5 | 8 | 50 | 20 | 160 |
| 6×6 | 10 | 100 | 8 | 64 |

Every probability is exact: all trajectories are enumerated. Each seed plants eight cases:

| Case | What is planted | Expected cell |
|---|---|---|
| `a_per`, `a_seq` | Per-step or sequence tempering of a base whose likely behaviour is correct | Pure sharpening |
| `ap_per`, `ap_seq` | Tempering that lifts a solution from below c/N to above it | Compounded sharpening |
| `b_param`, `b_direct` | Gain moved onto an already reachable route, from a base that tempering hurts | Reweighting |
| `c_param`, `c_direct` | Gain on a route below c/N, from the same kind of base | Capability |

## 3. Landing at c = 1

| Case | 4×4 H12 | 4×4 D2 | 5×5 H12 | 5×5 D2 | 6×6 H12 | 6×6 D2 |
|---|---|---|---|---|---|---|
| `a_per` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |
| `a_seq` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |
| `ap_per` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |
| `ap_seq` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |
| `b_param` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | **3/8** |
| `b_direct` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |
| `c_param` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |
| `c_direct` | 50/50 | 50/50 | 20/20 | 20/20 | 8/8 | 8/8 |

### The five D2 misses

All are 6×6 `b_param`, labelled `capability` instead of `reweighting`.

| Seed | Δ_rel | Δ_cap | J gap | Crossed solutions |
|---|---|---|---|---|
| 2 | +0.6559 | +0.0168 | +0.6490 | 0 |
| 3 | +0.6559 | +0.0138 | +0.6476 | 0 |
| 4 | +0.6559 | +0.0124 | +0.6454 | 0 |
| 6 | +0.6559 | +0.0162 | +0.6509 | 0 |
| 7 | +0.6559 | +0.0110 | +0.6438 | 0 |

**Explanation.** Changing the logits to favour one reachable route also raises other, unreachable solutions a little. Their total gain exceeds D2's threshold of c/N = 0.01, but none of them reaches 1/N. D2 counts the total mass; H12 asks whether any solution actually became reachable. This reproduces the pilot and H29.

## 4. Sensitivity to the threshold c (not part of the verdict)

H12 landing for the case and size combinations that miss. Combinations not listed landed every time at every c.

| Case | c | 4×4 | 5×5 | 6×6 | Label on a miss |
|---|---|---|---|---|---|
| `b_param`, `b_direct` | 3 and 5 | 0/50 | 0/20 | 0/8 | `capability` |
| `a_per` | 3 | 36/50 | 16/20 | 5/8 | `compounded_sharpening` |
| `a_per` | 5 | 36/50 | 8/20 | 3/8 | `compounded_sharpening` |
| `a_seq` | 5 | 36/50 | 20/20 | 8/8 | `compounded_sharpening` |
| `ap_per`, `ap_seq` | 0.5 | 45/50 | 20/20 | 8/8 | `pure_sharpening` |

- **Reweighting depends entirely on c.** The two trap routes start at 1.2/N. At c = 3 or 5 they count as unreachable, so gain on them is beyond reach. The planted truth is defined relative to the line, and these cases were built against 1/N.
- **Pure sharpening at large c.** In the missed `a_*` cases, tempering lifts a solution that starts below c/N across it, which is compounded sharpening at that c.
- **Compounded sharpening at c = 0.5.** The misses are 4×4 seeds 3, 20, 24, 41 and 43, exactly the seeds whose target starts at or above 0.5/N: a target already above the line cannot cross it.

`results/published/rq1/sensitivity.csv` also gives D2 at reach thresholds 0, 0.1 and 1 × c/N. At threshold 0, `b_param` lands 10/50, 0/20 and 0/8 under D2 at c = 1.

## 5. Checks

| Check | Result |
|---|---|
| Δ_rel + Δ_cap = J(π₁) − J(π₀) | Holds on all 624 cases; largest residual 8.9e-16 |
| Proposition 2 on grid trajectories, both families, β ≥ 1 | Holds on every base to within the 1e-9 slack; largest excess on the log bound 3.6e-15 |
| Planted new route crosses c/N at c = 1 | 156/156 |
| H12 beyond-reach labels with Δ_cap < 0 (review finding M4) | 0 of 312 |

## 6. What this does and does not show

- **Much of it holds by construction.** `a_*` and `ap_*` policies are tempered bases, so they cannot beat the best tempered base, and `b_direct` moves mass only onto one reachable route, so nothing can cross. These mainly test the implementation. `b_param` and `c_param` change logits, so their leakage onto other solutions is not fixed in advance; they are the more informative cases.
- **Not blind.** The seeds, and the 5 D2 misses, were known before the freeze.
- **Narrow settings.** Grid worlds without walls, one budget N per size, routes planted relative to 1/N. This deviates from blueprint §6.1, which lists several budgets per size and wall layouts.
- **State sharing is not varied** here (blueprint D9).
- **M4 is not ruled out.** No planted case produced a beyond-reach label with negative Δ_cap, but a constructed example shows it can happen (`docs/notes/code-review-metrics.md`).
- **E_N is not used by either label's temperature axis** under H39, and it is near zero in the sharpening cases. See `trials.csv` before quoting it.

## 7. Reproduce

```bash
pip install -e ".[dev,deep]"
python experiments/rq1_sweep.py run       # about 17 minutes of computing on one laptop
python experiments/rq1_sweep.py report    # writes results/published/rq1/
```

Raw per-seed files go under `results/rq1/`, which git ignores.
