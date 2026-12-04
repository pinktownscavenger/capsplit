# Pre-registration: RQ1, planted ground truth

**Status:** frozen before the final sweep (git tag `rq1-frozen`). Changes after the freeze go in `docs/DECISIONS.md`, and anything affected is redone. Design: `docs/blueprint.md` §6.2 and D8. Code: `experiments/rq1_sweep.py`.

## 1. What was already known at the freeze

This sweep is a **confirmation on previously seen cases, not a blind test**.

- The pilot (`docs/pilot-report.md` §3) ran the same generators, sizes and seeds. Under D2 every case landed except 6×6 `b_param` (3/8).
- H29 and `docs/notes/code-review-metrics.md` M1 report that H12 lands 8/8 on 6×6 `b_param`.
- The primary label rule (decision F-1) was chosen with those results known.
- A quick run of the first seeds (5, 2 and 1 by size) was done after the H12 columns were added: every case landed under both rules at c = 1. Its H12 and D2 tables for other values of c were also seen.

What the pilot did not run: Proposition 2 on grid trajectories, H12 labels across all trials and values of c, and the M4 count.

## 2. Data

Generators in `src/capsplit/planted.py`, unchanged since the pilot.

| Size | H | N | Seeds |
|---|---|---|---|
| 4×4 | 6 | 20 | 0–49 |
| 5×5 | 8 | 50 | 0–19 |
| 6×6 | 10 | 100 | 0–7 |

Each seed plants the eight cases in `planted.EXPECTED`, 624 labelled cases in all.

**Deviations from blueprint §6.1 and §6.2:** one budget N per size, not several, and no wall layouts.

## 3. Prediction and rules

- **Prediction (RQ1):** each planted case lands in its expected cell.
- **Contradicted if:** a planted case lands elsewhere without an explanation, or a planted new route (`c_param`, `c_direct`) goes undetected, meaning the rare route does not cross c/N.
- **Primary label:** H12/H39 at c = 1 (F-1). **Sensitivity:** D2 at c = 1 with threshold c/N.
- **Reported, not part of the verdict:** both rules at c ∈ {0.5, 1, 3, 5}, and D2 at reach thresholds {0, 0.1, 1} × c/N. The planted routes were built against 1/N, so misses at other c are expected for cases whose routes sit near the line.

## 4. Checks

- Δ_rel + Δ_cap equals J(π₁) − J(π₀), computed separately, to within 1e-9 on every case.
- Proposition 2 holds for every base trajectory, at every β ≥ 1 on the default grid, in both families, with 1e-9 slack on the log of the bound.
- H12 beyond-reach labels with Δ_cap < 0 are counted (review finding M4).

## 5. Reproduce

```bash
python experiments/rq1_sweep.py run
python experiments/rq1_sweep.py report
```

`report` writes `results/published/rq1/`.
