# Harness task list

Status values: todo, in progress, verifying, done, failed. A task is **done** only when its definition of done is met, its tests pass, and a different subagent has verified it.

| Task | Depends on | Owner files | Definition of done | Status |
|---|---|---|---|---|
| T0 Interfaces | — | `harness/interfaces.py`, `registry.py`, `sequence.py`, `dummy.py`, `policies/tabular.py`, `trainers/none.py`, `tests/test_harness_interfaces.py` | Documented, type-checked (mypy clean) interfaces; trivial end-to-end test passes with dummy plug-ins | done (verified; 2 registry bugs found and fixed) |
| T1 Harness core | T0 | `harness/config.py`, `runner.py`, `cli.py`, `__main__.py`, `configs/dummy.json`, `tests/test_harness_runner.py` | Dummy config runs end to end from the CLI and regenerates identical outputs on a second run | done (verified: outputs byte-identical, J re-derived to 2e-16; 3 minor bugs fixed) |
| T2 Exact backend | T0 | `harness/backends/exact.py`, `tests/test_harness_exact.py` | Reproduces `evaluate` on the existing planted cases; Proposition 1 holds to float tolerance in a test | done (verified: J, split, E_N re-derived with own code, max diff 4e-8; Prop 1 residual 1.4e-17) |
| T3 Base model | T0 | `harness/tasks/rule_task.py`, `harness/policies/prompt_gru.py`, `harness/bases/pretrain.py`, `harness/bases/verify.py`, `configs/base_v1.json`, `docs/base_verification.md`, `tests/test_harness_base.py` | Committed table shows criteria a–e hold at every shared-structure level and across seeds | done (verified: 4 bases rebuilt, all 7,776 sequences per prompt enumerated independently, matches the table) |
| T4A RL arms (RLOO, GRPO, entropy bonus) | T0 | `harness/trainers/rl.py`, `tests/test_harness_rl.py` | Unit tests incl. zero gradient when every sample fails | done (verified: updates re-derived by hand, params match to 1e-7) |
| T4B SFT arm | T0 | `harness/trainers/sft.py`, `tests/test_harness_sft.py` | Unit tests; trains on hard train prompts only | done (verified: updates re-derived by hand, params match to 1e-7) |
| T4C Hint arm | T0 | `harness/trainers/hints.py`, `tests/test_harness_hints.py` | Unit tests; ≥2 hint lengths; no hints at evaluation | done (verified: updates re-derived by hand, params match to 1e-7) |
| T4D SFT then RL | T4A, T4B | `harness/trainers/sft_rl.py`, `tests/test_harness_sft_rl.py` | Unit tests | done (verified: numbers re-derived to 6e-16; update counts and checkpoint timing checked) |
| T4E Controls | T0, T4A | `trainers/none.py` (T0), entropy variant in `rl.py` | Test: no-post-training control gives exactly zero gain | done (verified: numbers re-derived to 6e-16; update counts and checkpoint timing checked) |
| Gate 1 | T1–T4 | `docs/preregistration.md`, `tests/test_harness_planted.py` | Full suite passes; base frozen; planted sharpening + capability cases labelled correctly; preregistration committed | PASSED: 405 tests pass; base frozen at tag gate1-frozen; planted sharpening/capability/reweighting labelled correctly (independently re-checked); preregistration committed |
| T5 Experiment | Gate 1 | `configs/main.json`, results | Every run has a manifest; grid regenerates from one command | done: 240/240 runs, 24 cell manifests; one command (`python -m capsplit.harness run configs/main.json`); report validity checks all pass. A full re-run for byte-identity was not repeated (6.4 h); determinism is covered by the T1 tests |
| T6 Report generator | T1, T2 | `harness/report.py`, `tests/test_harness_report.py` | Report builds from T5 results with no manual steps | done (verified: numbers re-derived from raw metrics, exact match; figures improved) |
| Gate 2 | T5, T6 | `docs/gate2.md` | Independent re-derivation of 3 headline numbers matches; H1–H4 verdicts | PASSED: 3 headline numbers (and all 240 runs) re-derived from saved policies, max diff 3.4e-7; verdicts H1 not supported, H2 not supported, H3 supported (tiny effect), H4 inconclusive |
| T7 Generality | T1 | `harness/tasks/grid.py`, `harness/trainers/tabular.py`, `harness/backends/sampled.py`, `configs/grid_example.json`, tests | Second config and sampled backend run from the CLI; sampled matches exact within CIs | done (verified: numbers re-derived to 6e-16; update counts and checkpoint timing checked) |
| T8 Docs | Gate 2, T7 | `docs/report.md`, `docs/harness.md`, `docs/explainer.md`, `docs/slides.md` | A fresh subagent adds a trivial trainer by following harness.md | done: report, harness guide, explainer, slides; a fresh agent added and ran a new trainer from harness.md alone (3 unclear spots fixed). Gap: per-arm sample counts (prereg §4) were not logged; stated in report §6 |

## Addendum (toy): budget curve and discovery

| Task | Status |
|---|---|
| A. Budget-curve analysis (`budget-curve`) | done (independently reviewed; 3 defects fixed) |
| B1–B2. Separate seed streams, per-prompt training logs | done (reviewed; old configs byte-identical) |
| B4. Prediction committed before runs | done (`docs/prediction_discovery.md`, predictions in `results/published/seedstudy/predictions/`; a 3-seed scratch preview by the implementer is disclosed) |
| B3/B5. Seed study (180 runs) and analysis | done (`results/published/seedstudy/`) |

## Local language-model experiment

| Task | Depends on | Status |
|---|---|---|
| S1–S4 Model setup (`setup` command, from an empty cache) | — | done (`results/published/lm_setup/`); torch pinned to 2.8.0 for macOS 14 MPS |
| C0 Design note | S | done (`docs/lm_design.md`) |
| C1 Policy with LoRA | C0 | done, reviewed |
| C2 Generated arithmetic task | C0 | done, reviewed (commutative-twin leak fixed) |
| C3 Trainers (+ C3b memory) | C1 | done, reviewed |
| C4 Sampled measurement | C0 | done, reviewed |
| C5 Stage commands | C1–C4 | done, reviewed (stale-output guard added) |
| C6 Report and verdicts | C4, C5 | done |
| Code gate | C1–C6 | PASSED: 614 tests in the LM environment, ruff clean on LM code, fresh demo end to end on MPS, planted reliability/capability cases (measure tests) |
| E1 Sizing | speedtest | done (DECISIONS L16) |
| E2 Pre-registration | E3 base | done, tag `lm-prereg-frozen` |
| E3 Data and base | E1 | done (104 reachable / 73 unreachable / 3 ambiguous) |
| E4 Train, measure, report | E2 | done: results in `docs/report_lm.md` and `results/published/lm_main/`, with KL and tail layers added (DECISIONS L34–L39) |
| Results gate | E4 | not recorded as a gate. The published report warns that the null check failed for groups `all` and `train` |
| Finish (runbook test, report_lm, PR update) | results gate | done: runbook and fresh-clone test (`687b6e9`), `report_lm.md` published |

## Final phase

Remaining work before the final report. Each task has a GitHub issue with its definition of done.

| Task | Owner | Depends on | Definition of done | Status |
|---|---|---|---|---|
| RQ1 final sweep ([#9](https://github.com/pinktownscavenger/capsplit/issues/9)) | Muhammad | M1 fix (step 1 of the issue) | `experiments/pilot_rq1.py` records H12 and D2 with a test; a frozen sweep across 3 world sizes commits its landing table under `results/published/rq1/` | verifying: M1 fix merged ([#11](https://github.com/pinktownscavenger/capsplit/pull/11)); frozen sweep run (tag `rq1-frozen`), results in `docs/rq1-planted.md`; pull request review todo |
| One-command figures ([#10](https://github.com/pinktownscavenger/capsplit/issues/10)) | Munashe | — | `scripts/make_figures.sh` rebuilds every report figure in a fresh clone from `results/published/` or documented run commands, matching the committed figures | done: `scripts/make_figures.sh` rebuilds all 43 committed figures pixel-identical in a fresh clone in about 30 s (Munashe; RQ3 set and RQ4 `unit_j.csv` added by Bilal) |
| RQ3 in the Phase 1 grid worlds (one size, no Q-learning; RQ2 dynamics from the `rloo` arm) | Bilal | — | Design `docs/rq3-phase1-design.md`; frozen pre-registration; 100 runs; P1–P4 verdicts re-derived independently; `docs/rq3-phase1.md` | done: frozen at `rq3p1-prereg-frozen`, 100 runs, P1–P4 supported, counts re-derived independently (exact match); results in `docs/rq3-phase1.md` |
| Final report covering RQ1 to RQ4 | unassigned | the rows above | Not scoped yet | todo |
