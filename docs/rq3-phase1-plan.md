# RQ3 Phase 1 (tabular interventions) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test the prediction that tabular on-policy training (plain RLOO, entropy bonus) creates no lasting capability gain, with teacher data as the positive control. The world is 5×5, H = 8, with 3 overlap layouts × 2 rare-route levels.

**Architecture:** Everything runs through the experiment harness. There is one new base recipe (`grid_rare_route`), two small opt-in trainer parameters (`entropy_until`, `log_routes`) and two optional grid-variant keys (`tags`, `demos`). One script, `experiments/rq3_phase1.py`, writes the config, runs the pilot checks, and builds the verdict tables and figures from saved policies.

**Tech Stack:** Python 3.12, numpy, torch (the existing `.venv`), pytest. Run tests with `.venv/bin/python -m pytest`; `pyproject.toml` already puts `src` and `experiments` on the path.

**Spec:** `docs/rq3-phase1-design.md` (approved 2026-11-30). Read it before any task.

## Global Constraints

- New parameters default to old behaviour. Every existing config gives identical outputs, so `grid_example.json` metrics stay byte-identical (design §3, §9).
- World 5×5, H = 8, start (0, 0), goal (4, 4). Policy `tabular_grid` (one logit table per prompt).
- Seeds 0–19 for the main run; the pilot uses seeds 1000–1004 only.
- Budget 400 updates, RLOO group 32, interventions active for updates 1–200 and off for 201–400.
- Checkpoints 0, 25, 50, 100, 200, 300, 400. Measure N ∈ {16, 64}, c ∈ {0.5, 1, 2}; primary N = 64, c = 1.
- Base: q₀(common) = 0.2, σ = 0.5, q₀(rare) targets 2.3e-5 ("unseen") and 2.3e-4 ("seen"), each hit within 1% relative.
- The pilot never reports crossings for `rloo`, `entropy_low` or `entropy_high`.
- Commit messages: Conventional Commits. No AI attribution trailers.

## Review Focus

1. **A base target the bisection can't reach** (bracket too narrow, or a route that isn't a shortest route of its variant). Expect a `ValueError` naming the prompt and seed, never a silently missed target. Test in Task 2.
2. **Existing configs are unchanged by the new keys and params.** Expect `grid_example.json` metrics byte-identical, and training logs without the new key unless `log_routes` is on. Tests in Tasks 1, 3 and 4.
3. **`entropy_until` inside `sft_then_rl`** counts the RL phase's local updates, not global ones. The teacher arm doesn't use it, but the docstring must say so. Test in Task 3.
4. **The rare route's q is read under the loop-erased solution identity.** Expect q(rare) from the analysis to equal `solution_probs` for that route's cell tuple. Test in Task 6.
5. **The analysis is run on an incomplete results folder.** Expect it to refuse (missing runs, missing checkpoints or wrong seed set), never to count fewer than 20 seeds silently. Test in Task 6.

---

### Task 1: Grid variants take `tags` and `demos`

**Files:**
- Modify: `src/capsplit/harness/tasks/grid.py` (`_VARIANT_KEYS`, `GridTask.__init__`, `demonstrations`, module docstring)
- Test: `tests/test_rq3_phase1.py` (new)

**Interfaces:**
- Produces:
  - variant key `tags: dict[str, str]`, merged into `Prompt.tags` after `difficulty` and `split`. A clash with those two keys raises `ValueError`.
  - variant key `demos: list[list[cell]]`, a list of routes as cell lists. When present, `demonstrations(pid)` returns exactly those routes as action tuples (via `_route_actions`), in the given order. Each route must be a shortest route of the variant, or `ValueError`.

- [ ] **Step 1: Write the failing tests**

```python
def test_variant_tags_merge():
    task = GridTask(n=5, H=8, variants=[{**D0, "tags": {"overlap": "0", "q0_level": "seen"}}])
    assert task.prompts()[0].tags == {"split": "train", "overlap": "0", "q0_level": "seen"}

def test_variant_tag_clash_raises():
    with pytest.raises(ValueError): GridTask(n=5, H=8, variants=[{**D0, "tags": {"split": "x"}}])

def test_demos_override():
    task = GridTask(n=5, H=8, variants=[{**D0, "demos": [D0_RARE]}])
    assert task.demonstrations(0) == (route_actions(D0_RARE),)

def test_demos_must_be_shortest_routes():
    with pytest.raises(ValueError): GridTask(n=5, H=8, variants=[{**D0, "demos": [D0_RARE[:-1]]}])

def test_no_new_keys_same_prompts():
    assert GridTask().prompts() == GridTask(variants=DEFAULT_VARIANTS).prompts()
```

`D0` is `{"start": [0,0], "goal": [4,4], "walls": D0_WALLS, "split": "train"}`. Import `D0_WALLS`, `D0_RARE` and the other layout constants from `experiments/rq3_phase1.py` (Task 5 defines them; create that module now with just the constants in the table below).

| Layout | Walls | Common route | Rare route |
|---|---|---|---|
| D0 | (1,1)(1,2)(1,3)(2,1)(2,2)(2,3)(3,1)(3,2)(3,3) | (0,0)(0,1)(0,2)(0,3)(0,4)(1,4)(2,4)(3,4)(4,4) | (0,0)(1,0)(2,0)(3,0)(4,0)(4,1)(4,2)(4,3)(4,4) |
| D2 | (1,0)(1,1)(1,3)(2,0)(2,1)(2,3)(3,0)(3,1)(3,3)(4,0)(4,1) | (0,0)(0,1)(0,2)(0,3)(0,4)(1,4)(2,4)(3,4)(4,4) | (0,0)(0,1)(0,2)(1,2)(2,2)(3,2)(4,2)(4,3)(4,4) |
| D4 | (0,1)(0,2)(0,3)(0,4)(1,1)(1,2)(1,3)(1,4)(3,0)(3,1)(3,3)(4,0)(4,1) | (0,0)(1,0)(2,0)(2,1)(2,2)(2,3)(2,4)(3,4)(4,4) | (0,0)(1,0)(2,0)(2,1)(2,2)(3,2)(4,2)(4,3)(4,4) |

These were checked during planning: each layout has exactly these 2 shortest routes, sharing k = 0, 2 and 4 moves. D0 is RQ2's W3.

- [ ] **Step 2: Add `test_layouts_route_structure`.** For each layout, `sorted(shortest_routes(world))` equals `sorted([common, rare])`, and the number of shared moves equals 0, 2 or 4.
- [ ] **Step 3: Run** `.venv/bin/python -m pytest tests/test_rq3_phase1.py -v`. Expect FAIL (unknown keys `tags`/`demos`).
- [ ] **Step 4: Implement** the two keys in `GridTask.__init__`. Store demos per prompt in `self._demos` and have `demonstrations` use them when present.
- [ ] **Step 5: Run** `.venv/bin/python -m pytest tests/test_rq3_phase1.py tests/test_harness_grid.py -q`. Expect PASS.
- [ ] **Step 6: Commit:** `feat(grid): optional per-variant tags and demonstration routes`

### Task 2: Base recipe `grid_rare_route`

**Files:**
- Create: `src/capsplit/harness/bases/grid_rare.py`
- Modify: `src/capsplit/harness/registry.py` (add `"capsplit.harness.bases.grid_rare"` to `PLUGIN_MODULES`)
- Test: `tests/test_rq3_phase1.py`

**Interfaces:**
- Consumes: `GridTask` (Task 1), `TabularGridPolicy`, `capsplit.engine.trajectory_probs`, `solution_probs`, `table_success_prob`.
- Produces: `@BASES.register("grid_rare_route") class GridRareRouteBase(BaseRecipe)` with params:
  - `routes: list[{"common": [cell...], "rare": [cell...], "q0_rare": float}]`, one entry per prompt in order;
  - `q0_common: float = 0.2`;
  - `sigma: float = 0.5`.

  Unknown params raise. `build(task, seed) -> (TabularGridPolicy, info)`. `info` holds per-prompt lists `theta_common`, `theta_rare`, `q0_common`, `q0_rare`, `j0`, `rare_step_probs`, and `split_cell`.

Algorithm (per prompt):
1. Noise: `sigma * default_rng([seed, pid]).standard_normal((n_states, 4))`.
2. Bisect θc over [0, 20] so q(common) = `q0_common`.
3. Bisect θr over [−20, 20] so q(rare) = `q0_rare`. θr is added only at the rare route's cells strictly after the split cell.

Both are monotone in their bonus, and θr doesn't affect q(common) because the cells are disjoint. Bisect on log q until the relative error is ≤ 1e-3. Raise `ValueError(f"prompt {pid} seed {seed}: ...")` if a target is outside the bracket or a route isn't a shortest route. Pad `n_states` as `grid_routes` does (`bases/grid_base.py`).

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("layout", ["D0", "D2", "D4"])
@pytest.mark.parametrize("q0", [2.3e-5, 2.3e-4])
def test_base_hits_targets(layout, q0):
    task, base = make(layout, q0)
    _, info = base.build(task, seed=1000)
    assert info["q0_common"][0] == pytest.approx(0.2, rel=0.01)
    assert info["q0_rare"][0] == pytest.approx(q0, rel=0.01)

def test_shared_cells_get_no_rare_bonus():
    # theta_rare changes nothing at the split cell or before it
    ...  # build with q0_rare a and b; logits at prefix cells identical

def test_unreachable_target_raises():
    with pytest.raises(ValueError, match="prompt 0 seed 1000"):
        make("D0", 0.9)[1].build(make("D0", 0.9)[0], seed=1000)

def test_rare_route_not_shortest_raises(): ...
def test_seeds_differ_and_repeat(): ...  # same seed -> identical logits; different seed -> different
```

- [ ] **Step 2: Run** the tests. Expect FAIL (`grid_rare_route` not registered).
- [ ] **Step 3: Implement** `GridRareRouteBase` as above.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_rq3_phase1.py -q`. Expect PASS.
- [ ] **Step 5: Commit:** `feat(harness): grid_rare_route base with calibrated common and rare routes`

### Task 3: `entropy_until` on the RLOO family

**Files:**
- Modify: `src/capsplit/harness/trainers/rl.py` (`RLOO.__init__`, `RLOO.loss`, `RLOO.train`, docstrings)
- Test: `tests/test_rq3_phase1.py`

**Interfaces:**
- Produces: RLOO param `entropy_until: int | None = None`. At update `step`, the entropy coefficient is `entropy_coef if entropy_until is None or step <= entropy_until else 0.0`. `RLOO.loss(rollout, rewards, step: int | None = None)` keeps working without `step` for existing callers (grep for `.loss(` and check them). `step` is the trainer's local update number. State in the docstring that inside `sft_then_rl` this is the RL phase's local count.

- [ ] **Step 1: Write the failing tests** on a D0 task with a `grid_rare_route` base, budget 6, group 4:

```python
def test_entropy_until_zero_equals_rloo():
    assert params_after("rl_entropy", entropy_coef=0.1, entropy_until=0) == params_after("rloo")

def test_entropy_until_budget_equals_constant_bonus():
    assert params_after("rl_entropy", entropy_coef=0.1, entropy_until=6) == params_after("rl_entropy", entropy_coef=0.1)

def test_entropy_until_switches_off_midway():
    a = params_after("rl_entropy", entropy_coef=0.1, entropy_until=3)
    assert a != params_after("rloo") and a != params_after("rl_entropy", entropy_coef=0.1)
```

`params_after` trains a fresh copy of the same base with the same seed and returns the final logits as a tensor. Compare with `torch.equal`.

- [ ] **Step 2: Run.** Expect FAIL (unknown behaviour; the first test fails because the bonus is still applied).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_rq3_phase1.py tests/test_harness_rl.py tests/test_harness_sft_rl.py tests/test_harness_hints.py -q`. Expect PASS.
- [ ] **Step 5: Commit:** `feat(rl): entropy_until switches the entropy bonus off after an update`

### Task 4: Per-route sample counts in the training log

**Files:**
- Modify: `src/capsplit/harness/trainers/rl.py` (`SampleLog.__init__/record/merge/to_dict`, `RLOO.__init__/train`)
- Test: `tests/test_rq3_phase1.py`

**Interfaces:**
- Produces:
  - RLOO param `log_routes: bool = False`. When true, `train` passes `solutions=[task.solution_of(pid, a) for ...]` to `SampleLog.record`. It raises `ValueError` if the task has no `solution_of`.
  - `SampleLog.record(update, rollout, rewards, hinted=False, solutions=None)`.
  - When any solutions were recorded, each prompt's entry in `to_dict()` gains `"route_samples_by_checkpoint": {"r,c>r,c>...": {"<checkpoint>": int}}`. Keys are the route's cells joined as `f"{r},{c}"` with `>`; there is one key per correct route seen, with cumulative counts. `merge` carries it with the update offset, so `sft_then_rl` logs it on global numbering.

- [ ] **Step 1: Write the failing tests**

```python
def test_route_counts_match_hand_count():  # fixed rollout of 5 episodes: 2 common, 1 rare, 2 failures
    log = SampleLog([0], [1, 2]); log.record(1, rollout, rewards, solutions=sols)
    assert log.to_dict()["prompts"]["0"]["route_samples_by_checkpoint"] == {key(COMMON): {"1": 2, "2": 2}, key(RARE): {"1": 1, "2": 1}}

def test_no_route_key_by_default(): ...   # existing RLOO run: key absent
def test_merge_offsets_route_counts(): ...
def test_grid_example_outputs_unchanged(tmp_path): ...  # run configs/grid_example.json; metrics files match the sha256 hashes recorded in Step 2
```

- [ ] **Step 2:** Before changing code, record the sha256 of every `seed-*.metrics.json` from `python -m capsplit.harness run configs/grid_example.json --out <tmp>` on commit `5fdbac8` (the design commit, before any code change), and hard-code those hashes in `test_grid_example_outputs_unchanged`. Mark it `slow` if it takes more than a few seconds.
- [ ] **Step 3: Run.** Expect FAIL on the new-key tests.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run** `.venv/bin/python -m pytest -q`, the whole suite. Expect PASS.
- [ ] **Step 6: Commit:** `feat(rl): optional per-route sample counts in training logs`

### Task 5: Config generator and config

**Files:**
- Modify: `experiments/rq3_phase1.py` (Task 1 created it with the layout constants)
- Create: `configs/rq3_grid.json` (generated; committed)
- Test: `tests/test_rq3_phase1.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces:
  - constants `LAYOUTS = {"D0": (walls, common, rare), "D2": ..., "D4": ...}`, `Q0_RARE = {"unseen": 2.3e-5, "seen": 2.3e-4}`, `Q0_COMMON = 0.2`, `SIGMA = 0.5`, `LR = 0.1` (placeholder until the Task 7 pilot), `BUDGET = 400`, `GROUP = 32`, `ACTIVE_UNTIL = 200`, `CHECKPOINTS = (0, 25, 50, 100, 200, 300, 400)`, `SEEDS = tuple(range(20))`, `PILOT_SEEDS = tuple(range(1000, 1005))`, `PRIMARY_N = 64`, `PRIMARY_C = 1.0`;
  - `make_config(seeds=SEEDS, name="rq3_grid") -> dict`;
  - CLI `python experiments/rq3_phase1.py config` writes `configs/rq3_grid.json`.

Config contents:
- Prompts in order D0-unseen, D0-seen, D2-unseen, D2-seen, D4-unseen, D4-seen. Each has `split: train`, `tags {"overlap": "0"|"2"|"4", "q0_level": ...}`, and `demos [rare]`.
- Base `grid_rare_route` with matching `routes`, and `measure.group_by ["overlap", "q0_level"]`.
- Arms:
  - `none`;
  - `rloo` {group 32, lr LR, log_routes true};
  - `entropy_low` {rl_entropy, entropy_coef 0.01, entropy_until 200, group 32, lr LR, log_routes true};
  - `entropy_high` (same, 0.1);
  - `teacher` {sft_then_rl, sft_fraction 0.5, sft {lr LR, only_tags null}, rl {group 32, lr LR, log_routes true}}.
- `save_policies: "checkpoints"`.

- [ ] **Step 1: Write the failing tests:** `make_config()` passes `capsplit.harness.config` validation (use the loader the CLI uses). It has 6 prompts and exactly the 5 arm names. Every prompt's `demos` is its rare route. The committed `configs/rq3_grid.json` equals `make_config()`.
- [ ] **Step 2: Run.** Expect FAIL.
- [ ] **Step 3: Implement**, then run `python experiments/rq3_phase1.py config`.
- [ ] **Step 4: Smoke run:** `python -m capsplit.harness run configs/rq3_grid.json --out <scratch> ` with a copy of the config cut to seed 1000 and budget 10. Expect it to finish, with `teacher` showing SFT steps and route counts present in its training log.
- [ ] **Step 5: Run** the tests. Expect PASS.
- [ ] **Step 6: Commit:** `feat(rq3): Phase 1 config generator and config`

### Task 6: Analysis and verdicts

**Files:**
- Modify: `experiments/rq3_phase1.py`
- Test: `tests/test_rq3_phase1.py`

**Interfaces:**
- Consumes: a harness results folder (`index.json`, `<cell>/seed-<s>.policies.pt` = `{step: state_dict}`, `seed-<s>.training.json`). See `experiments/rq4_passk.py:load_units` for how to read `index.json`.
- Produces:
  - `rare_q(task, logits, pid) -> float`: exact q of the prompt's rare route via `trajectory_probs` and `solution_probs` on `task.table(pid)`.
  - `load_rows(results_dir) -> list[Row]` where `Row = (arm, seed, pid, step, q_rare, q_common, rare_samples_before_step)`. It raises `ValueError` unless every arm has seeds 0–19 (or the pilot seeds when `pilot=True`) and every checkpoint.
  - `crossings(rows, arm, layout, level, step, n=64, c=1.0) -> int`: seeds with q_rare ≥ c/n.
  - `band(count, support_max, contradict_min) -> "supported" | "contradicted" | "inconclusive"`.
  - `verdicts(rows) -> dict` for P1–P4 per design §7, including "P3 failed ⇒ P1, P2 = 'no verdict'".
  - `validity(results_dir, rows) -> dict`: `none` zero gain, Δrel + Δcap = ΔJ within 1e-9, base targets within 1%, route structure, teacher SFT ends at update 200.
  - CLI `report --results <dir> --out docs/rq3`, writing `verdicts.json`, `verdicts.md`, `tables/*.csv` (crossings at 200 and 400 per arm × layout × level, peak q/q₀ for overlap, mechanism: crossings with zero prior rare samples), and `figures/` (q(rare)/q₀ over updates per arm and layout; crossing heatmap at 200 and 400).
  - CLI `pilot --results <dir>` prints only: base target errors, J(common) per checkpoint for each LR, `teacher` crossings at 200, and the median realised rare samples in `rloo` per level. It must not compute crossings for `rloo` or the entropy arms (test this).

- [ ] **Step 1: Write the failing tests**

```python
def test_rare_q_matches_solution_probs(): ...      # Review Focus 4
def test_band_edges():
    assert band(2, 2, 10) == "supported" and band(10, 2, 10) == "contradicted" and band(5, 2, 10) == "inconclusive"
def test_p3_failure_voids_p1_p2(): ...              # synthetic rows: teacher crosses 5/20
def test_load_rows_refuses_missing_seed(tmp_path): ...  # Review Focus 5
def test_pilot_output_has_no_rloo_crossings(): ...
def test_report_end_to_end_on_tiny_run(tmp_path): ...  # budget 4, seeds 0-1 via pilot=True-style override; files written
```

- [ ] **Step 2: Run.** Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expect PASS.
- [ ] **Step 5: Commit:** `feat(rq3): Phase 1 analysis, verdicts and figures`

### Task 7: Pilot and freeze

**Files:**
- Modify: `experiments/rq3_phase1.py` (only `LR` and, if the pilot rule fires, `Q0_RARE`), `configs/rq3_grid.json` (regenerated)
- Create: `docs/rq3-phase1-preregistration.md`
- Modify: `docs/DECISIONS.md` (new RQ3P1-n rows), `docs/TASKS.md` (final-phase row: owner Bilal, status)

- [ ] **Step 1:** Run the pilot config (`make_config(seeds=PILOT_SEEDS)`) at LR ∈ {0.03, 0.1, 0.3}, then `python experiments/rq3_phase1.py pilot --results <dir>` for each. Pick the largest LR at which J(common) rises without the base targets being off. Record the numbers.
- [ ] **Step 2:** If `teacher` crosses in fewer than 4 of 5 pilot seeds at either level on D0, stop and report to Bilal. The positive control can't work as designed.
- [ ] **Step 3:** If the median realised rare samples in `rloo` at "seen" is below 1, multiply both `Q0_RARE` targets by the same factor (×3 steps) until it is ≥ 1. Re-run the pilot each time. Record every step.
- [ ] **Step 4:** Write the pre-registration. Copy design §5–7 with the final LR and targets, the pilot numbers, and the frozen thresholds. Add DECISIONS rows for LR and any target change.
- [ ] **Step 5:** Run `.venv/bin/python -m pytest -q`. Expect PASS. Then commit: `docs(rq3): freeze the Phase 1 pre-registration`.
- [ ] **Step 6:** Ask Bilal before creating the tag `rq3p1-prereg-frozen` on that commit.

### Task 8: Main run, independent check, write-up

**Files:**
- Create: `docs/rq3-phase1.md`, `docs/rq3/` (generated), and `results/published/rq3_phase1/` (metrics, logs, index; policies only if under the size the repo already publishes)
- Modify: `README.md` (status), `docs/TASKS.md`

- [ ] **Step 1:** `python -m capsplit.harness run configs/rq3_grid.json --out results/rq3_grid --workers 8`. Expect 100 runs to complete.
- [ ] **Step 2:** `python experiments/rq3_phase1.py report --results results/rq3_grid --out docs/rq3`. Expect every validity check to pass. If one fails, stop and report; do not issue verdicts.
- [ ] **Step 3:** Have a fresh subagent re-derive the P1–P4 counts and one Δcap per arm from the saved policies with its own code. Expect the counts to match exactly and Δcap within 1e-6.
- [ ] **Step 4:** Write `docs/rq3-phase1.md` in the shape of `docs/rq2-time-to-cross.md`:
  - verdicts first;
  - the overlap and mechanism results;
  - the hint-arm limit (design §6);
  - deviations (sequential teacher, step-off entropy, one world size);
  - regeneration commands.
- [ ] **Step 5:** Update the README status and the TASKS row, run the whole suite, and commit: `docs(rq3): Phase 1 results and verdicts`.
