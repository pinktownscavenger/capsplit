"""Tests for RQ3 Phase 1 (docs/rq3-phase1-design.md, docs/rq3-phase1-plan.md)."""
from __future__ import annotations

import pytest

from capsplit.harness.tasks.grid import DEFAULT_VARIANTS, GridTask, _route_actions, shortest_routes
from rq3_phase1 import D0_RARE, D0_WALLS, LAYOUTS, OVERLAP


def variant(layout: str, **extra) -> dict:
    walls = LAYOUTS[layout][0]
    return {"start": [0, 0], "goal": [4, 4], "walls": [list(w) for w in walls], "split": "train", **extra}


D0 = variant("D0")


# ---------------------------------------------------------------- Task 1: variant tags and demos

def test_variant_tags_merge():
    task = GridTask(n=5, H=8, variants=[{**D0, "tags": {"overlap": "0", "q0_level": "seen"}}])
    assert task.prompts()[0].tags == {"split": "train", "overlap": "0", "q0_level": "seen"}


def test_variant_tag_clash_raises():
    with pytest.raises(ValueError):
        GridTask(n=5, H=8, variants=[{**D0, "tags": {"split": "x"}}])


def test_demos_override():
    task = GridTask(n=5, H=8, variants=[{**D0, "demos": [[list(c) for c in D0_RARE]]}])
    assert tuple(task.demonstrations(0)) == (_route_actions(D0_RARE),)


def test_demos_must_be_shortest_routes():
    with pytest.raises(ValueError):
        GridTask(n=5, H=8, variants=[{**D0, "demos": [[list(c) for c in D0_RARE[:-1]]]}])


def test_no_new_keys_same_prompts():
    assert GridTask().prompts() == GridTask(variants=DEFAULT_VARIANTS).prompts()
    assert GridTask().demonstrations(0) == GridTask(variants=DEFAULT_VARIANTS).demonstrations(0)


@pytest.mark.parametrize("layout", ["D0", "D2", "D4"])
def test_layouts_route_structure(layout):
    _, common, rare = LAYOUTS[layout]
    world = GridTask(n=5, H=8, variants=[variant(layout)]).world(0)
    assert sorted(shortest_routes(world)) == sorted([common, rare])
    shared_moves = next(i for i, (a, b) in enumerate(zip(common, rare)) if a != b) - 1
    assert shared_moves == OVERLAP[layout]
    assert D0_WALLS == LAYOUTS["D0"][0]


# ---------------------------------------------------------------- Task 2: grid_rare_route base

import numpy as np  # noqa: E402

from capsplit.harness.registry import BASES  # noqa: E402


def route_cells(route) -> list:
    return [list(c) for c in route]


def make(layout: str, q0_rare: float, **params):
    _, common, rare = LAYOUTS[layout]
    task = GridTask(n=5, H=8, variants=[variant(layout)])
    routes = [{"common": route_cells(common), "rare": route_cells(rare), "q0_rare": q0_rare}]
    return task, BASES.create("grid_rare_route", routes=routes, **params)


@pytest.mark.parametrize("layout", ["D0", "D2", "D4"])
@pytest.mark.parametrize("q0", [2.3e-5, 2.3e-4])
def test_base_hits_targets(layout, q0):
    task, base = make(layout, q0)
    _, info = base.build(task, seed=1000)
    assert info["q0_common"][0] == pytest.approx(0.2, rel=0.01)
    assert info["q0_rare"][0] == pytest.approx(q0, rel=0.01)


@pytest.mark.parametrize("layout", ["D0", "D2", "D4"])
def test_shared_cells_get_no_rare_bonus(layout):
    _, common, rare = LAYOUTS[layout]
    task, base_a = make(layout, 2.3e-5)
    _, base_b = make(layout, 2.3e-4)
    la = base_a.build(task, seed=3)[0].logits.detach().numpy()[0]
    lb = base_b.build(task, seed=3)[0].logits.detach().numpy()[0]
    index = task.state_index(0)
    split = OVERLAP[layout]  # rare[split] is the last shared cell
    own = {index[c] for c in rare[split + 1 : -1]}
    differ = {i for i in range(la.shape[0]) if not np.array_equal(la[i], lb[i])}
    assert differ == own


def test_unreachable_target_raises():
    task, base = make("D0", 0.9)
    with pytest.raises(ValueError, match="prompt 0 seed 1000"):
        base.build(task, seed=1000)


def test_rare_route_not_shortest_raises():
    task = GridTask(n=5, H=8, variants=[variant("D0")])
    bad = [{"common": route_cells(LAYOUTS["D0"][1]), "rare": route_cells(LAYOUTS["D2"][2]), "q0_rare": 1e-4}]
    with pytest.raises(ValueError, match="prompt 0"):
        BASES.create("grid_rare_route", routes=bad).build(task, seed=0)


def test_unknown_param_raises():
    with pytest.raises(ValueError):
        BASES.create("grid_rare_route", routes=[], bogus=1)


def test_seeds_differ_and_repeat():
    task, base = make("D0", 2.3e-4)
    a = base.build(task, seed=1)[0].logits.detach().numpy()
    assert np.array_equal(a, base.build(task, seed=1)[0].logits.detach().numpy())
    assert not np.array_equal(a, base.build(task, seed=2)[0].logits.detach().numpy())


# ---------------------------------------------------------------- Task 3: entropy_until

import torch  # noqa: E402

from capsplit.harness.registry import TRAINERS  # noqa: E402


def params_after(trainer: str, budget: int = 6, **params) -> torch.Tensor:
    task, base = make("D0", 2.3e-4)
    policy, _ = base.build(task, seed=0)
    TRAINERS.create(trainer, group=4, lr=0.1, **params).train(
        policy, task, budget, 0, [0], [], lambda *args, **kwargs: None
    )
    return policy.logits.detach().clone()


def test_entropy_until_zero_equals_rloo():
    assert torch.equal(params_after("rl_entropy", entropy_coef=0.1, entropy_until=0), params_after("rloo"))


def test_entropy_until_budget_equals_constant_bonus():
    assert torch.equal(
        params_after("rl_entropy", entropy_coef=0.1, entropy_until=6), params_after("rl_entropy", entropy_coef=0.1)
    )


def test_entropy_until_switches_off_midway():
    a = params_after("rl_entropy", entropy_coef=0.1, entropy_until=3)
    assert not torch.equal(a, params_after("rloo"))
    assert not torch.equal(a, params_after("rl_entropy", entropy_coef=0.1))


# ---------------------------------------------------------------- Task 4: per-route sample counts

import hashlib  # noqa: E402
from pathlib import Path  # noqa: E402

from capsplit.harness.interfaces import Rollout  # noqa: E402
from capsplit.harness.trainers.rl import SampleLog  # noqa: E402

D0_COMMON = LAYOUTS["D0"][1]


def route_key(route) -> str:
    return ">".join(f"{r},{c}" for r, c in route)


def d0_rollout() -> tuple:
    """5 episodes on prompt 0: 2 common, 1 rare, 2 failures (a bump at the start)."""
    task = GridTask(n=5, H=8, variants=[variant("D0")])
    common, rare = _route_actions(D0_COMMON), _route_actions(D0_RARE)
    fail = (0,) * 8  # up from (0, 0) bumps the edge every step
    actions = [common, rare, fail, common, fail]
    rollout = Rollout(
        prompt_ids=[0] * 5, actions=actions, log_prob=torch.zeros(5), entropy=torch.zeros(5), n_forced=[0] * 5
    )
    rewards = torch.tensor([1.0 if task.verify(0, a) else 0.0 for a in actions])
    solutions = [task.solution_of(0, a) for a in actions]
    return rollout, rewards, solutions


def test_route_counts_match_hand_count():
    rollout, rewards, solutions = d0_rollout()
    assert rewards.tolist() == [1.0, 1.0, 0.0, 1.0, 0.0]
    log = SampleLog([0], [1, 2])
    log.record(1, rollout, rewards, solutions=solutions)
    counts = log.to_dict()["prompts"]["0"]["route_samples_by_checkpoint"]
    assert counts == {route_key(D0_COMMON): {"1": 2, "2": 2}, route_key(D0_RARE): {"1": 1, "2": 1}}


def test_no_route_key_by_default():
    rollout, rewards, _ = d0_rollout()
    log = SampleLog([0], [1])
    log.record(1, rollout, rewards)
    assert "route_samples_by_checkpoint" not in log.to_dict()["prompts"]["0"]


def test_merge_offsets_route_counts():
    rollout, rewards, solutions = d0_rollout()
    first, later = SampleLog([0], [2, 5]), SampleLog([0], [1, 3])
    later.record(1, rollout, rewards, solutions=solutions)
    first.merge(later, offset=2)
    counts = first.to_dict()["prompts"]["0"]["route_samples_by_checkpoint"]
    assert counts[route_key(D0_RARE)] == {"2": 0, "5": 1}


def test_rloo_log_routes_records_counts():
    task, base = make("D0", 2.3e-4)
    policy, _ = base.build(task, seed=0)
    trainer = TRAINERS.create("rloo", group=4, lr=0.1, log_routes=True)
    trainer.train(policy, task, 3, 0, [0], [3], lambda *args, **kwargs: None)
    entry = trainer.training_log()["prompts"]["0"]
    assert sum(v["3"] for v in entry["route_samples_by_checkpoint"].values()) == entry["correct_by_checkpoint"]["3"]


def test_rloo_log_routes_off_by_default():
    task, base = make("D0", 2.3e-4)
    policy, _ = base.build(task, seed=0)
    trainer = TRAINERS.create("rloo", group=4, lr=0.1)
    trainer.train(policy, task, 2, 0, [0], [2], lambda *args, **kwargs: None)
    assert "route_samples_by_checkpoint" not in trainer.training_log()["prompts"]["0"]


# sha256 of every seed file `configs/grid_example.json` wrote at commit 5fdbac8 (before any RQ3
# Phase 1 code change), with this repo's .venv. Metrics and training logs must stay identical.
GRID_EXAMPLE_HASHES = {
    "grid_example/1b26751f7214/seed-0.metrics.json": "b5a5d0690d4988fbeabc39433c38435b0e92cf64b26aa0199f521974a18e3db3",
    "grid_example/1b26751f7214/seed-1.metrics.json": "b6c9bffaba3a22a60b27c3195126a3c4c014bec2be36a1db128912914b724625",
    "grid_example/1b26751f7214/seed-2.metrics.json": "83304a2e72e1bd2c9bd11931cabafe524afb8f2eb70f846375db974f125daaf9",
    "grid_example/2bdac1c67ab4/seed-0.metrics.json": "19331587865e4a62e19f8fb45871a1848d2769db93028dfa07a137cf6d766cfb",
    "grid_example/2bdac1c67ab4/seed-0.training.json": "e14b179f83adb89885d04343d5c780efcc14cd3a22ebadd1cf00baac2c85711f",
    "grid_example/2bdac1c67ab4/seed-1.metrics.json": "c3a3148672f6bcd84549a6d1728d9b3dc5c4538cbe494b3745f300d35e6498d0",
    "grid_example/2bdac1c67ab4/seed-1.training.json": "6fc02658bd6bcb469c77c1a15929824081f8eb38c123d631748612831d6a72fe",
    "grid_example/2bdac1c67ab4/seed-2.metrics.json": "e8c126914765ce938973b249e746fcf7e72e4f8ab78745851f410e3c27d9903e",
    "grid_example/2bdac1c67ab4/seed-2.training.json": "20a356c8a488c20fd62e6f55c39fbfdaa4f31736fb0d4e739243090af5caaf83",
    "grid_example/6d8cca421e14/seed-0.metrics.json": "34e6ec868c55e78c42d56700121bfcb16df338ef1ea70f7787c15317255ec99e",
    "grid_example/6d8cca421e14/seed-1.metrics.json": "bda70832ac4fdba1672b6e14f776c2850e6a588a1991f1ebb3d38f762f40f674",
    "grid_example/6d8cca421e14/seed-2.metrics.json": "a1d0f5f94fb38a85076a6b38e1aeea23e906da10e98b41466fe7abc5782d322a",
}


@pytest.mark.slow
def test_grid_example_outputs_unchanged(tmp_path):
    from capsplit.harness.runner import run_experiment

    root = Path(__file__).resolve().parents[1]
    run_experiment(str(root / "configs" / "grid_example.json"), out_root=str(tmp_path))
    got = {
        str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("seed-*.json")
    }
    assert got == GRID_EXAMPLE_HASHES


# ---------------------------------------------------------------- Task 5: config generator

import json  # noqa: E402

import rq3_phase1  # noqa: E402
from capsplit.harness.config import parse_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_make_config_is_valid():
    cfg = parse_config(rq3_phase1.make_config())
    assert [a.name for a in cfg.arms] == ["none", "rloo", "entropy_low", "entropy_high", "teacher"]
    assert cfg.seeds == tuple(range(20)) and cfg.budget == 400
    assert cfg.checkpoints == (0, 25, 50, 100, 200, 300, 400)


def test_config_prompts_and_demos():
    data = rq3_phase1.make_config()
    variants = data["task"]["params"]["variants"]
    assert [(v["tags"]["overlap"], v["tags"]["q0_level"]) for v in variants] == [
        ("0", "unseen"), ("0", "seen"), ("2", "unseen"), ("2", "seen"), ("4", "unseen"), ("4", "seen")
    ]
    routes = data["base"]["params"]["routes"]
    for v, r in zip(variants, routes):
        assert v["demos"] == [r["rare"]]
    assert [r["q0_rare"] for r in routes] == [6.9e-5, 6.9e-4] * 3


def test_entropy_and_teacher_switch_off_at_200():
    arms = {a["name"]: a for a in rq3_phase1.make_config()["arms"]}
    assert arms["entropy_low"]["params"]["entropy_until"] == 200
    assert arms["entropy_high"]["params"]["entropy_coef"] == 0.1
    assert arms["teacher"]["params"]["sft_fraction"] == 0.5
    assert all(arms[a]["params"].get("log_routes") or arms[a]["params"].get("rl", {}).get("log_routes")
               for a in ("rloo", "entropy_low", "entropy_high", "teacher"))


def test_committed_config_matches_generator():
    assert json.loads((ROOT / "configs" / "rq3_grid.json").read_text()) == rq3_phase1.make_config()


def test_sft_then_rl_passes_new_rl_params():
    task, base = make("D0", 2.3e-4)
    policy, _ = base.build(task, seed=0)
    trainer = TRAINERS.create("sft_then_rl", sft_fraction=0.5, sft={"lr": 0.1, "only_tags": None},
                              rl={"group": 4, "lr": 0.1, "log_routes": True, "entropy_until": 1})
    trainer.train(policy, task, 4, 0, [0], [2, 4], lambda *args, **kwargs: None)
    assert "route_samples_by_checkpoint" in trainer.training_log()["prompts"]["0"]


# ---------------------------------------------------------------- Task 6: analysis and verdicts

from capsplit.engine import solution_probs, trajectory_probs  # noqa: E402
from rq3_phase1 import Row, band, crossings, load_rows, pilot_summary, rare_q, report, verdicts  # noqa: E402


def test_rare_q_matches_solution_probs():
    task = GridTask(**rq3_phase1.make_config()["task"]["params"])
    policy, _ = BASES.create("grid_rare_route", **rq3_phase1.make_config()["base"]["params"]).build(task, seed=5)
    logits = policy.logits.detach().numpy()
    for pid, (layout, _) in enumerate(rq3_phase1.prompt_order()):
        table = task.table(pid)
        probs = trajectory_probs(table, policy.state_logits(task, pid))
        want = solution_probs(table, probs)[table.solutions.index(LAYOUTS[layout][2])]
        assert rare_q(task, logits, pid) == pytest.approx(float(want), rel=1e-12)


def test_band_edges():
    assert band(2, 2, 10) == "supported"
    assert band(10, 2, 10) == "contradicted"
    assert band(5, 2, 10) == "inconclusive"


def rows_for(counts: dict, step: int, q0: float = 1e-4) -> list:
    """Synthetic rows: counts[(arm, layout, level)] = seeds (of 20) whose rare q crosses 1/64 at `step`."""
    rows = []
    for (arm, layout, level), k in counts.items():
        pid = rq3_phase1.prompt_order().index((layout, level))
        for seed in range(20):
            rows.append(Row(arm, seed, pid, 0, q0, 0.2, 0))
            rows.append(Row(arm, seed, pid, step, 0.5 if seed < k else q0, 0.2, 0))
    return rows


def synthetic(teacher_200: int, rloo_400: int = 0) -> list:
    rows = []
    for level in ("unseen", "seen"):
        rows += rows_for({("teacher", "D0", level): teacher_200}, 200)
        rows += rows_for({("teacher", "D0", level): 15}, 400)
        rows += rows_for({("rloo", "D0", level): rloo_400}, 400)
        for arm in ("entropy_low", "entropy_high"):
            rows += rows_for({(arm, "D0", level): 0}, 400)
    return rows


def test_verdicts_supported_case():
    v = verdicts(synthetic(teacher_200=20))
    assert v["P3"]["verdict"] == "supported"
    assert v["P1"]["verdict"] == "supported" and v["P2"]["verdict"] == "supported"
    assert v["P4"]["verdict"] == "supported"
    assert v["P1"]["counts"] == {"unseen": 0, "seen": 0}


def test_verdicts_contradiction_case():
    assert verdicts(synthetic(teacher_200=20, rloo_400=12))["P1"]["verdict"] == "contradicted"


def test_p3_failure_voids_p1_p2():
    v = verdicts(synthetic(teacher_200=5))
    assert v["P3"]["verdict"] == "contradicted"
    assert v["P1"]["verdict"] == "no verdict" and v["P2"]["verdict"] == "no verdict"


def test_crossings_counts_seeds():
    rows = rows_for({("rloo", "D2", "seen"): 7}, 400)
    assert crossings(rows, "rloo", "D2", "seen", 400) == 7
    assert crossings(rows, "rloo", "D2", "seen", 400, n=16, c=0.5) == 7


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    from capsplit.harness.runner import run_experiment

    out = tmp_path_factory.mktemp("rq3")
    path = out / "tiny.json"
    path.write_text(json.dumps(rq3_phase1.make_config(seeds=[0, 1], name="tiny", budget=4, checkpoints=[0, 2, 4])))
    run_experiment(str(path), out_root=str(out))
    return out / "tiny"


def test_load_rows_reads_every_checkpoint(tiny_run):
    rows = load_rows(tiny_run, seeds=(0, 1))
    assert len(rows) == 5 * 2 * 6 * 3  # arms x seeds x prompts x checkpoints
    assert {r.arm for r in rows} == {"none", "rloo", "entropy_low", "entropy_high", "teacher"}


def test_load_rows_refuses_missing_seed(tiny_run):
    with pytest.raises(ValueError, match="seed"):
        load_rows(tiny_run, seeds=(0, 1, 2))


def test_pilot_output_has_no_rloo_crossings(tiny_run):
    summary = pilot_summary(tiny_run, seeds=(0, 1))
    text = json.dumps(summary)
    assert "teacher_crossings" in summary
    assert set(summary["teacher_crossings"]) == {"unseen", "seen"}
    for arm in ("rloo", "entropy_low", "entropy_high"):
        assert f'"{arm}_crossings"' not in text
    assert set(summary["rloo_rare_samples_median"]) == {"unseen", "seen"}


def test_report_end_to_end_on_tiny_run(tiny_run, tmp_path):
    out = tmp_path / "rq3"
    result = report(tiny_run, out, seeds=(0, 1), figures=False)
    assert (out / "verdicts.json").exists() and (out / "verdicts.md").exists()
    assert (out / "tables" / "crossings.csv").exists() and (out / "tables" / "overlap.csv").exists()
    assert (out / "tables" / "mechanism.csv").exists()
    checks = result["validity"]
    assert checks["none_zero_gain"] and checks["split_adds_up"] and checks["base_targets"]
    assert checks["route_structure"] and checks["teacher_sft_ends"]


# ---------------------------------------------------------------- final review fixes

import shutil  # noqa: E402

from rq3_phase1 import validity  # noqa: E402


def test_validity_fails_when_base_info_is_missing(tiny_run, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(tiny_run, copy)
    shutil.rmtree(copy / "bases")
    rows = load_rows(copy, seeds=(0, 1))
    assert validity(copy, rows, seeds=(0, 1))["base_targets"] is False


def test_report_refuses_when_verdict_steps_are_not_checkpoints(tiny_run, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(tiny_run, copy)
    index = json.loads((copy / "index.json").read_text())
    index["checkpoints"] = [0, 4]  # drops update 2, where the tiny run's interventions stop
    (copy / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="checkpoint"):
        report(copy, tmp_path / "out", seeds=(0, 1), figures=False)


def test_report_writes_split_table_with_d2_label(tiny_run, tmp_path):
    report(tiny_run, tmp_path / "out", seeds=(0, 1), figures=False)
    import csv as _csv

    with open(tmp_path / "out" / "tables" / "split.csv") as f:
        rows = list(_csv.DictReader(f))
    assert {"arm", "step", "group", "mean_delta_cap", "mean_delta_rel", "mean_delta_total", "labels", "d2_labels"} <= set(rows[0])
    assert {int(r["step"]) for r in rows} == {0, 2, 4}
    assert {r["arm"] for r in rows} == set(rq3_phase1.ARMS)
