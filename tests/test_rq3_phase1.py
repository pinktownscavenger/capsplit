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
