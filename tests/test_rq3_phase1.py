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
