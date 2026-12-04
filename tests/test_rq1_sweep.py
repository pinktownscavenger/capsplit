"""The RQ1 sweep's checks and report, and a 6x6 b_param seed where the two label rules differ."""
import dataclasses

import pytest

import pilot_rq1
import rq1_sweep
from capsplit.evaluate import evaluate
from capsplit.planted import SIZES, sample_cases, size_world
from capsplit.worlds import compile_grid


@pytest.fixture(scope="module")
def small():
    return compile_grid(size_world(SIZES[0]))


def test_prop2_holds_on_grid_trajectories(small):
    table, state_index = small
    for logits0, _ in sample_cases(SIZES[0].budget, 0, table, state_index).cases.values():
        assert rq1_sweep.prop2_excess(table, logits0) <= rq1_sweep.PROP2_TOL


def test_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(rq1_sweep, "SIZES", (dataclasses.replace(SIZES[0], quick_trials=1),))
    rq1_sweep.run(True, str(tmp_path / "raw"))
    summary = rq1_sweep.report(str(tmp_path / "raw"), tmp_path / "out", True)
    assert summary["cases"] == len(pilot_rq1.CASES)
    assert summary["identity_holds"] and summary["prop2_holds"]
    assert summary["new_route_crossed"] == summary["new_route_cases"] == 2
    for name in ("landing.csv", "trials.csv", "sensitivity.csv", "manifests.json", "summary.json"):
        assert (tmp_path / "out" / name).exists()


@pytest.mark.slow
def test_6x6_b_param_h12_lands_where_d2_misses():
    # Seed 2 is one of the pilot's D2 misses (docs/pilot-report.md section 3).
    size = SIZES[2]
    table, state_index = compile_grid(size_world(size))
    logits0, probs1 = sample_cases(size.budget, 2, table, state_index).cases["b_param"]
    report = evaluate(table, logits0, probs1, size.budget)
    row = pilot_rq1.h12_record(table, report)
    assert report.label == "capability"
    assert row["h12_label"] == "reweighting" and row["crossed_count"] == 0
