"""The RQ1 driver records the primary H12/H39 label beside D2 (review finding M1, decision F-1)."""
import numpy as np
import pytest

import pilot_rq1
from capsplit.engine import TrajectoryTable
from capsplit.evaluate import evaluate
from capsplit.planted import SIZES, size_world
from capsplit.worlds import compile_grid


def one_step_table(n_actions: int, n_correct: int) -> TrajectoryTable:
    """One state, one step; the first `n_correct` actions are each their own correct solution."""
    solution_ids = np.full(n_actions, -1, dtype=np.int32)
    solution_ids[:n_correct] = np.arange(n_correct)
    return TrajectoryTable(
        index=np.arange(n_actions, dtype=np.int32).reshape(n_actions, 1),
        solution_ids=solution_ids,
        solutions=tuple(range(n_correct)),
        n_states=1,
        n_actions=n_actions,
        horizon=1,
    )


def score(q0, q1, n_correct, n):
    table = one_step_table(len(q0), n_correct)
    return table, evaluate(table, np.log(q0)[None, :], np.array(q1), n)


def test_spread_gain_without_a_crossing_is_not_beyond_reach():
    # Five rare solutions each go 0.02 -> 0.06, below the 1/N = 0.1 line: delta_cap = 0.2, nothing crosses.
    # The base is uniform over 50 actions, so tempering can't change it.
    q0 = [0.02] * 50
    q1 = [0.06] * 5 + [0.7 / 45] * 45
    table, report = score(q0, q1, 5, 10)
    assert report.label == "capability"  # D2
    row = pilot_rq1.h12_record(table, report)
    assert row["h12_label"] == "reweighting"
    assert row["crossed_count"] == 0 and row["crossed_mass"] == 0.0
    assert not row["crossed"].any()


def test_one_crossing_with_negative_delta_cap_is_beyond_reach():
    # Review finding M4: solution 1 crosses while delta_cap is negative.
    q0 = [0.5, 0.009, 0.009, 0.482]
    q1 = [0.5, 0.010, 0.0, 0.49]
    table, report = score(q0, q1, 3, 100)
    row = pilot_rq1.h12_record(table, report)
    assert report.delta_cap < 0
    assert row["h12_label"] in ("capability", "compounded_sharpening")
    assert row["crossed_count"] == 1
    assert row["crossed_mass"] == pytest.approx(0.010)
    assert row["crossed"].tolist() == [False, True, False]


def test_run_trial_saves_both_labels():
    size = SIZES[0]
    table, state_index = compile_grid(size_world(size))
    result = pilot_rq1.run_trial(table, state_index, size.budget, 0)
    cases = len(pilot_rq1.CASES)
    assert result["label"].shape == result["h12_label"].shape == (cases,)
    assert result["crossed"].shape == (cases, len(table.solutions))
    assert (result["crossed"].sum(axis=1) == result["crossed_count"]).all()
    assert result["h12_sensitivity"].shape == (cases, len(pilot_rq1.C_VALUES))
    default_c = pilot_rq1.C_VALUES.index(1.0)
    assert (result["h12_sensitivity"][:, default_c] == result["h12_label"]).all()
