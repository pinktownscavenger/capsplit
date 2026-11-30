"""RQ1 sweep: do frozen planted cases land in their predicted 2x2 cell?

Each case gets two labels: H12/H39 (primary, decision F-1) and D2 (sensitivity check).

Run: python experiments/pilot_rq1.py [--quick]
"""
import argparse
import time

import numpy as np

from capsplit.evaluate import evaluate
from capsplit.harness.backends.exact import h12_label
from capsplit.planted import EXPECTED, SIZES, sample_cases, size_world
from capsplit.runlog import run_dir, save_seed
from capsplit.tempering import frontier
from capsplit.worlds import compile_grid

CASES = tuple(EXPECTED)
C_VALUES = (0.5, 1.0, 3.0, 5.0)
THRESHOLD_FACTORS = (0.0, 0.1, 1.0)  # reach_threshold as a multiple of c/N


def h12_record(table, report) -> dict:
    """H12/H39 label of one report, with the crossed solutions behind its reach axis."""
    crossed = np.array([s in report.crossed for s in table.solutions])
    return {
        "h12_label": h12_label(bool(report.crossed), report.j_gap),
        "crossed": crossed,
        "crossed_count": int(crossed.sum()),
        "crossed_mass": float(sum(q1 for _, q1 in report.crossed.values())),
    }


def run_trial(table, state_index, n: int, seed: int) -> dict:
    """One row per case, plus labels over (c, threshold factor)."""
    planted = sample_cases(n, seed, table, state_index)
    frontiers: dict = {}
    rows = {name: [] for name in ("delta_rel", "delta_cap", "delta_j", "excess", "j_gap")}
    labels, sensitivity = [], []
    h12_rows, h12_sensitivity = [], []
    for case in CASES:
        logits0, probs1 = planted.cases[case]
        best = frontiers.setdefault(id(logits0), frontier(table, logits0))
        report = evaluate(table, logits0, probs1, n, frontier_result=best)
        labels.append(report.label)
        h12_rows.append(h12_record(table, report))
        h12_sensitivity.append(
            [
                h12_record(table, evaluate(table, logits0, probs1, n, c=c, frontier_result=best))["h12_label"]
                for c in C_VALUES
            ]
        )
        for name in rows:
            rows[name].append(getattr(report, name))
        sensitivity.append(
            [
                [
                    evaluate(
                        table, logits0, probs1, n, c=c, frontier_result=best, reach_threshold=factor * c / n
                    ).label
                    for factor in THRESHOLD_FACTORS
                ]
                for c in C_VALUES
            ]
        )
    return {
        "cases": np.array(CASES),
        "label": np.array(labels),  # D2
        "sensitivity": np.array(sensitivity),  # D2 labels: (cases, c values, threshold factors)
        "h12_sensitivity": np.array(h12_sensitivity),  # (cases, c values)
        **{name: np.array([row[name] for row in h12_rows]) for name in h12_rows[0]},  # "crossed": (cases, solutions)
        **{name: np.array(values) for name, values in rows.items()},
    }


def print_size(size, results: list, seconds: float) -> None:
    trials = len(results)
    print(f"\n{size.grid}x{size.grid} H={size.horizon} N={size.budget}, {trials} trials, {seconds:.0f} s")
    labels = np.array([r["label"] for r in results])
    h12 = np.array([r["h12_label"] for r in results])
    print(f"  {'':9s} {'H12':>7s} {'D2':>7s}")
    for i, case in enumerate(CASES):
        counts = [f"{(table[:, i] == EXPECTED[case]).sum()}/{trials}" for table in (h12, labels)]
        print(f"  {case:9s} {counts[0]:>7s} {counts[1]:>7s}")
    for seed, result in enumerate(results):
        for i, case in enumerate(CASES):
            for rule, key in (("H12", "h12_label"), ("D2", "label")):
                if result[key][i] != EXPECTED[case]:
                    print(
                        f"  MISS {rule} {case} seed={seed}: {result[key][i]}, delta_cap={result['delta_cap'][i]:+.4f}, "
                        f"j_gap={result['j_gap'][i]:+.4f}"
                    )

    print("  H12 beyond-reach labels (review finding M4):")
    negative = total = 0
    for i, case in enumerate(CASES):
        rows = [r for r in results if r["crossed_count"][i] > 0]
        if not rows:
            continue
        count = np.array([r["crossed_count"][i] for r in rows])
        mass = np.array([r["crossed_mass"][i] for r in rows])
        delta_cap = np.array([r["delta_cap"][i] for r in rows])
        negative += int((delta_cap < 0).sum())
        total += len(rows)
        print(
            f"    {case:9s} {len(rows)}/{trials}: crossed_count {count.min()}..{count.max()}, "
            f"crossed_mass {mass.min():.4f}..{mass.max():.4f}, delta_cap {delta_cap.min():+.4f}..{delta_cap.max():+.4f}"
        )
    print(f"    delta_cap < 0 in {negative}/{total}")

    print("  H12 landing by c:")
    h12_sensitivity = np.array([r["h12_sensitivity"] for r in results])
    print(f"    {'':9s} " + " ".join(f"{f'c={c}':>7s}" for c in C_VALUES))
    for i, case in enumerate(CASES):
        cells = [f"{(h12_sensitivity[:, i, ci] == EXPECTED[case]).sum()}/{trials}" for ci in range(len(C_VALUES))]
        print(f"    {case:9s} " + " ".join(f"{cell:>7s}" for cell in cells))

    print("  D2 landing by c and reach threshold (multiple of c/N):")
    sensitivity = np.array([r["sensitivity"] for r in results])
    header = " ".join(f"c={c}/t={f}" for c in C_VALUES for f in THRESHOLD_FACTORS)
    print(f"    {'':9s} {header}")
    for i, case in enumerate(CASES):
        cells = [
            f"{(sensitivity[:, i, ci, fi] == EXPECTED[case]).sum()}/{trials}".rjust(len(f"c={c}/t={f}"))
            for ci, c in enumerate(C_VALUES)
            for fi, f in enumerate(THRESHOLD_FACTORS)
        ]
        print(f"    {case:9s} {' '.join(cells)}")


def main(quick: bool = False) -> None:
    for size in SIZES:
        trials = size.quick_trials if quick else size.trials
        start = time.perf_counter()
        table, state_index = compile_grid(size_world(size))
        directory = run_dir(
            "pilot_rq1",
            {"grid": size.grid, "horizon": size.horizon, "n": size.budget, "c_values": C_VALUES,
             "threshold_factors": THRESHOLD_FACTORS},
        )
        results = []
        for seed in range(trials):
            result = run_trial(table, state_index, size.budget, seed)
            save_seed(directory, seed, **result)
            results.append(result)
        print_size(size, results, time.perf_counter() - start)
        print(f"  wrote {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="run 5, 2 and 1 trials by size")
    main(parser.parse_args().quick)
