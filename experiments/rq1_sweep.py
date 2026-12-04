"""RQ1 final sweep: the frozen planted sweep, with checks and published tables.

Planted cases, sizes, seeds and labels come unchanged from `capsplit.planted` and
`pilot_rq1.run_trial`. See docs/rq1-preregistration.md.

Run:    python experiments/rq1_sweep.py run
Report: python experiments/rq1_sweep.py report
"""
import argparse
import csv
import json
import pathlib
import time

import numpy as np

from capsplit.engine import solution_probs, table_success_prob, trajectory_log_probs, trajectory_probs
from capsplit.planted import EXPECTED, SIZES, sample_cases, size_world
from capsplit.runlog import load_seeds, run_dir, save_seed
from capsplit.tempering import DEFAULT_BETAS
from capsplit.worlds import compile_grid
from pilot_rq1 import C_VALUES, CASES, THRESHOLD_FACTORS, run_trial

OUT = pathlib.Path("results/published/rq1")
PROP2_TOL = 1e-9  # slack on the log of the bound
IDENTITY_TOL = 1e-9


def config(size, trials: int) -> dict:
    return {
        "grid": size.grid, "horizon": size.horizon, "n": size.budget, "trials": trials,
        "c_values": C_VALUES, "threshold_factors": THRESHOLD_FACTORS,
    }


def prop2_excess(table, logits, betas=DEFAULT_BETAS) -> float:
    """Largest log(P_beta/P0) - (beta-1) log(P0/U) over beta >= 1, both families. <= 0 if the bound holds."""
    log_p0 = trajectory_log_probs(table, logits)
    support = np.isfinite(log_p0)
    log_u = {"per_step": -table.horizon * np.log(table.n_actions), "sequence": -np.log(support.sum())}
    worst = -np.inf
    for beta in betas[betas >= 1.0]:
        z = beta * log_p0[support]
        top = z.max()
        tempered = {
            "per_step": trajectory_log_probs(table, logits, beta)[support],
            "sequence": z - top - np.log(np.exp(z - top).sum()),
        }
        for family, log_pb in tempered.items():
            excess = log_pb - log_p0[support] - (beta - 1.0) * (log_p0[support] - log_u[family])
            worst = max(worst, float(excess.max()))
    return worst


def checks(table, state_index, n: int, seed: int, result: dict) -> dict:
    """Ground-truth and identity checks on one trial, computed apart from `evaluate`."""
    planted = sample_cases(n, seed, table, state_index)
    rare = table.solutions.index(planted.routes["rare"])
    residual, prop2, rare_q0, done = [], [], [], {}
    for i, case in enumerate(CASES):
        logits0, probs1 = planted.cases[case]
        probs0 = trajectory_probs(table, logits0)
        change = table_success_prob(table, probs1) - table_success_prob(table, probs0)
        residual.append(abs(result["delta_rel"][i] + result["delta_cap"][i] - change))
        if id(logits0) not in done:  # cases from one base share the logits array
            done[id(logits0)] = (prop2_excess(table, logits0), solution_probs(table, probs0)[rare])
        prop2.append(done[id(logits0)][0])
        rare_q0.append(done[id(logits0)][1])
    return {
        "identity_residual": np.array(residual),
        "prop2_excess": np.array(prop2),
        "rare_q0": np.array(rare_q0),
        "rare_crossed": result["crossed"][:, rare],
    }


def run(quick: bool, root: str) -> None:
    for size in SIZES:
        trials = size.quick_trials if quick else size.trials
        start = time.perf_counter()
        table, state_index = compile_grid(size_world(size))
        directory = run_dir("rq1", config(size, trials), root=root)
        for seed in range(trials):
            result = run_trial(table, state_index, size.budget, seed)
            save_seed(directory, seed, **result, **checks(table, state_index, size.budget, seed, result))
            print(f"{size.grid}x{size.grid} seed {seed} done, {time.perf_counter() - start:.0f} s", flush=True)


def write_csv(path: pathlib.Path, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: pathlib.Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def report(root: str, out: pathlib.Path = OUT, quick: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    landing, trial_rows, sensitivity, manifests = [], [], [], []
    for size in SIZES:
        trials = size.quick_trials if quick else size.trials
        directory = run_dir("rq1", config(size, trials), root=root)
        results = load_seeds(directory)
        if len(results) != trials:
            raise SystemExit(f"{directory}: {len(results)} of {trials} seeds")
        manifests.append(json.loads((directory / "manifest.json").read_text()))
        name = f"{size.grid}x{size.grid}"
        for i, case in enumerate(CASES):
            expected = EXPECTED[case]
            landing.append({
                "size": name, "horizon": size.horizon, "n": size.budget, "case": case, "expected": expected,
                "trials": trials,
                "h12_landed": sum(str(r["h12_label"][i]) == expected for r in results),
                "d2_landed": sum(str(r["label"][i]) == expected for r in results),
            })
            for ci, c in enumerate(C_VALUES):
                row = {"size": name, "case": case, "c": c, "trials": trials,
                       "h12_landed": sum(str(r["h12_sensitivity"][i, ci]) == expected for r in results)}
                for fi, factor in enumerate(THRESHOLD_FACTORS):
                    row[f"d2_landed_t{factor}"] = sum(str(r["sensitivity"][i, ci, fi]) == expected for r in results)
                sensitivity.append(row)
            for r in results:
                floats = ("delta_rel", "delta_cap", "delta_j", "j_gap", "excess", "crossed_mass", "rare_q0",
                          "identity_residual", "prop2_excess")
                trial_rows.append({
                    "size": name, "seed": r["seed"], "case": case, "expected": expected,
                    "h12_label": str(r["h12_label"][i]), "d2_label": str(r["label"][i]),
                    **{key: float(r[key][i]) for key in floats},
                    "crossed_count": int(r["crossed_count"][i]), "rare_crossed": bool(r["rare_crossed"][i]),
                })
    write_csv(out / "landing.csv", landing)
    write_csv(out / "trials.csv", trial_rows)
    write_csv(out / "sensitivity.csv", sensitivity)
    write_json(out / "manifests.json", manifests)

    beyond = [r for r in trial_rows if r["crossed_count"] > 0]
    new_route = [r for r in trial_rows if r["case"].startswith("c_")]
    summary = {
        "cases": len(trial_rows),
        "h12_misses": sum(r["h12_label"] != r["expected"] for r in trial_rows),
        "d2_misses": sum(r["d2_label"] != r["expected"] for r in trial_rows),
        "max_identity_residual": max(r["identity_residual"] for r in trial_rows),
        "identity_holds": all(r["identity_residual"] <= IDENTITY_TOL for r in trial_rows),
        "max_prop2_excess": max(r["prop2_excess"] for r in trial_rows),
        "prop2_holds": all(r["prop2_excess"] <= PROP2_TOL for r in trial_rows),
        "new_route_cases": len(new_route),
        "new_route_crossed": sum(r["rare_crossed"] for r in new_route),
        "beyond_reach": len(beyond),
        "beyond_reach_negative_delta_cap": sum(r["delta_cap"] < 0 for r in beyond),
        "commits": sorted({str(m["commit"]) for m in manifests}),
        "any_dirty": any(m["dirty"] is not False for m in manifests),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--root", default="results")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    if args.command == "run":
        run(args.quick, args.root)
    else:
        report(args.root, pathlib.Path(args.out), args.quick)
