"""RQ3 Phase 1: tabular interventions in the 5x5, H = 8 grid world (docs/rq3-phase1-design.md).

Frozen constants live at the top of this file.

    python experiments/rq3_phase1.py config                                  # write configs/rq3_grid.json
    python -m capsplit.harness run configs/rq3_grid.json --out results --workers 8
    python experiments/rq3_phase1.py report --results results/rq3_grid       # docs/rq3/
    python experiments/rq3_phase1.py pilot --results <pilot results folder>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from capsplit.engine import solution_probs, trajectory_probs
from capsplit.harness.tasks.grid import GridTask, shortest_routes
from capsplit.harness.trainers.rl import route_key

# Each layout: (walls, common route, rare route). Both routes are the only shortest routes;
# they share their first k moves (k = 0, 2, 4). D0 is RQ2's W3.
D0_WALLS = ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3))
D0_COMMON = ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4), (4, 4))
D0_RARE = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4))

D2_WALLS = ((1, 0), (1, 1), (1, 3), (2, 0), (2, 1), (2, 3), (3, 0), (3, 1), (3, 3), (4, 0), (4, 1))
D2_COMMON = ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4), (4, 4))
D2_RARE = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (4, 3), (4, 4))

D4_WALLS = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (1, 2), (1, 3), (1, 4), (3, 0), (3, 1), (3, 3), (4, 0), (4, 1))
D4_COMMON = ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (3, 4), (4, 4))
D4_RARE = ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2), (4, 3), (4, 4))

LAYOUTS = {
    "D0": (D0_WALLS, D0_COMMON, D0_RARE),
    "D2": (D2_WALLS, D2_COMMON, D2_RARE),
    "D4": (D4_WALLS, D4_COMMON, D4_RARE),
}
OVERLAP = {"D0": 0, "D2": 2, "D4": 4}

# Design §5.2 targets were 2.3e-5 / 2.3e-4; the pilot rule (design §5.3) raised both x3 (RQ3P1-2).
Q0_RARE = {"unseen": 6.9e-5, "seen": 6.9e-4}
Q0_COMMON = 0.2
SIGMA = 0.5
LR = 0.03  # chosen in the pilot (RQ3P1-1)
BUDGET = 400
GROUP = 32
ACTIVE_UNTIL = 200  # interventions run in updates 1..200, plain RLOO after
CHECKPOINTS = (0, 25, 50, 100, 200, 300, 400)
SEEDS = tuple(range(20))
PILOT_SEEDS = tuple(range(1000, 1005))
NS = (16, 64)
CS = (0.5, 1.0, 2.0)
PRIMARY_N = 64
PRIMARY_C = 1.0
ENTROPY = {"entropy_low": 0.01, "entropy_high": 0.1}
CONFIG_PATH = "configs/rq3_grid.json"


def _cells(route) -> list:
    return [list(c) for c in route]


def prompt_order() -> list[tuple[str, str]]:
    """(layout, q0 level) for each prompt id, in order."""
    return [(layout, level) for layout in LAYOUTS for level in Q0_RARE]


def make_config(seeds=SEEDS, name: str = "rq3_grid", lr: float | None = None, budget: int = BUDGET,
                checkpoints=CHECKPOINTS) -> dict:
    """The harness config for the main run (design §5-6). `lr`, `budget` and `checkpoints` are for the pilot and tests."""
    lr = LR if lr is None else lr
    variants, routes = [], []
    for layout, level in prompt_order():
        walls, common, rare = LAYOUTS[layout]
        variants.append({
            "start": [0, 0], "goal": [4, 4], "walls": _cells(walls), "split": "train",
            "tags": {"overlap": str(OVERLAP[layout]), "q0_level": level}, "demos": [_cells(rare)],
        })
        routes.append({"common": _cells(common), "rare": _cells(rare), "q0_rare": Q0_RARE[level]})
    rl = {"group": GROUP, "lr": lr, "log_routes": True}
    arms = [{"name": "none", "trainer": "none", "params": {}}, {"name": "rloo", "trainer": "rloo", "params": dict(rl)}]
    for arm, coef in ENTROPY.items():
        arms.append({"name": arm, "trainer": "rl_entropy",
                     "params": {**rl, "entropy_coef": coef, "entropy_until": ACTIVE_UNTIL}})
    arms.append({"name": "teacher", "trainer": "sft_then_rl", "params": {
        "sft_fraction": ACTIVE_UNTIL / BUDGET, "sft": {"lr": lr, "only_tags": None}, "rl": dict(rl), "rl_type": "rloo"}})
    return {
        "name": name,
        "task": {"type": "grid", "params": {"n": 5, "H": 8, "variants": variants}},
        "base": {"type": "grid_rare_route", "params": {"routes": routes, "q0_common": Q0_COMMON, "sigma": SIGMA}},
        "backend": {"type": "exact", "params": {}},
        "arms": arms,
        "seeds": list(seeds),
        "budget": budget,
        "checkpoints": list(checkpoints),
        "measure": {"ns": list(NS), "cs": list(CS), "group_by": ["overlap", "q0_level"]},
        "save_policies": "checkpoints",
    }


# ---------------------------------------------------------------------------- analysis

class Row(NamedTuple):
    """One (arm, seed, prompt, checkpoint): exact q of the rare and common routes, and how many
    correct rare-route episodes the arm had sampled up to that checkpoint (0 for SFT and `none`)."""

    arm: str
    seed: int
    pid: int
    step: int
    q_rare: float
    q_common: float
    rare_samples: int


ARMS = ("none", "rloo", "entropy_low", "entropy_high", "teacher")
UNDER_TEST = ("rloo", "entropy_low", "entropy_high")
LEVELS = tuple(Q0_RARE)
TOL = 1e-9


def _route_q(task, logits, pid: int, route) -> float:
    table = task.table(pid)
    probs = trajectory_probs(table, np.asarray(logits[pid, : task.n_states(pid)], dtype=float))
    return float(solution_probs(table, probs)[table.solutions.index(tuple(route))])


def rare_q(task, logits, pid: int) -> float:
    """Exact probability of prompt `pid`'s rare route (loop-erased solution identity)."""
    return _route_q(task, logits, pid, LAYOUTS[prompt_order()[pid][0]][2])


def common_q(task, logits, pid: int) -> float:
    return _route_q(task, logits, pid, LAYOUTS[prompt_order()[pid][0]][1])


def _index(results_dir: Path) -> dict:
    """The run index with the experiment's config (from config.json) under "config"."""
    path = results_dir / "index.json"
    if not path.exists():
        raise FileNotFoundError(f"no index.json in {results_dir}; is this a harness results folder?")
    index = json.loads(path.read_text())
    index["config"] = json.loads((results_dir / "config.json").read_text())
    return index


def _task(index: dict):
    return GridTask(**index["config"]["task"]["params"])


def load_rows(results_dir, seeds=SEEDS) -> list[Row]:
    """Every (arm, seed, prompt, checkpoint) row, from saved policies and training logs.

    Refuses a folder that lacks any arm, any seed in `seeds`, or any checkpoint.
    """
    results_dir = Path(results_dir)
    index = _index(results_dir)
    task = _task(index)
    checkpoints = [int(c) for c in index["checkpoints"]]
    have: dict[str, set] = {}
    rows = []
    for run in index["runs"]:
        arm, seed = run["arm"], int(run["seed"])
        if seed not in seeds:
            continue
        files = run["files"]
        if not files.get("policies") or not (results_dir / files["policies"]).exists():
            raise ValueError(f"{arm} seed {seed}: no saved policies")
        policies = torch.load(results_dir / files["policies"])
        missing = [c for c in checkpoints if c not in policies]
        if missing:
            raise ValueError(f"{arm} seed {seed}: checkpoints {missing} missing from the saved policies")
        log = None
        if files.get("training") and (results_dir / files["training"]).exists():
            log = json.loads((results_dir / files["training"]).read_text())
        if arm != "none":  # the mechanism table needs every trained arm's route counts
            entries = [] if log is None else [log["prompts"].get(str(pid), {}) for pid in range(len(prompt_order()))]
            if log is None or any("route_samples_by_checkpoint" not in e for e in entries):
                raise ValueError(f"{arm} seed {seed}: training log lacks per-route counts (log_routes off?)")
        for step in checkpoints:
            logits = policies[step]["logits"].detach().double().numpy()
            for pid, (layout, _) in enumerate(prompt_order()):
                samples = 0
                if log is not None and arm != "none":
                    by_route = log["prompts"][str(pid)]["route_samples_by_checkpoint"]
                    samples = int(by_route.get(route_key(LAYOUTS[layout][2]), {}).get(str(step), 0))
                rows.append(Row(arm, seed, pid, step, rare_q(task, logits, pid), common_q(task, logits, pid), samples))
        have.setdefault(arm, set()).add(seed)
    for arm in ARMS:
        lacking = sorted(set(seeds) - have.get(arm, set()))
        if lacking:
            raise ValueError(f"arm {arm}: seed(s) {lacking} missing from {results_dir}")
    return rows


def crossings(rows, arm: str, layout: str, level: str, step: int, n: int = PRIMARY_N, c: float = PRIMARY_C) -> int:
    """Seeds whose rare route is reachable (q >= c/n) at `step`."""
    pid = prompt_order().index((layout, level))
    return sum(1 for r in rows if r.arm == arm and r.pid == pid and r.step == step and r.q_rare >= c / n)


def band(count: int, support_max: int, contradict_min: int) -> str:
    if count <= support_max:
        return "supported"
    if count >= contradict_min:
        return "contradicted"
    return "inconclusive"


def _combine(results: list[str]) -> str:
    if "contradicted" in results:
        return "contradicted"
    return "supported" if all(r == "supported" for r in results) else "inconclusive"


def verdicts(rows, active: int = ACTIVE_UNTIL, final: int = BUDGET) -> dict:
    """P1-P4 (design §7) on D0 at the primary N and c. Counts are seeds out of 20."""
    def counts(arm, step):
        return {lv: crossings(rows, arm, "D0", lv, step) for lv in LEVELS}

    out: dict = {}
    p3 = {arm: counts(arm, active) for arm in ("teacher",)}
    # P3: supported if >= 18/20 at every level, contradicted if < 10/20 at any.
    p3_each = ["supported" if k >= 18 else "contradicted" if k < 10 else "inconclusive" for k in p3["teacher"].values()]
    out["P3"] = {"counts": p3["teacher"], "step": active, "verdict": _combine(p3_each)}
    p1 = counts("rloo", final)
    out["P1"] = {"counts": p1, "step": final, "verdict": _combine([band(k, 2, 10) for k in p1.values()])}
    p2 = {arm: counts(arm, final) for arm in ("entropy_low", "entropy_high")}
    out["P2"] = {"counts": p2, "step": final,
                 "verdict": _combine([band(k, 2, 10) for per in p2.values() for k in per.values()])}
    p4 = counts("teacher", final)
    # P4 is a "gain lasts" prediction: supported if >= 10/20 at every level, contradicted if <= 2/20 at any.
    p4_each = ["supported" if k >= 10 else "contradicted" if k <= 2 else "inconclusive" for k in p4.values()]
    out["P4"] = {"counts": p4, "step": final, "verdict": _combine(p4_each)}
    if out["P3"]["verdict"] == "contradicted":
        for key in ("P1", "P2"):
            out[key]["verdict"] = "no verdict"
            out[key]["note"] = "P3 failed: the measurement could not see a capability gain that was certain to exist"
    return out


def validity(results_dir, rows, seeds=SEEDS) -> dict:
    """Design §7's checks before any verdict. Each value is True when the check passes."""
    results_dir = Path(results_dir)
    index = _index(results_dir)
    task = _task(index)
    budget = int(index["budget"])
    teacher = next(a for a in index["config"]["arms"] if a["name"] == "teacher")
    active = int(round(teacher["params"]["sft_fraction"] * budget))
    none_rows = [r for r in rows if r.arm == "none"]
    start = {(r.seed, r.pid): (r.q_rare, r.q_common) for r in none_rows if r.step == 0}
    zero_gain = all(abs(r.q_rare - start[(r.seed, r.pid)][0]) <= TOL and abs(r.q_common - start[(r.seed, r.pid)][1]) <= TOL
                    for r in none_rows)
    adds_up, base_ok, sft_ends = True, True, True
    for run in index["runs"]:
        if int(run["seed"]) not in seeds:
            continue
        metrics = json.loads((results_dir / run["files"]["metrics"]).read_text())
        for rec in metrics["records"]:
            adds_up &= abs(rec["delta_rel"] + rec["delta_cap"] - rec["delta_total"]) <= TOL
            if run["arm"] == "none":
                zero_gain &= abs(rec["delta_total"]) <= TOL
        if run["arm"] == "teacher":
            log = json.loads((results_dir / run["files"]["training"]).read_text())
            for entry in log["prompts"].values():
                sampled = entry["episodes_by_checkpoint"]
                sft_ends &= int(sampled.get(str(active), 0)) == 0
                sft_ends &= active == budget or int(sampled[str(budget)]) > 0
    base_paths = {results_dir / run["base"] / "info.json" for run in index["runs"] if int(run["seed"]) in seeds}
    for info_path in sorted(base_paths):
        if not info_path.exists():
            base_ok = False
            continue
        info = json.loads(info_path.read_text())
        routes = info["base"]["params"]["routes"]
        for pid, spec in enumerate(routes):
            base_ok &= abs(info["info"]["q0_common"][pid] / info["base"]["params"]["q0_common"] - 1) <= 0.01
            base_ok &= abs(info["info"]["q0_rare"][pid] / spec["q0_rare"] - 1) <= 0.01
    structure = True
    for pid, (layout, _) in enumerate(prompt_order()):
        _, common, rare = LAYOUTS[layout]
        structure &= sorted(shortest_routes(task.world(pid))) == sorted([common, rare])
        structure &= next(i for i, (a, b) in enumerate(zip(common, rare)) if a != b) - 1 == OVERLAP[layout]
    return {"none_zero_gain": bool(zero_gain), "split_adds_up": bool(adds_up), "base_targets": bool(base_ok),
            "route_structure": bool(structure), "teacher_sft_ends": bool(sft_ends)}


def pilot_summary(results_dir, seeds=PILOT_SEEDS) -> dict:
    """What the pilot may look at (design §5.3). Never crossings for the arms under test."""
    results_dir = Path(results_dir)
    index = _index(results_dir)
    rows = load_rows(results_dir, seeds=seeds)
    budget = int(index["budget"])
    active = int(round(next(a for a in index["config"]["arms"] if a["name"] == "teacher")["params"]["sft_fraction"] * budget))
    targets = []
    for info_path in sorted((results_dir / "bases").glob("*/info.json")):
        info = json.loads(info_path.read_text())
        targets.append({"seed": info["seed"], "q0_common": info["info"]["q0_common"], "q0_rare": info["info"]["q0_rare"]})
    j_common = {}
    for step in index["checkpoints"]:
        qs = [r.q_common for r in rows if r.arm == "rloo" and r.step == int(step)]
        j_common[str(step)] = float(np.mean(qs))
    samples = {}
    for level in LEVELS:
        pid = prompt_order().index(("D0", level))
        samples[level] = float(np.median([r.rare_samples for r in rows if r.arm == "rloo" and r.pid == pid and r.step == budget]))
    teacher = {lv: crossings(rows, "teacher", "D0", lv, active) for lv in LEVELS}
    rloo = next(a for a in index["config"]["arms"] if a["name"] == "rloo")
    return {"lr": rloo["params"]["lr"], "base_targets": targets,
            "rloo_mean_q_common": j_common, "teacher_crossings": teacher, "rloo_rare_samples_median": samples}


def _csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _tables(rows, out: Path, active: int, final: int) -> None:
    lines = []
    for arm in ARMS:
        for layout, level in prompt_order():
            for step in (active, final):
                for n in NS:
                    for c in CS:
                        lines.append([arm, layout, level, step, n, c, crossings(rows, arm, layout, level, step, n, c)])
    _csv(out / "tables" / "crossings.csv", ["arm", "layout", "level", "step", "n", "c", "seeds_crossing"], lines)
    lines = []
    for arm in ARMS:
        for pid, (layout, level) in enumerate(prompt_order()):
            per_seed = {}
            for r in rows:
                if r.arm == arm and r.pid == pid:
                    per_seed.setdefault(r.seed, {})[r.step] = r.q_rare
            peaks = [max(qs.values()) / qs[0] for qs in per_seed.values()]
            finals = [qs[final] / qs[0] for qs in per_seed.values()]
            lines.append([arm, layout, level, float(np.median(peaks)), float(np.max(peaks)), float(np.median(finals))])
    _csv(out / "tables" / "overlap.csv",
         ["arm", "layout", "level", "median_peak_ratio", "max_peak_ratio", "median_final_ratio"], lines)
    lines = []
    for arm in UNDER_TEST:
        for pid, (layout, level) in enumerate(prompt_order()):
            for step in (active, final):
                crossed = [r for r in rows if r.arm == arm and r.pid == pid and r.step == step
                           and r.q_rare >= PRIMARY_C / PRIMARY_N]
                lines.append([arm, layout, level, step, len(crossed), sum(1 for r in crossed if r.rare_samples == 0)])
    _csv(out / "tables" / "mechanism.csv",
         ["arm", "layout", "level", "step", "seeds_crossing", "crossing_without_rare_sample"], lines)


def _split_table(results_dir: Path, out: Path, seeds) -> None:
    """Mean Δcap/Δrel/ΔJ and label counts (H12/H39 primary, D2 beside it) per arm, checkpoint and
    group at the primary N and c (pre-registration §3, "reported with no verdict")."""
    index = _index(results_dir)
    acc: dict = {}
    for run in index["runs"]:
        if int(run["seed"]) not in seeds:
            continue
        for rec in json.loads((results_dir / run["files"]["metrics"]).read_text())["records"]:
            if rec["n"] != PRIMARY_N or rec["c"] != PRIMARY_C:
                continue
            acc.setdefault((run["arm"], int(rec["step"]), rec["group"]), []).append(rec)
    lines = []
    for (arm, step, group), recs in sorted(acc.items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1], kv[0][2])):
        def tally(key):
            counts: dict = {}
            for rec in recs:
                label = rec["label"] if key == "label" else rec["extra"]["d2_label"]
                counts[label] = counts.get(label, 0) + 1
            return "; ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        lines.append([arm, step, group, len(recs)] + [float(np.mean([rec[k] for rec in recs]))
                                                      for k in ("delta_cap", "delta_rel", "delta_total")]
                     + [tally("label"), tally("d2")])
    _csv(out / "tables" / "split.csv", ["arm", "step", "group", "seeds", "mean_delta_cap", "mean_delta_rel",
                                        "mean_delta_total", "labels", "d2_labels"], lines)


def _verdicts_md(v: dict, checks: dict) -> str:
    lines = ["# RQ3 Phase 1 verdicts", "", f"Primary N = {PRIMARY_N}, c = {PRIMARY_C:g}; layout D0; counts are seeds.", "",
             "| | Step | Counts | Verdict |", "|---|---|---|---|"]
    for key in ("P1", "P2", "P3", "P4"):
        lines.append(f"| {key} | {v[key]['step']} | {json.dumps(v[key]['counts'])} | **{v[key]['verdict']}** |")
    lines += ["", "Validity checks: " + ", ".join(f"{k} {'pass' if ok else 'FAIL'}" for k, ok in checks.items()), ""]
    return "\n".join(lines)


def _figures(rows, fig_dir: Path, active: int, final: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    steps = sorted({r.step for r in rows})
    fig, axes = plt.subplots(len(LEVELS), len(LAYOUTS), figsize=(12, 6), sharey=True)
    for i, level in enumerate(LEVELS):
        for j, layout in enumerate(LAYOUTS):
            ax, pid = axes[i][j], prompt_order().index((layout, level))
            for arm in ARMS:
                med = []
                for step in steps:
                    ratios = [r.q_rare / next(x.q_rare for x in rows if x.arm == arm and x.seed == r.seed and x.pid == pid and x.step == 0)
                              for r in rows if r.arm == arm and r.pid == pid and r.step == step]
                    med.append(float(np.median(ratios)))
                ax.plot(steps, med, marker="o", label=arm)
            ax.axvline(active, color="grey", lw=0.8, ls=":")
            ax.set_yscale("log")
            ax.set_title(f"{layout}, {level}")
            ax.set_xlabel("update")
            if j == 0:
                ax.set_ylabel("median q(rare) / q0(rare)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "rare_ratio.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    cols = [f"{layout} {level}" for layout, level in prompt_order()]
    for ax, step in zip(axes, (active, final)):
        grid = np.array([[crossings(rows, arm, layout, level, step) for layout, level in prompt_order()] for arm in ARMS])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=len({r.seed for r in rows}))
        for (a, b), k in np.ndenumerate(grid):
            ax.text(b, a, str(k), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(cols)), cols, rotation=30, fontsize=7)
        ax.set_yticks(range(len(ARMS)), ARMS, fontsize=8)
        ax.set_title(f"seeds crossing c/N at update {step}")
    fig.tight_layout()
    fig.savefig(fig_dir / "crossings.png", dpi=120)
    plt.close(fig)


def figures_from_published(source, fig_dir, seeds=SEEDS) -> None:
    """Draw the RQ3 figures into `fig_dir` from a results folder with saved policies and training
    logs, such as results/published/rq3_phase1 (no metrics needed). Used by scripts/make_figures.py."""
    source = Path(source)
    index = _index(source)
    final = int(index["budget"])
    teacher = next(a for a in index["config"]["arms"] if a["name"] == "teacher")
    active = int(round(teacher["params"]["sft_fraction"] * final))
    _figures(load_rows(source, seeds=seeds), Path(fig_dir), active, final)


def report(results_dir, out, seeds=SEEDS, figures: bool = True) -> dict:
    """Validity checks, verdicts, tables and figures for a finished run (design §7)."""
    results_dir, out = Path(results_dir), Path(out)
    index = _index(results_dir)
    final = int(index["budget"])
    teacher = next(a for a in index["config"]["arms"] if a["name"] == "teacher")
    active = int(round(teacher["params"]["sft_fraction"] * final))
    missing = [step for step in (active, final) if step not in [int(c) for c in index["checkpoints"]]]
    if missing:
        raise ValueError(f"verdict steps {missing} are not checkpoints of {results_dir}")
    rows = load_rows(results_dir, seeds=seeds)
    checks = validity(results_dir, rows, seeds=seeds)
    v = verdicts(rows, active=active, final=final)
    if not all(checks.values()):
        for key in v:
            v[key]["verdict"] = "no verdict"
            v[key]["note"] = "a validity check failed"
    out.mkdir(parents=True, exist_ok=True)
    result = {"validity": checks, "verdicts": v, "seeds": list(seeds), "active": active, "final": final}
    (out / "verdicts.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "verdicts.md").write_text(_verdicts_md(v, checks))
    _tables(rows, out, active, final)
    _split_table(results_dir, out, seeds)
    if figures:
        _figures(rows, out / "figures", active, final)
    return result


def write_config(path: str = CONFIG_PATH) -> None:
    with open(path, "w") as f:
        json.dump(make_config(), f, indent=2)
        f.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help=f"write {CONFIG_PATH}")
    rep = sub.add_parser("report", help="validity checks, verdicts, tables and figures")
    rep.add_argument("--results", required=True)
    rep.add_argument("--out", default="docs/rq3")
    pil = sub.add_parser("pilot", help="what the pilot may look at (never crossings for the arms under test)")
    pil.add_argument("--results", required=True)
    args = parser.parse_args(argv)
    if args.command == "config":
        write_config()
    elif args.command == "report":
        result = report(args.results, args.out)
        print(json.dumps(result, indent=2))
    elif args.command == "pilot":
        print(json.dumps(pilot_summary(args.results), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
