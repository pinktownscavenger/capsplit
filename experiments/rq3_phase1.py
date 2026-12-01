"""RQ3 Phase 1: tabular interventions in the 5x5, H = 8 grid world (docs/rq3-phase1-design.md).

Frozen constants live at the top of this file.

    python experiments/rq3_phase1.py config     # write configs/rq3_grid.json
"""
from __future__ import annotations

import argparse
import json
import sys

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

Q0_RARE = {"unseen": 2.3e-5, "seen": 2.3e-4}
Q0_COMMON = 0.2
SIGMA = 0.5
LR = 0.1  # placeholder until the Task 7 pilot picks it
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


def write_config(path: str = CONFIG_PATH) -> None:
    with open(path, "w") as f:
        json.dump(make_config(), f, indent=2)
        f.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help=f"write {CONFIG_PATH}")
    args = parser.parse_args(argv)
    if args.command == "config":
        write_config()
    return 0


if __name__ == "__main__":
    sys.exit(main())
