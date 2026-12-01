"""Calibrated grid base (`grid_rare_route`) for RQ3 Phase 1 (docs/rq3-phase1-design.md §5.2).

Each prompt names a *common* and a *rare* shortest route. They may share their first moves and
then use disjoint cells; a rare route that rejoins the common route with a shared move after the
split is refused. Per prompt and seed the base:

1. starts from Gaussian noise on all logits, std `sigma`, seeded by (seed, prompt id);
2. adds a bonus theta_c to the common route's action at each of its cells, bisected so that
   q0(common) = `q0_common`;
3. adds a bonus theta_r to the rare route's action **only at its own cells**, strictly after
   the split cell (the last cell it shares with the common route), bisected so that
   q0(rare) = the prompt's `q0_rare`. theta_r may be negative.

Shared cells, including the split cell, carry only the common bonus, so theta_r never moves
q0(common) (unlike RQ2's W2, DECISIONS RQ2-5). With H equal to the shortest path length, a
route's solution probability is the product of its per-step action probabilities, which the
bisection uses; `info` reports the exact values from the trajectory table.

Params: routes (list of {"common": [cell...], "rare": [cell...], "q0_rare": float}, one per
prompt in order), q0_common (0.2), sigma (0.5). Unknown params raise.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from capsplit.engine import solution_probs, table_success_prob, trajectory_probs
from capsplit.worlds import MOVES, N_ACTIONS

from ..interfaces import BaseRecipe
from ..policies.tabular_grid import TabularGridPolicy
from ..registry import BASES
from ..tasks.grid import GridTask, shortest_routes

_PARAMS = {"routes", "q0_common", "sigma"}
_BRACKET_COMMON = (0.0, 20.0)
_BRACKET_RARE = (-20.0, 20.0)
_LOG_TOL = 1e-3  # absolute tolerance on log q, about 0.1% relative


def _moves(index: dict, route: Sequence[tuple]) -> list[tuple[int, int]]:
    """(state id, action) for each move of `route`."""
    return [(index[a], MOVES.index((b[0] - a[0], b[1] - a[1]))) for a, b in zip(route[:-1], route[1:])]


def _log_q(logits: np.ndarray, moves: Sequence[tuple[int, int]]) -> float:
    total = 0.0
    for s, a in moves:
        row = logits[s]
        top = row.max()
        total += row[a] - top - np.log(np.exp(row - top).sum())
    return float(total)


def _bisect(logits: np.ndarray, bonus_at: Sequence[tuple[int, int]], route: Sequence[tuple[int, int]],
            target: float, bracket: tuple[float, float], what: str) -> float:
    """theta such that the route's q equals `target` when theta is added at `bonus_at`."""
    def log_q(theta: float) -> float:
        trial = logits.copy()
        for s, a in bonus_at:
            trial[s, a] += theta
        return _log_q(trial, route)

    goal = np.log(target)
    lo, hi = bracket
    if not log_q(lo) <= goal <= log_q(hi):
        raise ValueError(f"{what}: target {target} is outside what bonuses in {bracket} reach")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = log_q(mid)
        if abs(value - goal) < _LOG_TOL:
            return mid
        lo, hi = (mid, hi) if value < goal else (lo, mid)
    return 0.5 * (lo + hi)


@BASES.register("grid_rare_route")
class GridRareRouteBase(BaseRecipe):
    def __init__(self, **params):
        unknown = set(params) - _PARAMS
        if unknown:
            raise ValueError(f"grid_rare_route: unknown params {sorted(unknown)}")
        super().__init__(**params)

    def build(self, task, seed):
        if not isinstance(task, GridTask):
            raise TypeError("grid_rare_route needs the grid task")
        specs = list(self.params.get("routes", []))
        q0_common = float(self.params.get("q0_common", 0.2))
        sigma = float(self.params.get("sigma", 0.5))
        n_prompts = len(task.prompts())
        if len(specs) != n_prompts:
            raise ValueError(f"grid_rare_route: {len(specs)} route specs for {n_prompts} prompts")
        n_states = max(task.n_states(p) for p in range(n_prompts))
        logits = np.zeros((n_prompts, n_states, N_ACTIONS))
        info: dict = {"recipe": "grid_rare_route", "theta_common": [], "theta_rare": [], "split_cell": [],
                      "rare_step_probs": []}
        routes = []
        for pid in range(n_prompts):
            where = f"prompt {pid} seed {seed}"
            spec = specs[pid]
            common = tuple(tuple(int(x) for x in c) for c in spec["common"])
            rare = tuple(tuple(int(x) for x in c) for c in spec["rare"])
            world, index = task.world(pid), task.state_index(pid)
            shortest = set(shortest_routes(world))
            for name, route in (("common", common), ("rare", rare)):
                if route not in shortest:
                    raise ValueError(f"{where}: the {name} route is not a shortest route of this variant")
            if common == rare:
                raise ValueError(f"{where}: common and rare routes are the same")
            split = next(i for i, (a, b) in enumerate(zip(common, rare)) if a != b) - 1
            noise = sigma * np.random.default_rng([int(seed), pid]).standard_normal((task.n_states(pid), N_ACTIONS))
            local = noise.copy()
            common_moves, rare_moves = _moves(index, common), _moves(index, rare)
            theta_c = _bisect(local, common_moves, common_moves, q0_common, _BRACKET_COMMON, f"{where}: common route")
            for s, a in common_moves:
                local[s, a] += theta_c
            own = rare_moves[split + 1:]  # moves made from the rare route's own cells
            shared = set(own) & set(common_moves)
            if shared:
                raise ValueError(f"{where}: the rare route rejoins the common route after the split "
                                 f"(shared moves at states {sorted(s for s, _ in shared)}); theta_r would move q0(common)")
            theta_r = _bisect(local, own, rare_moves, float(spec["q0_rare"]), _BRACKET_RARE, f"{where}: rare route")
            for s, a in own:
                local[s, a] += theta_r
            logits[pid, : task.n_states(pid)] = local
            routes.append((common, rare))
            info["theta_common"].append(theta_c)
            info["theta_rare"].append(theta_r)
            info["split_cell"].append(list(rare[split]))
            info["rare_step_probs"].append([float(np.exp(_log_q(local, [m]))) for m in rare_moves])
        policy = TabularGridPolicy(n_prompts, n_states, logits=logits)
        info["q0_common"], info["q0_rare"], info["j0"] = [], [], []
        for pid, (common, rare) in enumerate(routes):
            table = task.table(pid)
            probs = trajectory_probs(table, policy.state_logits(task, pid))
            q = solution_probs(table, probs)
            info["q0_common"].append(float(q[table.solutions.index(common)]))
            info["q0_rare"].append(float(q[table.solutions.index(rare)]))
            info["j0"].append(table_success_prob(table, probs))
        return policy, info


__all__: Sequence[str] = ("GridRareRouteBase",)
