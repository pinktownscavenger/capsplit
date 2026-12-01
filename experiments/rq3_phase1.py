"""RQ3 Phase 1: tabular interventions in the 5x5, H = 8 grid world (docs/rq3-phase1-design.md).

Frozen constants live at the top of this file. Subcommands are added by later tasks.
"""
from __future__ import annotations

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
