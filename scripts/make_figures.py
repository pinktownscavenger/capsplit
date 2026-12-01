"""Rebuild every report figure from published files and compare it with the committed PNG.

Usage (from the repository root; scripts/make_figures.sh is the same command):

    python scripts/make_figures.py                 # draw into results/figures/, then compare
    python scripts/make_figures.py --in-place      # overwrite the committed figures, then compare
    python scripts/make_figures.py --only rq2 lm_kl
    python scripts/make_figures.py --list

Every figure set is drawn from tables or JSON that are committed (docs/rq2, docs/rq4,
results/published/), never from the git-ignored raw runs, by the same function the report
step calls after writing those tables. Each set runs in its own Python process, because the
report modules set different global matplotlib styles.

The comparison is on pixels, not bytes: two images match when they have the same size and at
most --share of their pixels differ by more than --level (0-255, any channel). Exit status is 0
only if every committed figure was rebuilt and matches.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATHS = (ROOT / "src", ROOT / "experiments")
DRAWN_WITH = "3.11.2"  # matplotlib version of the committed figures (PNG metadata of docs/rq2 and docs/rq4)


@dataclass(frozen=True)
class FigureSet:
    name: str
    module: str
    function: str
    source: str  # folder the function reads, relative to the repository root
    figures: str  # folder holding the committed figures, relative to the repository root


SETS = (
    FigureSet("rq2", "rq2_time_to_cross", "figures_from_tables", "docs/rq2/tables", "docs/rq2/figures"),
    FigureSet("rq4", "rq4_passk", "figures_from_tables", "docs/rq4", "docs/rq4/figures"),
    FigureSet("rq3_phase1", "rq3_phase1", "figures_from_published", "results/published/rq3_phase1", "docs/rq3/figures"),
    FigureSet("experiment_main", "capsplit.harness.report", "figures_from_published",
              "results/published/experiment_main", "results/published/experiment_main/figures"),
    FigureSet("budget_curve_main", "capsplit.harness.budget", "figures_from_published",
              "results/published/budget_curve_main", "results/published/budget_curve_main/figures"),
    FigureSet("seedstudy_budget_curve", "capsplit.harness.budget", "figures_from_published",
              "results/published/seedstudy/budget_curve", "results/published/seedstudy/budget_curve/figures"),
    FigureSet("seedstudy_discovery_base", "capsplit.harness.discovery", "figures_from_analysis",
              "results/published/seedstudy/discovery_base", "results/published/seedstudy/discovery_base/figures"),
    FigureSet("seedstudy_discovery_train", "capsplit.harness.discovery", "figures_from_analysis",
              "results/published/seedstudy/discovery_train", "results/published/seedstudy/discovery_train/figures"),
    FigureSet("lm_report", "capsplit.harness.lm.report", "figures_from_published",
              "results/published/lm_main", "results/published/lm_main/report/figures"),
    FigureSet("lm_kl", "capsplit.harness.lm.kl", "figures_from_published",
              "results/published/lm_main/kl", "results/published/lm_main/kl/figures"),
    FigureSet("lm_tail", "capsplit.harness.lm.tail_report", "figures_from_published",
              "results/published/lm_main/tail", "results/published/lm_main/tail/figures"),
)
BY_NAME = {s.name: s for s in SETS}


def draw(name: str, out_root: Path) -> None:
    """Draw one set into out_root/<its committed figure folder> (runs in a child process)."""
    for path in PATHS:
        sys.path.insert(0, str(path))
    fs = BY_NAME[name]
    function = getattr(importlib.import_module(fs.module), fs.function)
    function(ROOT / fs.source, out_root / fs.figures)


def compare(new: Path, old: Path, level: int, share: float) -> tuple[bool, str]:
    """(match, detail) for two PNGs under the pixel tolerance."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(new).convert("RGBA"), dtype=np.int16)
    b = np.asarray(Image.open(old).convert("RGBA"), dtype=np.int16)
    if a.shape != b.shape:
        return False, f"size {a.shape[1]}x{a.shape[0]} vs committed {b.shape[1]}x{b.shape[0]}"
    diff = np.abs(a - b).max(axis=2)
    off = float(np.mean(diff > level))
    detail = f"max channel diff {int(diff.max())}, {off:.4%} of pixels over {level}"
    return off <= share, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--out", type=Path, default=ROOT / "results" / "figures",
                       help="root to draw under, mirroring repository paths (default: results/figures, git-ignored)")
    where.add_argument("--in-place", action="store_true", help="overwrite the committed figures")
    parser.add_argument("--only", nargs="+", choices=sorted(BY_NAME), metavar="SET", help="draw only these sets")
    parser.add_argument("--list", action="store_true", help="list the figure sets and exit")
    parser.add_argument("--level", type=int, default=8, help="per-channel difference that counts a pixel as changed")
    parser.add_argument("--share", type=float, default=0.001, help="largest share of changed pixels that still matches")
    parser.add_argument("--draw", help=argparse.SUPPRESS)  # internal: draw one set in this process
    args = parser.parse_args(argv)
    out_root = ROOT if args.in_place else args.out.resolve()

    if args.draw:
        draw(args.draw, out_root)
        return 0
    if args.list:
        for fs in SETS:
            print(f"{fs.name:28s} {fs.source} -> {fs.figures}")
        return 0

    import matplotlib

    if matplotlib.__version__ != DRAWN_WITH:
        print(f"note: matplotlib {matplotlib.__version__}; the committed figures were drawn with {DRAWN_WITH}, "
              "so expect small pixel differences", file=sys.stderr)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([*map(str, PATHS), os.environ.get("PYTHONPATH", "")]),
               PYTHONWARNINGS="ignore")
    start = time.perf_counter()
    failed: list[str] = []
    counts = {"match": 0, "differ": 0, "missing": 0}
    snapshot = tempfile.TemporaryDirectory(prefix="capsplit-figures-")  # committed PNGs, kept before drawing
    for fs in [BY_NAME[n] for n in args.only] if args.only else SETS:
        committed = ROOT / fs.figures
        reference = Path(snapshot.name) / fs.name
        reference.mkdir()
        for png in committed.glob("*.png"):
            shutil.copy2(png, reference / png.name)
        began = time.perf_counter()
        cmd = [sys.executable, str(Path(__file__).resolve()), "--draw", fs.name]
        cmd += ["--in-place"] if args.in_place else ["--out", str(out_root)]
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        print(f"{fs.name} ({time.perf_counter() - began:.0f} s)")
        if result.returncode != 0:
            print(result.stderr.rstrip(), file=sys.stderr)
            failed.append(f"{fs.name}: drawing failed (exit {result.returncode})")
            continue
        for line in result.stderr.splitlines():
            if line.startswith("skipped"):
                print(f"  {line}")
        produced = out_root / fs.figures
        for name in sorted({p.name for p in reference.glob("*.png")} | {p.name for p in produced.glob("*.png")}):
            new, old = produced / name, reference / name
            if not old.exists():
                print(f"  NEW      {name} (not committed)")
                failed.append(f"{fs.name}/{name}: not a committed figure")
            elif not new.exists() or (args.in_place and new.stat().st_mtime_ns == old.stat().st_mtime_ns):
                print(f"  MISSING  {name}")
                counts["missing"] += 1
                failed.append(f"{fs.name}/{name}: not rebuilt")
            else:
                ok, detail = compare(new, old, args.level, args.share)
                print(f"  {'ok' if ok else 'DIFFERS':8s} {name}: {detail}")
                counts["match" if ok else "differ"] += 1
                if not ok:
                    failed.append(f"{fs.name}/{name}: {detail}")
    snapshot.cleanup()
    shown = out_root.relative_to(ROOT) if out_root.is_relative_to(ROOT) else out_root
    where_to = "in place" if args.in_place else f"under {shown}"
    print(f"\n{counts['match']} match, {counts['differ']} differ, {counts['missing']} not rebuilt; "
          f"drawn {where_to} in {time.perf_counter() - start:.0f} s")
    for item in failed:
        print(f"  FAIL {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
