"""scripts/make_figures.py: every committed figure has a set, the pixel comparison, and one set end to end."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
make_figures = importlib.util.module_from_spec(_spec)
sys.modules["make_figures"] = make_figures  # dataclasses look the module up
_spec.loader.exec_module(make_figures)


def _committed_pngs() -> set[pathlib.Path]:
    found = set(ROOT.glob("docs/**/*.png")) | set(ROOT.glob("results/published/**/*.png"))
    return {p.relative_to(ROOT) for p in found}


def test_every_committed_figure_belongs_to_one_set():
    """A new report figure must be added to SETS, or the script silently stops covering it."""
    covered = {pathlib.Path(s.figures) for s in make_figures.SETS}
    pngs = _committed_pngs()
    assert pngs, "no committed figures found"
    uncovered = sorted(str(p) for p in pngs if p.parent not in covered)
    assert not uncovered, f"figures with no set in scripts/make_figures.py: {uncovered}"
    for s in make_figures.SETS:
        assert (ROOT / s.source).is_dir(), s.source
        assert any((ROOT / s.figures).glob("*.png")), s.figures


def _png(path: pathlib.Path, pixels: np.ndarray) -> pathlib.Path:
    from PIL import Image

    Image.fromarray(pixels.astype(np.uint8), "RGBA").save(path)
    return path


def test_compare_tolerates_small_changes_only(tmp_path):
    pytest.importorskip("PIL")
    base = np.full((100, 100, 4), 255)
    one_faint = base.copy()
    one_faint[0, 0, 0] = 250  # 5 levels, under --level 8
    one_strong = base.copy()
    one_strong[0, 0, 0] = 0  # 1 pixel in 10,000 over the level: within --share 0.001
    many = base.copy()
    many[:5, :, 0] = 0  # 5% of pixels
    ref = _png(tmp_path / "ref.png", base)
    for name, pixels, expected in (("faint", one_faint, True), ("strong", one_strong, True), ("many", many, False)):
        ok, detail = make_figures.compare(_png(tmp_path / f"{name}.png", pixels), ref, level=8, share=0.001)
        assert ok is expected, (name, detail)
    ok, detail = make_figures.compare(_png(tmp_path / "small.png", base[:90]), ref, level=8, share=0.001)
    assert not ok and detail.startswith("size")


def test_one_set_end_to_end(tmp_path, capsys):
    """The KL set redraws from results/published alone and matches the committed PNGs."""
    matplotlib = pytest.importorskip("matplotlib")
    if matplotlib.__version__ != make_figures.DRAWN_WITH:
        pytest.skip(f"committed figures were drawn with matplotlib {make_figures.DRAWN_WITH}")
    assert make_figures.main(["--only", "lm_kl", "--out", str(tmp_path)]) == 0
    assert "3 match, 0 differ, 0 not rebuilt" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "results/published/lm_main/kl/figures").glob("*.png")) == [
        "gain_vs_kl.png", "k1_scatter.png", "kl_by_group.png"]
