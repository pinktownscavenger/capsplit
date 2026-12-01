#!/bin/sh
# Rebuild every report figure from published files and compare it with the committed PNG.
# Usage: scripts/make_figures.sh [--in-place] [--only SET ...] [--list]   (see scripts/make_figures.py)
# Needs the deep and viz extras: pip install -e ".[deep,viz]". Set PYTHON to choose the interpreter.
set -eu
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" scripts/make_figures.py "$@"
