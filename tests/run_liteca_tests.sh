#!/usr/bin/env bash
# CPU-only tests of the LiteCa glue against upstream's real H3 transformer. Run inside WSL:
#   bash tests/run_liteca_tests.sh [unittest args, e.g. Identity.test_wrapped_functions_are_put_back]
# EXO2EGO_UPSTREAM (default ~/casual_exo2ego/upstream) and PYTHON (default the worker venv) can be overridden.
# No GPU is used, and nothing is installed.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UPSTREAM="${EXO2EGO_UPSTREAM:-$HOME/casual_exo2ego/upstream}"
PYTHON="${PYTHON:-$HOME/casual_exo2ego/venv/bin/python}"
export EXO2EGO_UPSTREAM="$UPSTREAM"
export CUDA_VISIBLE_DEVICES=-1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
cd "$UPSTREAM"
exec "$PYTHON" -B "$HERE/test_liteca_ego.py" "$@"
