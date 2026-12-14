#!/bin/bash
# Create the Python environment at mlx_vlm/.venv, which every script uses.
#   bash scripts/setup.sh
set -e
P=$(cd "$(dirname "$0")/.." && pwd); cd $P
[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "MLX needs an Apple Silicon Mac"; exit 1; }
VENV=mlx_vlm/.venv

# Delete a venv left broken by an earlier failed install, or built on Python older than 3.10
if [ -x $VENV/bin/python ] && ! $VENV/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
  echo "Removing $VENV (Python older than 3.10)"; rm -rf $VENV
fi

if command -v uv >/dev/null; then
  # uv downloads a suitable Python if none is installed
  [ -x $VENV/bin/python ] || uv venv -q --python '>=3.10' $VENV
  uv pip install -q --python $VENV/bin/python -r requirements.txt
else
  if [ ! -x $VENV/bin/python ]; then
    # Use the newest Python 3.10+ on PATH, not whatever python3 happens to be
    PYTHON=""
    for c in python3.13 python3.12 python3.11 python3.10 python3; do
      if command -v $c >/dev/null && $c -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        PYTHON=$c; break
      fi
    done
    [ -n "$PYTHON" ] || { echo "Need Python 3.10 or newer (found: $(python3 --version 2>&1)). Install one, e.g. 'brew install python@3.12' or 'conda create -n py312 python=3.12', or install uv."; exit 1; }
    echo "Using $PYTHON ($($PYTHON --version))"
    $PYTHON -m venv $VENV
  fi
  $VENV/bin/pip install -q --upgrade pip
  $VENV/bin/pip install -q -r requirements.txt
fi
$VENV/bin/python -c "import mlx.core as mx, mlx_vlm, pytest; print('ok: mlx', mx.__version__, 'on', mx.default_device())"
