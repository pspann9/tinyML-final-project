#!/bin/bash
# Create the Python environment at mlx_vlm/.venv, which every script uses.
#   bash scripts/setup.sh
set -e
P=$(cd "$(dirname "$0")/.." && pwd); cd $P
[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "MLX needs an Apple Silicon Mac"; exit 1; }
VENV=mlx_vlm/.venv
if command -v uv >/dev/null; then
  [ -x $VENV/bin/python ] || uv venv -q $VENV
  uv pip install -q --python $VENV/bin/python -r requirements.txt
else
  [ -x $VENV/bin/python ] || python3 -m venv $VENV
  $VENV/bin/pip install -q --upgrade pip
  $VENV/bin/pip install -q -r requirements.txt
fi
$VENV/bin/python -c "import mlx.core as mx, mlx_vlm; print('ok: mlx', mx.__version__, 'on', mx.default_device())"
