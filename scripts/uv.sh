#!/bin/bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH \
  -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u VIRTUAL_ENV -u CUDA_HOME \
  PYTHONNOUSERSITE=1 UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv" \
  UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.python" \
  /home/sustech/.local/bin/uv --project "$PROJECT_ROOT" "$@"

