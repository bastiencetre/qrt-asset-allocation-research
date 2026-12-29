#!/bin/zsh
# Creates the local environment. Nothing is installed system-wide.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-/opt/homebrew/bin/python3.12}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q -U pip
if [ -f requirements.txt ]; then .venv/bin/pip install -q -r requirements.txt
else .venv/bin/pip install -q -r requirements.in; fi
.venv/bin/pip install -q --no-deps -e .
# LightGBM looks for libomp in Homebrew. Reuse the copy bundled with scikit-learn:
# no global install, and a single OpenMP runtime in the process.
LGB=$(find .venv/lib -name lib_lightgbm.dylib | head -1)
if [ "$(uname)" = Darwin ] && ! otool -l "$LGB" | grep -q 'sklearn/.dylibs'; then
  install_name_tool -add_rpath '@loader_path/../../sklearn/.dylibs' "$LGB" 2>/dev/null
  codesign --force -s - "$LGB" 2>/dev/null
fi
.venv/bin/python -c "import lightgbm, sklearn, qrtlab; print('OK lightgbm', lightgbm.__version__, '| sklearn', sklearn.__version__)"
