#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="$REPO_ROOT/.local_env"

mkdir -p "$ENV_ROOT/bin" "$ENV_ROOT/python" "$ENV_ROOT/uv-cache" \
         "$ENV_ROOT/tools" "$ENV_ROOT/mpl-cache" "$ENV_ROOT/xdg-cache" \
         "$ENV_ROOT/xdg-data" "$ENV_ROOT/tmp"

export UV_PYTHON_INSTALL_DIR="$ENV_ROOT/python"
export UV_CACHE_DIR="$ENV_ROOT/uv-cache"
export UV_TOOL_DIR="$ENV_ROOT/tools"
export XDG_CACHE_HOME="$ENV_ROOT/xdg-cache"
export XDG_DATA_HOME="$ENV_ROOT/xdg-data"
export MPLCONFIGDIR="$ENV_ROOT/mpl-cache"
export TMPDIR="$ENV_ROOT/tmp"
export UV_NO_MODIFY_PATH=1

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
    UV_TARGET="aarch64-apple-darwin"
else
    UV_TARGET="x86_64-apple-darwin"
fi

UV_BIN="$ENV_ROOT/bin/uv"
if [ ! -x "$UV_BIN" ]; then
    echo "[1/4] Downloading portable uv ($UV_TARGET) into $ENV_ROOT/bin ..."
    TAR_PATH="$ENV_ROOT/tmp/uv.tar.gz"
    curl -LsSf "https://github.com/astral-sh/uv/releases/latest/download/uv-${UV_TARGET}.tar.gz" -o "$TAR_PATH"
    tar -xzf "$TAR_PATH" -C "$ENV_ROOT/tmp"
    mv "$ENV_ROOT/tmp/uv-${UV_TARGET}/uv" "$UV_BIN"
    chmod +x "$UV_BIN"
    rm -rf "$TAR_PATH" "$ENV_ROOT/tmp/uv-${UV_TARGET}"
fi

echo "[2/4] Installing standalone Python 3.12 into $UV_PYTHON_INSTALL_DIR ..."
"$UV_BIN" python install 3.12

echo "[3/4] Creating virtual environment at $ENV_ROOT/venv ..."
"$UV_BIN" venv "$ENV_ROOT/venv" --python 3.12 --seed

echo "[4/4] Installing isolated ML and presentation packages ..."
"$UV_BIN" pip install --python "$ENV_ROOT/venv/bin/python" \
    numpy pandas scipy scikit-learn catboost matplotlib python-pptx

cat > "$ENV_ROOT/env.sh" <<EOF
ENV_ROOT="$ENV_ROOT"
export UV_PYTHON_INSTALL_DIR="\$ENV_ROOT/python"
export UV_CACHE_DIR="\$ENV_ROOT/uv-cache"
export UV_TOOL_DIR="\$ENV_ROOT/tools"
export XDG_CACHE_HOME="\$ENV_ROOT/xdg-cache"
export XDG_DATA_HOME="\$ENV_ROOT/xdg-data"
export MPLCONFIGDIR="\$ENV_ROOT/mpl-cache"
export TMPDIR="\$ENV_ROOT/tmp"
export PATH="\$ENV_ROOT/venv/bin:\$ENV_ROOT/bin:\$PATH"
EOF

"$ENV_ROOT/venv/bin/python" -c "
import sys, numpy, pandas, scipy, sklearn, catboost, matplotlib, pptx
print('Python:', sys.version.split()[0])
print('numpy:', numpy.__version__, 'pandas:', pandas.__version__, 'sklearn:', sklearn.__version__)
print('catboost:', catboost.__version__, 'pptx:', pptx.__version__)
"
echo "Done! Everything is isolated inside: $ENV_ROOT"
echo "To remove completely: rm -rf \"$ENV_ROOT\""
