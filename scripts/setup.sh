#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
if command -v uv >/dev/null 2>&1; then
    uv sync --python 3.12
else
    python3 -m pip install --target "$ROOT/.tools" uv
    PYTHONPATH="$ROOT/.tools" python3 -m uv sync --python 3.12
fi
mkdir -p "${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP="${XDG_DATA_HOME:-$HOME/.local/share}/applications/unframe-me.desktop"
printf '[Desktop Entry]\nType=Application\nName=Unframe Me\nComment=Offline person background removal\nExec="%s/scripts/launch.sh"\nIcon=edit-cut\nTerminal=false\nCategories=Graphics;Photography;\n' "$ROOT" > "$DESKTOP"
printf '\nInstalled. Run scripts/launch.sh or find Unframe Me in your application menu.\n'
