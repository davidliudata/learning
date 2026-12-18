#!/usr/bin/env bash
# Set up a working copy of the official CS336 A5 repo with this folder's files dropped in.
#
#   bash setup_workspace.sh            # -> ./work/assignment5-alignment
#   bash setup_workspace.sh ~/code/a5  # -> ~/code/a5
#
# Safe to re-run: it re-copies scripts/tools, never overwrites your grpo.py once it exists.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HERE/work/assignment5-alignment}"

if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/stanford-cs336/assignment5-alignment.git "$DEST"
fi
cd "$DEST"

# Your implementation file: copy the stub only the first time.
if [ ! -f cs336_alignment/grpo.py ]; then
  cp "$HERE/cs336_alignment/grpo.py" cs336_alignment/grpo.py
else
  echo "keeping existing cs336_alignment/grpo.py"
fi
mkdir -p scripts tools experiments runs
cp "$HERE"/scripts/*.py scripts/
cp "$HERE"/tools/*.py tools/

uv sync --no-install-package flash-attn   # CPU is enough for the unit tests
uv run python tools/wire_adapters.py      # point tests/adapters.py at cs336_alignment/grpo.py
uv run python tools/make_tiny_model.py --out runs/tiny_model

echo
echo "Done. Next:"
echo "  cd $DEST"
echo "  uv run pytest tests/test_grpo.py      # all 19 fail with NotImplementedError until you implement grpo.py"
