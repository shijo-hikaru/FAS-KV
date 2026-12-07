#!/usr/bin/env bash
# Check out kvpress' benchmark code (not part of the pip package) at the commit used in the paper.
# Nothing in it is modified: FAS-KV is registered at runtime by eval/run_eval.py.
set -euo pipefail

KVPRESS_COMMIT="fa7a0dc1d6d5332a8ab00d03c67de7182c6846b0"  # kvpress v0.5.3
DEST="$(cd "$(dirname "$0")/.." && pwd)/third_party/kvpress"

if [ ! -d "$DEST/.git" ]; then
  git clone --filter=blob:none https://github.com/NVIDIA/kvpress.git "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$KVPRESS_COMMIT" 2>/dev/null || true
git -C "$DEST" checkout --quiet "$KVPRESS_COMMIT"
echo "kvpress evaluation code ready at $DEST/evaluation (commit $KVPRESS_COMMIT)"
