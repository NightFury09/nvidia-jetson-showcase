#!/usr/bin/env bash
# Re-render the booth signage: signage.html -> NVIDIA_Signage.pdf (US Letter, 1 page).
# Needs Chromium and an internet connection the first time (Carlito/Arimo web fonts).
set -euo pipefail
cd "$(dirname "$0")"
PROF="$(mktemp -d)"
chromium --headless=new --no-sandbox --user-data-dir="$PROF" --no-pdf-header-footer \
  --virtual-time-budget=8000 --print-to-pdf="$PWD/NVIDIA_Signage.pdf" "file://$PWD/signage.html" 2>/dev/null
rm -rf "$PROF"
echo "wrote $PWD/NVIDIA_Signage.pdf"
