#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Check macOS WeasyPrint native libs (pango / cairo)
if [[ "$(uname)" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
  if ! brew list pango >/dev/null 2>&1; then
    echo "Installing WeasyPrint system libraries via Homebrew (pango, cairo, libffi)..."
    brew install pango cairo libffi gdk-pixbuf
  fi
  export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:${DYLD_FALLBACK_LIBRARY_PATH:-}"
fi

# Pick best available Python (>=3.10 preferred, fallback to python3)
PY_BIN="python3"
for cand in /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3; do
  if [[ -x "$cand" ]]; then
    PY_BIN="$cand"
    break
  fi
done

if [[ ! -d ".venv" ]]; then
  echo "Creating virtual environment with $PY_BIN ..."
  "$PY_BIN" -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip -q
echo "Installing Python dependencies..."
pip install -r requirements.txt -q

export GCP_PROJECT_ID="${GCP_PROJECT_ID:-dehandwriting-515403}"
echo ""
echo "=========================================================="
echo "  ExamClean AI (Vision-to-Code Dehandwriting Web App)"
echo "  Open in browser: http://localhost:8000"
echo "  GCP Project    : $GCP_PROJECT_ID"
echo "=========================================================="
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
