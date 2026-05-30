#!/usr/bin/env bash
# Run the Flask app using the project venv (Python 3.11).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -d venv ]]; then
  echo "No venv found. Run: bash scripts/setup_venv.sh"
  exit 1
fi

exec ./venv/bin/python app.py
