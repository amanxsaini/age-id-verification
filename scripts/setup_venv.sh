#!/usr/bin/env bash
# Create or refresh the project venv with Python 3.11.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "python3.11 not found. Install Python 3.11 first."
  exit 1
fi

if [[ ! -d venv ]]; then
  echo "Creating venv with Python 3.11..."
  python3.11 -m venv venv
else
  echo "Using existing venv ($(venv/bin/python3 --version))"
fi

venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt -r requirements-dev.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo ""
echo "Done. Activate and run:"
echo "  source venv/bin/activate"
echo "  python app.py"
