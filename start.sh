#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec .venv/bin/python -u server.py --port "${1:-8765}"