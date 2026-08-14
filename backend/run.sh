#!/usr/bin/env bash
# Start the FastAPI backend. Run from the backend/ directory.
#
#   ./run.sh
#
# For demo mode without a Groq key:  EMAIL_MOCK=1 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
exec uvicorn app.main:app --reload --port 8000
