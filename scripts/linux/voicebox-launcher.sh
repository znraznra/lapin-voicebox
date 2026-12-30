#!/usr/bin/env bash
# Kept so app-menu entries installed by older versions keep working.
# The real launcher is scripts/voicebox_launcher.py (start / stop / restart).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$REPO/backend/venv/bin/python" "$REPO/scripts/voicebox_launcher.py" "${@:-start}"
