#!/usr/bin/env bash
# Add Voicebox (with Stop / Restart) to the app menu. Remove with --uninstall.
# Same as `just install-launcher`.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$REPO/backend/venv/bin/python" "$REPO/scripts/install_launcher.py" "$@"
