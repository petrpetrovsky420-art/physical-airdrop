#!/usr/bin/env bash
# Physical AirDrop: one-command start (macOS / Linux).
#   ./start.sh            install deps (first run), build frontend, start HTTPS server on :8443
#   ./start.sh --no-ml    skip torch/transformers (demo mode + heuristic depth only)
#   ./start.sh --dev      also run the Vite dev server with hot reload on :5173
#   ./start.sh --http     plain HTTP (USB only: Chrome treats http://localhost via adb reverse as secure)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
PORT="${PORT:-8443}"
WITH_ML=1
DEV=0
SCHEME=https
for arg in "$@"; do
  case "$arg" in
    --no-ml) WITH_ML=0 ;;
    --dev) DEV=1 ;;
    --http) SCHEME=http ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*"; }

# --- Python backend --------------------------------------------------------------------------
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || { echo "Python 3.10+ is required"; exit 1; }
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "Python 3.10+ is required (found $("$PY" --version))"; exit 1; }

VENV="$ROOT/backend/.venv"
if [ ! -x "$VENV/bin/python" ]; then
  say "Creating Python virtualenv ($("$PY" --version))"
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
fi
VPY="$VENV/bin/python"

stamp_install() {  # reinstall only when the requirements file changes
  local req="$1" stamp="$VENV/.$(basename "$1").stamp"
  if [ ! -f "$stamp" ] || ! cmp -s "$req" "$stamp"; then
    say "Installing $(basename "$req")"
    "$VPY" -m pip install -r "$req" && cp "$req" "$stamp"
  fi
}
stamp_install backend/requirements.txt
if [ "$WITH_ML" = 1 ]; then
  stamp_install backend/requirements-ml.txt || warn "ML dependencies failed to install; photo/video will use heuristic depth."
fi
(cd backend && "$VPY" - <<'PYEOF'
from app.device import detect_device
d = detect_device()
print(f"    compute device: {d.device} ({d.name}), torch={d.torch_version}")
PYEOF
)

# --- HTTPS certificates ----------------------------------------------------------------------
say "Checking HTTPS certificates"
"$VPY" backend/scripts/gen_certs.py

# --- Frontend --------------------------------------------------------------------------------
command -v npm >/dev/null 2>&1 || { echo "Node.js 18+ (npm) is required: https://nodejs.org"; exit 1; }
if [ ! -d frontend/node_modules ] || [ frontend/package.json -nt frontend/node_modules ]; then
  say "Installing frontend dependencies"
  (cd frontend && npm install --no-fund --no-audit)
fi
say "Building frontend"
(cd frontend && npm run build --silent)

# --- Android over USB ------------------------------------------------------------------------
if command -v adb >/dev/null 2>&1 && adb get-state >/dev/null 2>&1; then
  adb reverse "tcp:$PORT" "tcp:$PORT" >/dev/null && say "adb reverse tcp:$PORT -> phone can open $SCHEME://localhost:$PORT"
fi

# --- Run -------------------------------------------------------------------------------------
echo
say "Open on your phone:"
echo "    Android over USB (adb reverse):  $SCHEME://localhost:$PORT   <- recommended"
if [ "$SCHEME" = https ]; then
"$VPY" - "$PORT" <<'PYEOF'
import json, sys
from pathlib import Path
for ip in json.loads(Path("certs/server.json").read_text())["ips"]:
    if ip != "127.0.0.1":
        print(f"    Android over Wi-Fi (same LAN):   https://{ip}:{sys.argv[1]}")
PYEOF
fi
[ "$SCHEME" = https ] && echo "    (Self-signed certificate: in Chrome tap Advanced -> Proceed once.)"
echo
if [ -z "$(command -v adb || true)" ]; then warn "adb not found: install Android platform-tools for USB (see README)"; fi

if [ "$DEV" = 1 ]; then
  (cd frontend && npx vite --host) &
  trap 'kill %1 2>/dev/null || true' EXIT
fi
cd backend
if [ "$SCHEME" = http ]; then
  exec "$VPY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
fi
exec "$VPY" -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT" \
  --ssl-keyfile "$ROOT/certs/server.key" --ssl-certfile "$ROOT/certs/server.crt"
