#!/usr/bin/env bash
# Start the whole local backend in one command:
#   1. Docker Desktop, if the engine is not answering
#   2. the metacog-pg Postgres container (restored dump, host port 45432)
#   3. uvicorn on 127.0.0.1:8000, with --reload
#
# Usage:  ./dev.sh [extra uvicorn args]
#
# Only the Knowledge Hub routes (/knowledge/upload, /knowledge/ask) need the
# database; the interview routes and /health do not. Starting both together just
# keeps local work to a single command.
#
# Override with: METACOG_CONTAINER, METACOG_DB_PORT, METACOG_API_PORT,
# METACOG_WAIT_SECONDS, DOCKER_DESKTOP (path to Docker Desktop.exe).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CONTAINER="${METACOG_CONTAINER:-metacog-pg}"
DB_PORT="${METACOG_DB_PORT:-45432}"
API_PORT="${METACOG_API_PORT:-8000}"
WAIT_SECONDS="${METACOG_WAIT_SECONDS:-180}"

say() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- 1. Docker engine -------------------------------------------------------
engine_up() { docker info >/dev/null 2>&1; }

start_docker_desktop() {
  local exe="${DOCKER_DESKTOP:-/c/Program Files/Docker/Docker/Docker Desktop.exe}"
  if [[ "$(uname -s)" == "Darwin" ]]; then
    open -a Docker
  elif [[ -x "$exe" ]]; then
    ( "$exe" >/dev/null 2>&1 & )
  elif command -v docker-desktop >/dev/null 2>&1; then
    docker-desktop >/dev/null 2>&1 &
  else
    die "Docker Desktop not found - set DOCKER_DESKTOP to its executable"
  fi
}

if ! engine_up; then
  say "Docker engine is not running - starting Docker Desktop"
  start_docker_desktop
  deadline=$((SECONDS + WAIT_SECONDS))
  until engine_up; do
    (( SECONDS < deadline )) || die "Docker engine did not start within ${WAIT_SECONDS}s"
    sleep 2
  done
fi
say "Docker engine is up"

# --- 2. Postgres container --------------------------------------------------
running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo missing)"
if [[ "$running" == "missing" ]]; then
  die "container '$CONTAINER' does not exist - create it with:
  docker run -d --name $CONTAINER --restart unless-stopped \\
    -e POSTGRES_USER=metacog -e POSTGRES_PASSWORD=metacog -e POSTGRES_DB=metacog \\
    -p 127.0.0.1:${DB_PORT}:5432 pgvector/pgvector:pg18"
fi
if [[ "$running" != "true" ]]; then
  say "starting container $CONTAINER"
  docker start "$CONTAINER" >/dev/null
fi

deadline=$((SECONDS + 60))
until docker exec "$CONTAINER" pg_isready -U metacog -d metacog >/dev/null 2>&1; do
  (( SECONDS < deadline )) || die "Postgres in '$CONTAINER' did not accept connections within 60s"
  sleep 1
done
say "Postgres ready on 127.0.0.1:${DB_PORT}"

# --- 3. API -----------------------------------------------------------------
PYTHON=""
for candidate in .venv/Scripts/python.exe .venv/Scripts/python .venv/bin/python; do
  if [[ -x "$candidate" ]]; then PYTHON="$candidate"; break; fi
done
[[ -n "$PYTHON" ]] || die "no virtualenv python found in .venv - create it first"

health="$(curl -s -m 2 "http://127.0.0.1:${API_PORT}/health" || true)"
if [[ -n "$health" ]]; then
  if [[ "$health" == *'"status":"ok"'* ]]; then
    say "the API is already running on http://127.0.0.1:${API_PORT} - nothing to do"
    exit 0
  fi
  die "port ${API_PORT} is taken by another process (not this API) - stop it first"
fi

say "starting the API on http://127.0.0.1:${API_PORT}"
exec "$PYTHON" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" --reload "$@"
