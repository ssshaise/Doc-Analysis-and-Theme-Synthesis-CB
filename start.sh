#!/usr/bin/env bash
set -euo pipefail

BACKEND_HOST="${API_HOST:-0.0.0.0}"
BACKEND_PORT="${API_PORT:-8000}"
FRONTEND_PORT="${STREAMLIT_PORT:-8501}"
export BACKEND_URL="${BACKEND_URL:-http://localhost:${BACKEND_PORT}}"

echo "Starting FastAPI Smart RAG backend on ${BACKEND_HOST}:${BACKEND_PORT}..."
uvicorn backend.app.main:app --host "${BACKEND_HOST}" --port "${BACKEND_PORT}" &
BACKEND_PID=$!

cleanup() {
  echo "Stopping backend (PID ${BACKEND_PID})..."
  kill "${BACKEND_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting Streamlit frontend on port ${FRONTEND_PORT} (BACKEND_URL=${BACKEND_URL})..."
streamlit run frontend.py --server.port "${FRONTEND_PORT}" --server.address 0.0.0.0
