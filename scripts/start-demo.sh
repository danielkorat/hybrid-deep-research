#!/usr/bin/env bash
# start-demo.sh — One-command launcher for the Intel Hybrid Deep Research demo
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "════════════════════════════════════════════════════════"
echo " Intel Hybrid Deep Research — Demo Launcher"
echo "════════════════════════════════════════════════════════"

# ── Step 1: Verify .env exists ────────────────────────────────────────
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "ERROR: $PROJECT_DIR/.env not found. Copy .env.example and edit it."
    exit 1
fi
echo "[1/4] Environment config found."

# ── Step 2: Start vLLM servers ────────────────────────────────────────
echo "[2/4] Starting vLLM servers via docker compose..."
docker compose up -d

echo "      Waiting for servers to become healthy (this may take 2-5 min)..."
echo "      Follow progress:  docker compose logs -f"

# Poll until both endpoints respond (max 10 min)
MAX_WAIT=600
ELAPSED=0
GPU_PORT="${GPU_PORT:-8000}"
CPU_PORT="${CPU_PORT:-8001}"

while [ $ELAPSED -lt $MAX_WAIT ]; do
    gpu_ok=$(curl -sf --max-time 3 "http://localhost:$GPU_PORT/v1/models" >/dev/null 2>&1 && echo 1 || echo 0)
    cpu_ok=$(curl -sf --max-time 3 "http://localhost:$CPU_PORT/v1/models" >/dev/null 2>&1 && echo 1 || echo 0)
    if [ "$gpu_ok" = "1" ] && [ "$cpu_ok" = "1" ]; then
        echo "      ✓ Both vLLM servers are ready."
        break
    fi
    sleep 10
    ELAPSED=$((ELAPSED + 10))
    printf "\r      Waiting... %ds / %ds (GPU=%s CPU=%s)" "$ELAPSED" "$MAX_WAIT" \
        "$([ "$gpu_ok" = 1 ] && echo '✓' || echo '…')" \
        "$([ "$cpu_ok" = 1 ] && echo '✓' || echo '…')"
done

if [ $ELAPSED -ge $MAX_WAIT ]; then
    echo ""
    echo "ERROR: vLLM servers did not become healthy within ${MAX_WAIT}s."
    echo "       Run: docker compose logs -f"
    exit 1
fi

# ── Step 3: Validate endpoints ────────────────────────────────────────
echo "[3/4] Validating endpoints..."
bash "$SCRIPT_DIR/validate-endpoints.sh"

# ── Step 4: Launch LangGraph Studio ───────────────────────────────────
echo "[4/4] Starting LangGraph Studio..."

# Ensure venv exists
if [ ! -d "$PROJECT_DIR/.venv" ]; then
    echo "      Creating Python 3.11 virtual environment..."
    uv venv --python 3.11
fi

echo ""
echo "════════════════════════════════════════════════════════"
echo " LangGraph Studio launching at http://127.0.0.1:2024"
echo "════════════════════════════════════════════════════════"
echo ""

# Run LangGraph dev server (blocking)
source "$PROJECT_DIR/.venv/bin/activate"
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . \
    --python 3.11 langgraph dev --allow-blocking
