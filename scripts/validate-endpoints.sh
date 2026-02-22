#!/usr/bin/env bash
# validate-endpoints.sh — Health-check all vLLM serving endpoints
set -euo pipefail

GPU_PORT="${GPU_PORT:-8000}"
CPU_PORT="${CPU_PORT:-8001}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

check_endpoint() {
    local name="$1" port="$2"
    printf "%-25s " "[$name] :$port"
    if models=$(curl -sf --max-time 5 "http://localhost:$port/v1/models" 2>/dev/null); then
        model_id=$(echo "$models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "unknown")
        echo -e "${GREEN}✓ OK${NC}  model=$model_id"
        return 0
    else
        echo -e "${RED}✗ UNREACHABLE${NC}"
        return 1
    fi
}

quick_inference() {
    local name="$1" port="$2" model="$3"
    printf "%-25s " "  └─ inference test"
    response=$(curl -sf --max-time 30 "http://localhost:$port/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{
            \"model\": \"$model\",
            \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in one word.\"}],
            \"max_tokens\": 10
        }" 2>/dev/null)
    if [ $? -eq 0 ]; then
        content=$(echo "$response" | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'][:50])" 2>/dev/null || echo "?")
        echo -e "${GREEN}✓ OK${NC}  response=\"$content\""
    else
        echo -e "${RED}✗ FAILED${NC}"
    fi
}

echo "════════════════════════════════════════════════════════"
echo " Intel Hybrid Deep Research — Endpoint Validation"
echo "════════════════════════════════════════════════════════"
echo ""

failures=0

# GPU LLM
if check_endpoint "GPU LLM (Qwen3-8B)" "$GPU_PORT"; then
    model=$(curl -sf "http://localhost:$GPU_PORT/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "Qwen/Qwen3-8B")
    quick_inference "GPU LLM" "$GPU_PORT" "$model"
else
    ((failures++))
fi

echo ""

# CPU SLM
if check_endpoint "CPU SLM (Qwen3-4B)" "$CPU_PORT"; then
    model=$(curl -sf "http://localhost:$CPU_PORT/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "Qwen/Qwen3-4B")
    quick_inference "CPU SLM" "$CPU_PORT" "$model"
else
    ((failures++))
fi

echo ""

# Optional: MoE
MOE_PORT="${MOE_PORT:-8002}"
if curl -sf --max-time 2 "http://localhost:$MOE_PORT/v1/models" >/dev/null 2>&1; then
    check_endpoint "MoE (Qwen3-30B-A3B)" "$MOE_PORT"
else
    echo -e "${YELLOW}[MoE] :$MOE_PORT — not running (Phase 2)${NC}"
fi

# Optional: Router
ROUTER_PORT="${ROUTER_PORT:-8888}"
if curl -sf --max-time 2 "http://localhost:$ROUTER_PORT/v1/models" >/dev/null 2>&1; then
    check_endpoint "Semantic Router" "$ROUTER_PORT"
else
    echo -e "${YELLOW}[Router] :$ROUTER_PORT — not running (Phase C)${NC}"
fi

echo ""
echo "════════════════════════════════════════════════════════"
if [ "$failures" -eq 0 ]; then
    echo -e "${GREEN}All required endpoints are healthy.${NC}"
else
    echo -e "${RED}$failures endpoint(s) failed. Check docker compose logs.${NC}"
    exit 1
fi
