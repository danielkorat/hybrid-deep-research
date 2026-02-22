# Intel Hybrid Deep Research — Setup Guide

Production-grade deep research assistant running on Intel Xeon 6 + Arc Pro B60, using a 2-tier hybrid CPU/GPU inference architecture.

## Prerequisites

| Requirement | Version/Spec |
|---|---|
| OS | Ubuntu 24.04+ with KMD 6.14.0+ |
| Docker | 24.0+ with compose v2 |
| Python | 3.11 |
| GPU drivers | Intel compute-runtime for Arc Pro B60 |
| Hardware | Xeon 6 + 4-8x Arc Pro B60 (24 GB each) |

## Quick Start (5 minutes, after model download)

```bash
# 1. Clone and enter the project
git clone <your-repo-url> && cd hybrid-deep-research

# 2. Configure
cp .env.example .env   # or edit .env directly
# Edit .env: set TAVILY_API_KEY and any LANGSMITH keys

# 3. Launch everything
bash scripts/start-demo.sh
```

The start script will:
1. Start vLLM GPU + CPU servers via docker compose
2. Wait for both endpoints to become healthy
3. Validate endpoints
4. Launch LangGraph Studio at `http://127.0.0.1:2024`

## Manual Setup (Step by Step)

### Step 1: Pull Docker Images

```bash
docker pull intel/vllm:0.10.2-xpu   # GPU inference (XPU)
docker pull intel/vllm:latest        # CPU inference
```

### Step 2: Pre-download Models

```bash
# Uses your HuggingFace cache; models are ~16GB + ~8GB
pip install huggingface-hub
huggingface-cli download Qwen/Qwen3-8B
huggingface-cli download Qwen/Qwen3-4B
```

### Step 3: Start vLLM Servers

```bash
cd /path/to/hybrid-deep-research
docker compose up -d
docker compose logs -f   # watch startup
```

Wait until both services are healthy:
```bash
docker compose ps   # STATUS should show "healthy"
```

### Step 4: Validate Endpoints

```bash
bash scripts/validate-endpoints.sh
```

Expected output:
```
[GPU LLM (Qwen3-8B)]     :8000  ✓ OK  model=Qwen/Qwen3-8B
  └─ inference test               ✓ OK  response="Hello"
[CPU SLM (Qwen3-4B)]     :8001  ✓ OK  model=Qwen/Qwen3-4B
  └─ inference test               ✓ OK  response="Hello"
```

### Step 5: Install Python Dependencies

```bash
pip install uv          # if not already installed
uv venv --python 3.11
source .venv/bin/activate
uv sync
```

### Step 6: Launch LangGraph Studio

```bash
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . \
    --python 3.11 langgraph dev --allow-blocking
```

Open `http://127.0.0.1:2024` in your browser.

### Step 8: Run a Test Query

In LangGraph Studio, submit:
> "Compare the latest approaches to federated learning and their trade-offs"

The agent will:
- Research via **Qwen3-8B on GPU** (reasoning, tool calling)
- Summarize search results via **Qwen3-4B on CPU** (extraction, compression)
- Write the final report via **Qwen3-8B on GPU** (long-form generation)

## Architecture (2-Tier)

```
┌──────────────────────────────────────────────────────┐
│              LangGraph Studio (:2024)                 │
└──────────────┬───────────────────────────────────────┘
               │
┌──────────────▼───────────────────────────────────────┐
│            XEON 6 — Orchestration & SLM              │
│  ┌──────────────┐  ┌──────────────────────────────┐  │
│  │ LangGraph    │  │ vLLM CPU — Qwen3-4B (:8001)  │  │
│  │ Agent        │  │ Summarization, Compression    │  │
│  └──────┬───────┘  └──────────────────────────────┘  │
│         │                                            │
└─────────┼────────────────────────────────────────────┘
          │
┌─────────▼────────────────────────────────────────────┐
│          ARC PRO B60 — Heavy LLM Inference           │
│  ┌────────────────────────────────────────────────┐  │
│  │ vLLM XPU — Qwen3-8B (BF16, TP=4) (:8000)      │  │
│  │ Research reasoning, Report writing              │  │
│  └────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
```

## Model-to-Compute Mapping

| Agent Role | Model | Compute | Port | Rationale |
|---|---|---|---|---|
| Summarization | Qwen3-4B | Xeon 6 CPU | :8001 | Light extraction; AMX delivers fast TPOT |
| Research | Qwen3-8B | 4x B60 GPU | :8000 | Tool calling + multi-step reasoning |
| Compression | Qwen3-4B | Xeon 6 CPU | :8001 | Distill findings; same as summarization |
| Report Writing | Qwen3-8B | 4x B60 GPU | :8000 | Long-form generation needs GPU throughput |

## Benchmarking

```bash
python scripts/benchmark-ab.py --query "Your research question here"
```

## Troubleshooting

| Problem | Solution |
|---|---|
| GPU server won't start | Check `ONEAPI_DEVICE_SELECTOR` in `.env`; run `sycl-ls` to list devices |
| OOM on GPU | Reduce `GPU_MAX_MODEL_LEN` or `GPU_MEM_UTIL` in `.env` |
| CPU server slow startup | First run downloads the model; subsequent starts are fast |
| Tool calling failures | Qwen3 models need `--tool-call-parser hermes`; already configured |
| LangGraph can't connect | Ensure `.env` is in the project root with correct `*_BASE_URL` values |

## Scaling to 3-Tier (Phase 2)

To add the MoE model (Qwen3-30B-A3B on GPUs 4-7):

1. Uncomment the `vllm-moe` service in `docker-compose.yml`
2. Set `GPU_DEVICE_SELECTOR=level_zero:0,1,2,3` (already default)
3. The MoE server binds to GPUs 4-7 via its own `ONEAPI_DEVICE_SELECTOR`
4. Update `.env` to route advanced reasoning to `:8002`

## Enabling Semantic Router (Phase C)

1. Uncomment the `router` service in `docker-compose.yml`
2. Edit `routing-config.yaml` to tune signal keywords/thresholds
3. Update all `*_BASE_URL` in `.env` to `http://localhost:8888/v1`
4. The router automatically handles CPU/GPU split
