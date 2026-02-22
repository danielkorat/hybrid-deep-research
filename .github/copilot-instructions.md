# Intel Hybrid Deep Research Demo — Project Guide

> **Target**: Working demo on an 8x Intel Arc Pro B60 + Xeon 6 workstation (Project Battlematrix class).
> **Stack**: `open_deep_research` (LangGraph) + vLLM (XPU & CPU) + Qwen3 models.
> **Status**: Phase A+B complete (2-tier serving + agent integration). Phase C (semantic router) prepared.

---

## 1. Current Project Structure

```
hybrid-deep-research/
├── docker-compose.yml              # 2-tier vLLM servers (GPU + CPU)
├── .env                            # Model config, API keys, feature flags
├── .env.example                    # Template for .env
├── langgraph.json                  # LangGraph agent entrypoint → src/open_deep_research/deep_researcher.py:deep_researcher
├── pyproject.toml                  # Python deps (uv managed)
├── uv.lock                        # Locked dependency versions
├── routing-config.yaml             # Semantic router config (Phase C — not yet active)
├── src/
│   └── open_deep_research/         # Patched LangGraph deep research agent
│       ├── configuration.py        # Pydantic Configuration with per-role base_url fields
│       ├── deep_researcher.py      # Main LangGraph graph (721 lines, 5 nodes)
│       ├── prompts.py              # System prompts for all agent roles
│       ├── state.py                # LangGraph state schemas
│       └── utils.py                # Tools (Tavily search), summarization, API key resolution
├── scripts/
│   ├── start-demo.sh               # One-command launcher (docker compose + LangGraph Studio)
│   ├── validate-endpoints.sh       # Health-check all vLLM endpoints
│   └── benchmark-ab.py             # A/B streaming benchmark (GPU vs CPU vs router)
├── docs/
│   ├── SETUP.md                    # Detailed setup guide
│   └── DEMO_SCRIPT.md              # Live demo talk track
├── patches/
│   └── intel-hybrid-base-url.patch # Reproducible 165-line patch vs upstream
├── examples/                       # Upstream example configs
├── grafana/
│   └── dashboard.json              # Placeholder Prometheus/Grafana dashboard
├── tests/                          # Upstream evaluation scripts
├── CLAUDE.md                       # Upstream Claude code instructions
├── LICENSE                         # MIT license
└── README.md                       # Project overview and quick start
```

This is a **flattened fork** of [langchain-ai/open_deep_research](https://github.com/langchain-ai/open_deep_research). The upstream repo was cloned, patched for per-role `base_url` support, and its contents merged into the project root (no nested subdirectory).

---

## 2. System Architecture

### 2.1 Hardware Inventory

| Component | Spec | Role |
|---|---|---|
| **CPU** | Intel Xeon 6 (6767P or equiv), 64c/128t, 350W TDP | Orchestrator, SLM inference (vLLM CPU), semantic router, tools |
| **GPU** | 8x Intel Arc Pro B60 (24 GB GDDR6 each, 200W TDP each) | LLM inference via vLLM XPU |
| **Total VRAM** | 192 GB | Qwen3-8B TP=4 on GPUs 0-3 (Phase 1), Qwen3-30B-A3B TP=4 on GPUs 4-7 (Phase 2) |
| **RAM** | >=512 GB DDR5 MRDIMM | SLM inference (AMX), embedding cache, agent state |

### 2.2 Current 2-Tier Architecture (Phase 1)

```
+---------------------------------------------------------------------+
|                     LangGraph Studio UI (:2024)                      |
+----------------------------+----------------------------------------+
                             | HTTP
                             v
+---------------------------------------------------------------------+
|           XEON 6 — Orchestration & Lightweight Inference             |
|                                                                     |
|  +-------------------+             +----------------------------+   |
|  |  LangGraph Agent  |             |  vLLM (CPU) — Qwen3-4B    |   |
|  |  open_deep_       |  ←──────>   |  Summarization, compression|   |
|  |  research         |             |  Port :8001                |   |
|  +--------+----------+             +----------------------------+   |
|           |                                                         |
+-----------+---------------------------------------------------------+
            |
            v
+---------------------------------------------------------------------+
|              BATTLEMAGE GPUs — Heavy LLM Inference                   |
|                                                                     |
|  +---------------------------------------------------------------+  |
|  |  vLLM (XPU) — Qwen3-8B (BF16) — TP=4 — GPUs 0-3 (:8000)    |  |
|  |  Research reasoning, report writing                           |  |
|  +---------------------------------------------------------------+  |
+---------------------------------------------------------------------+
```

### 2.3 Planned 3-Tier Architecture (Phase 2)

GPUs 4-7 serve Qwen3-30B-A3B MoE for advanced reasoning on port `:8002`. The MoE service definition is ready in `docker-compose.yml` (commented out). Semantic router on `:8888` would dynamically route between all three tiers.

### 2.4 Workload-to-Compute Mapping

The `open_deep_research` agent has 4 configurable model roles:

| Agent Role | Model | Compute | vLLM Port | Why This Tier |
|---|---|---|---|---|
| **Summarization** | Qwen3-4B | Xeon 6 CPU | `:8001` | Light extraction task; Xeon 6 AMX delivers <100ms TPOT |
| **Research** (sub-agents) | Qwen3-8B | 4x B60 (TP=4) | `:8000` | Tool calling + multi-step reasoning |
| **Compression** | Qwen3-4B | Xeon 6 CPU | `:8001` | Distill findings; same complexity as summarization |
| **Report Writing** | Qwen3-8B | 4x B60 (TP=4) | `:8000` | Long-form generation needs GPU throughput |

### 2.5 Model Selection Rationale

| Model | Params | Why |
|---|---|---|
| **Qwen3-4B** (SLM) | 4B dense | Rivals Qwen2.5-7B on benchmarks. Native tool calling + structured output. Fits in Xeon 6 RAM with AMX. |
| **Qwen3-8B** (LLM) | 8B dense | Matches Qwen2.5-14B quality. Excellent tool calling, reasoning. BF16 fits in 4x B60 with 32K context. |
| **Qwen3-30B-A3B** (MoE, Phase 2) | 30B total, 3B active | MoE: only 3B params active per token. Leverages Intel's persistent zero-gap MoE kernel (>80% HW utilization). |

---

## 3. What Was Patched (and Why)

The upstream `open_deep_research` uses OpenAI/Anthropic cloud endpoints. We patched 3 files (51 insertions, 4 deletions) to support per-role vLLM `base_url` routing.

### 3.1 Patch Summary

**File: `src/open_deep_research/configuration.py`** (4 fields added)

Added `Optional[str]` base_url fields to `Configuration`:
- `summarization_model_base_url`
- `research_model_base_url`
- `compression_model_base_url`
- `final_report_model_base_url`

These are read from environment variables automatically via `Configuration.from_runnable_config()`, which uppercases field names and reads from `os.environ`.

**File: `src/open_deep_research/deep_researcher.py`** (2 changes)

1. Added `"base_url"` to the `configurable_fields` tuple of `configurable_model`:
   ```python
   configurable_model = init_chat_model(configurable_fields=("model", "model_provider", "max_tokens", "api_key", "base_url"))
   ```

2. Added `"base_url": configurable.<role>_model_base_url` to all 6 model config dicts (`research_model_config`, `compression_model_config`, `supervisor_model_config`, `research_agent_config`, `final_report_config`, and the clarification model config).

**File: `src/open_deep_research/utils.py`** (2 changes)

1. `init_chat_model` call in `_get_max_content_length_model()` now passes `base_url=configurable.summarization_model_base_url`.
2. `get_api_key_for_model()` returns `"not-needed"` fallback instead of `None` when no API key is set (vLLM doesn't need real keys).

### 3.2 Reproducible Patch

The full patch is saved in `patches/intel-hybrid-base-url.patch`. To apply to a fresh clone:
```bash
git clone https://github.com/langchain-ai/open_deep_research.git
cd open_deep_research
git apply ../patches/intel-hybrid-base-url.patch
```

---

## 4. Key Implementation Details

### 4.1 How Model Configuration Works

The `configurable_model` pattern in LangGraph:
1. A global `configurable_model` is created with `init_chat_model(configurable_fields=(...))` — no model specified yet
2. Each graph node calls `configurable_model.with_config({"configurable": {...}})` to bind a specific model name, base_url, api_key, etc. at runtime
3. The config dict is built from `Configuration.from_runnable_config()`, which reads env vars

**Critical**: `base_url` MUST be listed in `configurable_fields` AND passed in each `.with_config()` dict. If only one is done, the field is silently ignored.

### 4.2 Configuration via Environment Variables

`Configuration.from_runnable_config()` reads env vars by uppercasing field names:
- `research_model` → `RESEARCH_MODEL`
- `research_model_base_url` → `RESEARCH_MODEL_BASE_URL`
- `summarization_model` → `SUMMARIZATION_MODEL`
- etc.

Model names use `provider:model` format (e.g., `openai:Qwen/Qwen3-8B`).

### 4.3 vLLM Tool Calling

Qwen3 models require `--tool-call-parser hermes` in vLLM for tool calling to work. This is set in `docker-compose.yml`. Without it, tool calls fail silently (model generates text instead of structured tool_call objects).

### 4.4 LangGraph Graph Structure

The compiled graph has 5 nodes:
```
__start__ → clarify_with_user → write_research_brief → research_supervisor → final_report_generation → __end__
```

- `clarify_with_user`: Optional clarification loop (skipped when `ALLOW_CLARIFICATION=false`)
- `write_research_brief`: Generates research plan with sections and queries
- `research_supervisor`: Spawns N parallel research sub-agents, each doing tool-augmented search
- `final_report_generation`: Synthesizes findings into a structured report

---

## 5. Environment Configuration

### 5.1 Required `.env` Variables

```bash
# Search backend
SEARCH_API=tavily
TAVILY_API_KEY=<your_key>

# Summarization model → CPU SLM
SUMMARIZATION_MODEL=openai:Qwen/Qwen3-4B
SUMMARIZATION_MODEL_BASE_URL=http://localhost:8001/v1

# Research model → GPU LLM
RESEARCH_MODEL=openai:Qwen/Qwen3-8B
RESEARCH_MODEL_BASE_URL=http://localhost:8000/v1

# Compression model → CPU SLM
COMPRESSION_MODEL=openai:Qwen/Qwen3-4B
COMPRESSION_MODEL_BASE_URL=http://localhost:8001/v1

# Report writing model → GPU LLM
FINAL_REPORT_MODEL=openai:Qwen/Qwen3-8B
FINAL_REPORT_MODEL_BASE_URL=http://localhost:8000/v1
```

### 5.2 Optional Tuning Variables

```bash
ALLOW_CLARIFICATION=false              # Skip clarification loop for faster demo
MAX_RESEARCHER_ITERATIONS=2            # Cap supervisor iterations (default: 6)
MAX_CONCURRENT_RESEARCH_UNITS=3        # Parallel sub-agents (default: 5)
```

### 5.3 Observability (Optional)

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=<your_langsmith_key>
LANGCHAIN_PROJECT=intel-deep-research-demo
```

---

## 6. The Semantic Router — Phase C (Prepared, Not Active)

### 6.1 Core Insight

In a typical deep research pipeline, ~60-70% of all LLM calls are "cheap" calls: summarizing search results, compressing findings, parsing tool outputs, generating search queries. The vLLM Semantic Router (Signal-Decision Architecture) makes the CPU/GPU split automatic and dynamic.

### 6.2 How to Enable

1. Uncomment the `router` service in `docker-compose.yml`
2. Point all `*_BASE_URL` env vars to `http://localhost:8888/v1`
3. The router reads `routing-config.yaml` and routes by keyword/embedding signals

### 6.3 Expected Impact

- ~47% latency reduction vs always-use-LLM baseline
- ~48% GPU token savings
- Router runs entirely on CPU — zero GPU overhead

---

## 7. TCO Analysis Methodology

### 7.1 Comparison Model

| Deployment | Components |
|---|---|
| **On-prem Intel** | Xeon 6 + 8x B60 + vLLM + Qwen3 (hardware amortized over 3 years) |
| **Cloud API baseline** | OpenAI gpt-4.1 / gpt-4.1-mini (pay-per-token) |

### 7.2 On-Prem Cost Parameters

| Parameter | Value | Source |
|---|---|---|
| Hardware cost | ~$10,000 | Intel MSRP range |
| GPU TDP (8x B60) | 1600W total | 200W × 8 |
| CPU TDP | 350W | Intel spec |
| Platform overhead | ~150W | Estimate |
| PUE | 1.4 | Small server room |
| Electricity rate | ~$0.14/kWh | US commercial avg |
| IT admin overhead | ~$5,000/year | ~10% sysadmin FTE |
| Amortization | 3 years | Standard lifecycle |

### 7.3 Methodology

1. Measure actual token usage per deep research report from agent traces
2. Compute on-prem cost = amortized hardware + power + IT overhead
3. Compute cloud cost = tokens × API pricing + search costs
4. Express as cost/report and cost/1M tokens
5. Identify break-even usage range

---

## 8. Lessons Learned

### 8.1 Patching open_deep_research

- **`configurable_fields` is the key**: LangChain's `init_chat_model(configurable_fields=(...))` creates a lazily-bound model. Fields not listed in the tuple are silently dropped from `.with_config()`. Adding `"base_url"` to the tuple was the entire unlock.
- **Don't use `get_model_for_role()`**: The original plan proposed replacing all `init_chat_model` calls with a custom factory function. This would have required rewriting the graph node logic. Instead, we extended the existing `configurable_model` pattern — minimal patch, zero behavioral changes.
- **`from_runnable_config()` auto-reads env vars**: No custom env loading needed. Just add a field to `Configuration` and set the corresponding uppercased env var.

### 8.2 vLLM on Intel XPU

- **`--tool-call-parser hermes`** is mandatory for Qwen3 tool calling via vLLM. The `--enable-auto-tool-choice` flag alone is not sufficient.
- **`--block-size 64`** is required for XPU (default 16 causes errors on Intel GPUs).
- **Health checks**: vLLM can take 2-5 minutes to load models. Docker healthcheck with `/v1/models` endpoint + retries is essential for compose orchestration.
- **`ONEAPI_DEVICE_SELECTOR`**: Controls which GPUs a vLLM instance uses. Format: `level_zero:0,1,2,3`.

### 8.3 LangGraph Integration

- **`langgraph.json`**: Must point to `./src/open_deep_research/deep_researcher.py:deep_researcher` with env at `./.env`.
- **LangGraph Studio** (`uvx langgraph dev`): Runs on port 2024, reads `langgraph.json`, hot-reloads on code changes.
- **`ALLOW_CLARIFICATION=false`**: Strongly recommended for demo — the clarification loop adds latency and can confuse the agent with local models.

### 8.4 API Key Handling

- vLLM doesn't validate API keys, but `langchain` requires a non-None value. Setting `"not-needed"` as fallback in `get_api_key_for_model()` solved silent failures where the model init would succeed but calls would fail.

---

## 9. SLA Targets

| Metric | Target | How |
|---|---|---|
| **TTFT** | < 2s (research), < 500ms (summary) | GPU TP=4; CPU SLM fast startup |
| **TPOT** | < 100ms | B60 benchmark target for Qwen3-8B |
| **End-to-end report** | < 5 minutes | Streaming output visible to user |
| **Concurrent users** | 5-10 | vLLM batching + 8 GPU headroom |

---

## 10. Risk Mitigation

| Risk | Likelihood | Mitigation |
|---|---|---|
| Qwen3-8B tool calling failures | Medium | `--tool-call-parser hermes`, `max_structured_output_retries=3`. Fallback: Qwen3-14B (FP8) or MoE on :8002 |
| vLLM XPU driver instability | Low-Medium | Pin `intel/vllm:0.10.2-xpu`. Use validated OS + KMD combo |
| SLM quality insufficient | Low | Test Qwen3-4B first; upgrade to Qwen3-8B on CPU if needed |
| PCIe bandwidth bottleneck | Low | TP=4 per model (not TP=8) avoids cross-slot communication |
| Upstream open_deep_research breaks patch | Medium | Tracked patch file. Pin to known commit if needed |

---

## 11. Phased Roadmap

| Phase | Status | Description |
|---|---|---|
| **A** | ✅ Done | vLLM serving: GPU (Qwen3-8B) + CPU (Qwen3-4B), docker-compose orchestration |
| **B** | ✅ Done | Agent integration: patched open_deep_research for per-role base_url, validated graph compiles |
| **C** | 🔧 Prepared | Semantic router: `routing-config.yaml` ready, docker-compose section commented out |
| **D** | ❌ TODO | Demo polish: Grafana metrics dashboard, A/B benchmark results, TCO numbers |

---

## 12. Key Demo Talking Points

1. **"Same quality, fraction of the cost"**: 8x Arc Pro B60 (~$4K in GPUs) delivers 192GB VRAM. NVIDIA equivalent (4x L40S) costs $28K+ in GPUs alone.

2. **"The CPU is earning its keep"**: Xeon 6 serves 60-70% of all inference calls via the SLM — a "free" second model tier. AMX acceleration delivers up to 1.4x higher vLLM throughput vs AMD EPYC 9755.

3. **"Intelligent routing, not brute force"**: Semantic router cuts GPU token consumption by ~48% by routing simple tasks to CPU SLM.

4. **"Zero API bills, zero data leakage"**: After one-time hardware investment, marginal cost per report approaches zero. No data leaves the building.

5. **"All open source, production-validated"**: vLLM, LangGraph, Qwen3, Semantic Router — all open-source with MLPerf submissions. No vendor lock-in.

---

## 13. Validation Checklist

- [x] `curl localhost:8000/v1/models` returns Qwen3-8B
- [x] `curl localhost:8001/v1/models` returns Qwen3-4B
- [ ] Both servers return valid completions with `tool_calls`
- [x] `open_deep_research` graph compiles (5 nodes)
- [x] Configuration env vars load correctly via `from_runnable_config()`
- [x] `init_chat_model` with `base_url` configurable field works
- [ ] End-to-end deep research report generated with local models
- [ ] LangSmith trace shows calls split between :8000 and :8001
- [ ] Router on :8888 correctly routes lightweight vs heavy tasks (Phase C)
- [ ] Grafana dashboard shows GPU vs CPU request distribution (Phase D)
