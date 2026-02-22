# Intel Hybrid Deep Research Demo

Production-grade deep research assistant running on Intel Xeon 6 + Arc Pro B60, using a 2-tier hybrid CPU/GPU inference architecture with [open_deep_research](https://github.com/langchain-ai/open_deep_research) + vLLM + Qwen3.

## Quick Start

```bash
# 1. Edit .env (set TAVILY_API_KEY at minimum)
vi .env

# 2. Launch everything (vLLM servers + LangGraph Studio)
bash scripts/start-demo.sh

# 3. Open http://127.0.0.1:2024 and submit a research query
```

See [docs/SETUP.md](docs/SETUP.md) for detailed setup instructions.

## Architecture

| Component | Model | Compute | Port |
|---|---|---|---|
| Research & Report Writing | Qwen3-8B | 4x Arc Pro B60 (TP=4) | :8000 |
| Summarization & Compression | Qwen3-4B | Xeon 6 CPU (AMX) | :8001 |

## Project Structure

```
├── docker-compose.yml         # 2-tier vLLM servers (GPU + CPU)
├── .env                       # Configuration (models, ports, API keys)
├── langgraph.json             # LangGraph agent entrypoint
├── pyproject.toml             # Python dependencies
├── routing-config.yaml        # Semantic router config (Phase C)
├── src/
│   └── open_deep_research/    # Patched LangGraph deep research agent
│       ├── configuration.py   # Model config with per-role base_url
│       ├── deep_researcher.py # Main graph (clarify → research → report)
│       ├── prompts.py         # Agent prompts
│       ├── state.py           # State schemas
│       └── utils.py           # Tools, search, summarization
├── scripts/
│   ├── start-demo.sh          # One-command launcher
│   ├── validate-endpoints.sh  # Health-check vLLM endpoints
│   └── benchmark-ab.py        # A/B performance comparison
├── docs/
│   ├── SETUP.md               # Detailed setup guide
│   └── DEMO_SCRIPT.md         # Live demo talk track
├── patches/                   # Reproducible git patch vs upstream
└── tests/                     # Evaluation scripts
```

## Key Modifications to open_deep_research

- Added `base_url` support per model role (summarization, research, compression, final report)
- Each role can target different vLLM endpoints (GPU vs CPU)
- `get_api_key_for_model` returns placeholder key for local vLLM endpoints
- All configuration via environment variables — no code changes for different model configs

## License

MIT (inherits from open_deep_research)
