# Intel Hybrid Deep Research — Demo Script

## Talk Track (15 minutes)

### Opening (2 min)

> "Today I'm going to show you a fully on-prem deep research assistant running entirely on Intel hardware — no cloud APIs, no data leaving the building, and no per-token billing.
>
> The system uses an 8x Intel Arc Pro B60 workstation with a Xeon 6 CPU, running open-source Qwen3 models via vLLM. The key innovation: **we split inference across CPU and GPU intelligently**, so the CPU handles 60-70% of cheap tasks while the GPUs focus on complex reasoning."

### Architecture Walkthrough (3 min)

Show the architecture diagram (from SETUP.md) and explain:

1. **GPU tier (Qwen3-8B on Arc Pro B60)**
   - Handles research reasoning, tool calling, report writing
   - 4 GPUs in tensor-parallel = ~32K context window
   - BF16 precision, ~100ms time-per-output-token target

2. **CPU tier (Qwen3-4B on Xeon 6)**
   - Handles summarization, search result extraction, compression
   - Leverages AMX acceleration for fast inference
   - Frees GPU capacity for complex tasks

3. **LangGraph agent**
   - Open-source deep research agent from LangChain
   - Plans → researches (parallel sub-agents) → compresses → writes report
   - Each role is mapped to the optimal compute tier

### Live Demo (7 min)

#### Step 1: Show Endpoints Are Live

```bash
bash scripts/validate-endpoints.sh
```

Point out: "Two separate vLLM servers — one on GPU, one on CPU — both serving OpenAI-compatible APIs."

#### Step 2: Submit a Research Query

Open LangGraph Studio at `http://127.0.0.1:2024`

Suggested queries (pick one):
- "Compare the top 3 approaches to AI agent memory management in 2025"
- "What are the latest breakthroughs in federated learning for healthcare?"
- "Analyze the trade-offs between MoE and dense models for enterprise deployment"

#### Step 3: Watch the Agent Work

Point out during execution:
- **Research phase**: "Notice the model is calling Tavily search, analyzing results, iterating. This is Qwen3-8B on the GPUs — it needs reasoning capability."
- **Summarization**: "When it summarizes search results, that's Qwen3-4B on the CPU. No GPU needed for extraction tasks."
- **Compression**: "After each research unit, findings are compressed — again on CPU."
- **Report writing**: "The final report goes back to the GPU for long-form generation."

#### Step 4: Show the Output

When the report is generated:
- Highlight report quality
- Show structured sections, citations
- Note: "This quality is from an 8B open-source model, not GPT-4"

#### Step 5: Run Benchmark (optional)

```bash
python scripts/benchmark-ab.py
```

Show TTFT and TPOT numbers for GPU vs CPU.

### Cost Story (3 min)

> "Let's talk cost. This entire workstation — 8 GPUs, 192GB total VRAM — costs about $10,000. The NVIDIA equivalent for 192GB VRAM is 4x L40S at $28,000+ just for the GPUs.
>
> After the hardware investment, every research report costs pennies in electricity. Compare that to OpenAI: a typical deep research report uses ~100K tokens across all model calls. At GPT-4.1 pricing, that's $2-5 per report. At 10 reports per day, you break even on hardware in months, not years.
>
> Plus: zero data leakage, no rate limits, no surprise pricing changes."

### Key Talking Points

| Point | One-Liner |
|---|---|
| **Cost** | 192GB VRAM for $10K vs $28K+ for NVIDIA equivalent |
| **CPU value** | Xeon 6 handles 60-70% of inference calls — not idle |
| **Open source** | vLLM + LangGraph + Qwen3 — no vendor lock-in |
| **Privacy** | No data leaves the building |
| **Marginal cost** | After hardware, each report ≈ $0.01 in electricity |

### Q&A Prep

**Q: Why Qwen3 instead of Llama?**
> Qwen3-8B matches Qwen2.5-14B quality on benchmarks. Native tool calling support. Excellent multilingual. And it fits comfortably on 4 GPUs with 32K context.

**Q: What about quality vs GPT-4?**
> For structured research tasks — search, summarize, report — Qwen3-8B is competitive. The agent architecture (plan → research → verify → write) compensates for the smaller model size. And you can always swap in a larger model.

**Q: How do you handle failures?**
> Built-in retry logic (3 attempts for structured output), token limit detection with progressive truncation, and the agent gracefully degrades if any component fails.

**Q: Can this scale to more users?**
> vLLM handles batching natively. With 4 GPUs in TP=4, you get continuous batching across concurrent requests. For more capacity, add the MoE model on GPUs 4-7.
