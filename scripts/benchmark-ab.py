#!/usr/bin/env python3
"""
benchmark-ab.py — A/B comparison: GPU-only vs Hybrid routing

Usage:
    python scripts/benchmark-ab.py [--query "your question"]

Requires both vLLM endpoints (:8000, :8001) to be running.
If the semantic router (:8888) is available, it tests hybrid routing too.
"""

import argparse
import json
import time
import sys
from dataclasses import dataclass

try:
    import requests
except ImportError:
    print("Install requests:  pip install requests")
    sys.exit(1)


DEFAULT_QUERY = "Compare the top 3 open-source frameworks for building AI agents in 2025"

GPU_URL = "http://localhost:8000/v1"
CPU_URL = "http://localhost:8001/v1"
ROUTER_URL = "http://localhost:8888/v1"


@dataclass
class BenchmarkResult:
    label: str
    ttft_ms: float
    total_time_s: float
    output_tokens: int
    tpot_ms: float  # time per output token


def chat_completion(base_url: str, model: str, prompt: str, max_tokens: int = 256) -> BenchmarkResult:
    """Run a single chat completion and measure timing."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }

    start = time.perf_counter()
    first_token_time = None
    output_tokens = 0

    with requests.post(
        f"{base_url}/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8")
            if text.startswith("data: ") and text != "data: [DONE]":
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                try:
                    chunk = json.loads(text[6:])
                    delta = chunk["choices"][0].get("delta", {})
                    if delta.get("content"):
                        output_tokens += 1  # approximate: 1 chunk ≈ 1 token
                except (json.JSONDecodeError, KeyError, IndexError):
                    pass

    end = time.perf_counter()
    total = end - start
    ttft = (first_token_time - start) * 1000 if first_token_time else 0
    tpot = ((end - first_token_time) / max(output_tokens - 1, 1)) * 1000 if first_token_time and output_tokens > 1 else 0

    return BenchmarkResult(
        label="",
        ttft_ms=ttft,
        total_time_s=total,
        output_tokens=output_tokens,
        tpot_ms=tpot,
    )


def check_endpoint(url: str) -> str | None:
    """Check if endpoint is reachable and return the model ID."""
    try:
        resp = requests.get(f"{url}/models", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return data["data"][0]["id"]
    except Exception:
        return None


def run_benchmark(query: str):
    print("═" * 60)
    print(" Intel Hybrid Deep Research — A/B Benchmark")
    print("═" * 60)
    print(f"\nQuery: {query}\n")

    # Check endpoints
    gpu_model = check_endpoint(GPU_URL)
    cpu_model = check_endpoint(CPU_URL)
    router_model = check_endpoint(ROUTER_URL)

    if not gpu_model:
        print(f"ERROR: GPU endpoint ({GPU_URL}) not reachable")
        sys.exit(1)

    results = []

    # Test 1: GPU-only (simulates all-traffic-to-LLM baseline)
    print(f"[1] GPU-only ({gpu_model})...")
    r = chat_completion(GPU_URL, gpu_model, query)
    r.label = f"GPU ({gpu_model})"
    results.append(r)
    print(f"    TTFT={r.ttft_ms:.0f}ms  TPOT={r.tpot_ms:.1f}ms  tokens={r.output_tokens}  total={r.total_time_s:.1f}s")

    # Test 2: CPU-only (summarization-class workload)
    if cpu_model:
        print(f"\n[2] CPU-only ({cpu_model})...")
        r = chat_completion(CPU_URL, cpu_model, f"Summarize briefly: {query}")
        r.label = f"CPU ({cpu_model})"
        results.append(r)
        print(f"    TTFT={r.ttft_ms:.0f}ms  TPOT={r.tpot_ms:.1f}ms  tokens={r.output_tokens}  total={r.total_time_s:.1f}s")
    else:
        print(f"\n[2] CPU endpoint ({CPU_URL}) not available — skipping")

    # Test 3: Semantic router (if available)
    if router_model:
        print(f"\n[3] Router ({router_model})...")
        r = chat_completion(ROUTER_URL, router_model, query)
        r.label = f"Router ({router_model})"
        results.append(r)
        print(f"    TTFT={r.ttft_ms:.0f}ms  TPOT={r.tpot_ms:.1f}ms  tokens={r.output_tokens}  total={r.total_time_s:.1f}s")
    else:
        print(f"\n[3] Router ({ROUTER_URL}) not available — skipping (Phase C)")

    # Summary
    print("\n" + "═" * 60)
    print(f" {'Endpoint':<30} {'TTFT':>8} {'TPOT':>8} {'Tokens':>7} {'Total':>7}")
    print("─" * 60)
    for r in results:
        print(f" {r.label:<30} {r.ttft_ms:>6.0f}ms {r.tpot_ms:>6.1f}ms {r.output_tokens:>7} {r.total_time_s:>5.1f}s")
    print("═" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A/B benchmark for Intel Hybrid Deep Research")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Query to benchmark")
    args = parser.parse_args()
    run_benchmark(args.query)
