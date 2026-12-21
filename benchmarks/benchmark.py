"""Benchmark: gateway (routing + cache) vs naive baseline.

Workload (fixed, seeded): 500 requests drawn from a pool of 80 unique
prompts with ``random.Random(seed).choice``. Every 5th request (index
% 5 == 4) is uppercased and padded with extra whitespace, so the
normalized cache tier is exercised. Gateway quality floor is 0.80, so
mock-mini (quality 0.72) is ineligible and mock-standard is the cheapest
eligible provider. The baseline always uses mock-premium (the most
expensive provider) with the cache disabled and no routing.

Latencies are the providers' simulated latencies (see providers.py),
not measured network latency. Wall-clock time for the whole run is
reported separately and varies by machine.

Run: python3 benchmarks/benchmark.py
Writes benchmarks/results.json and prints a table.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmgateway import Gateway, GatewayError  # noqa: E402
from llmgateway.providers import default_providers  # noqa: E402

TOPICS = [
    "summarize the quarterly report", "translate this paragraph to French",
    "write a haiku about autumn", "explain photosynthesis simply",
    "draft a polite follow-up email", "list three tips for better sleep",
    "describe how vaccines work", "outline a study plan for exams",
    "give a recipe using chickpeas", "explain compound interest",
    "write a product description for a mug", "summarize the plot of a mystery novel",
    "explain the water cycle", "draft meeting notes from bullet points",
    "suggest names for a coffee shop", "explain gravity to a child",
    "write a short bio for a designer", "compare cats and dogs as pets",
    "explain how the internet works", "draft a thank-you note",
]

QUALITY_FLOOR = 0.80


def build_workload(requests: int = 500, seed: int = 1234) -> list[str]:
    pool = [f"{topic} (variant {i})" for i, topic in enumerate(TOPICS * 4)]
    assert len(pool) == 80, len(pool)
    rng = random.Random(seed)
    workload: list[str] = []
    for i in range(requests):
        prompt = rng.choice(pool)
        if i % 5 == 4:
            prompt = "  " + prompt.upper().replace(" ", "   ") + "  "
        workload.append(prompt)
    return workload


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, int(round(pct / 100.0 * len(ordered))))
    return ordered[min(rank, len(ordered)) - 1]


def run_arm(name: str, gateway: Gateway, workload: list[str], quality_floor: float) -> dict:
    latencies: list[float] = []
    successes = 0
    failures = 0
    start = time.perf_counter()
    for prompt in workload:
        try:
            record = gateway.complete(prompt, quality_floor=quality_floor)
            latencies.append(record.latency_ms)
            successes += 1
        except GatewayError as exc:
            failures += 1
            latencies.append(exc.record.latency_ms)
    wall = time.perf_counter() - start
    cache = gateway.cache.stats()
    return {
        "arm": name,
        "requests": len(workload),
        "successes": successes,
        "failures": failures,
        "failure_rate": round(failures / len(workload), 4) if workload else 0.0,
        "total_cost_usd": round(gateway.costs.total_cost_usd, 6),
        "total_tokens": gateway.costs.total_input_tokens + gateway.costs.total_output_tokens,
        "mean_latency_ms_simulated": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "p95_latency_ms_simulated": round(percentile(latencies, 95), 3),
        "cache_hit_rate": round(cache["hit_rate"], 4),
        "cache_hits_exact": cache["hits_exact"],
        "cache_hits_normalized": cache["hits_normalized"],
        "cache_misses": cache["misses"],
        "total_attempts": sum(r.attempts for r in gateway.records),
        "total_retries": sum(r.retries for r in gateway.records),
        "wall_time_s": round(wall, 3),
        "per_provider": gateway.costs.stats()["per_provider"],
    }


def run_benchmark(requests: int = 500, seed: int = 1234) -> dict:
    workload = build_workload(requests=requests, seed=seed)

    gateway = Gateway(providers=default_providers(), cache_enabled=True)
    gateway_result = run_arm("gateway (routing+cache)", gateway, workload, QUALITY_FLOOR)

    premium_only = [p for p in default_providers() if p.name == "mock-premium"]
    baseline = Gateway(providers=premium_only, cache_enabled=False)
    baseline_result = run_arm("baseline (mock-premium, no cache)", baseline, workload, 0.0)

    cost_saved = baseline_result["total_cost_usd"] - gateway_result["total_cost_usd"]
    cost_saved_pct = (
        round(100.0 * cost_saved / baseline_result["total_cost_usd"], 2)
        if baseline_result["total_cost_usd"] else 0.0
    )

    # Sensitivity: 500 unique prompts, zero repeats, so the cache cannot
    # help and only routing (mock-standard vs mock-premium) differs.
    unique_workload = [
        f"unique prompt number {i} about topic {i % 37} with some extra words here"
        for i in range(requests)
    ]
    unique_gateway = Gateway(providers=default_providers(), cache_enabled=True)
    unique_gateway_result = run_arm("gateway (unique prompts)", unique_gateway, unique_workload, QUALITY_FLOOR)
    unique_baseline = Gateway(
        providers=[p for p in default_providers() if p.name == "mock-premium"], cache_enabled=False
    )
    unique_baseline_result = run_arm("baseline (unique prompts)", unique_baseline, unique_workload, 0.0)
    unique_saved_pct = (
        round(
            100.0
            * (unique_baseline_result["total_cost_usd"] - unique_gateway_result["total_cost_usd"])
            / unique_baseline_result["total_cost_usd"],
            2,
        )
        if unique_baseline_result["total_cost_usd"]
        else 0.0
    )
    return {
        "workload": {
            "requests": requests,
            "seed": seed,
            "unique_prompts_in_pool": 80,
            "normalized_variants": "every 5th request uppercased/padded",
            "gateway_quality_floor": QUALITY_FLOOR,
            "latency_note": "simulated provider latency, not measured network latency",
        },
        "gateway": gateway_result,
        "baseline": baseline_result,
        "cost_saved_usd": round(cost_saved, 6),
        "cost_saved_pct": cost_saved_pct,
        "unique_prompt_sensitivity": {
            "note": "500 unique prompts, zero repeats; cache hit rate is 0 by construction, so this isolates routing",
            "gateway": unique_gateway_result,
            "baseline": unique_baseline_result,
            "cost_saved_pct": unique_saved_pct,
        },
    }


def main() -> int:
    results = run_benchmark()
    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    g, b = results["gateway"], results["baseline"]
    print(f"Workload: {results['workload']['requests']} requests, seed {results['workload']['seed']}, "
          f"80-prompt pool, every 5th request a case/whitespace variant")
    print(f"Gateway quality floor: {QUALITY_FLOOR} (mock-mini at 0.72 is ineligible)")
    print()
    print(f"{'metric':<34}{'gateway':>16}{'baseline':>16}")
    print("-" * 66)
    rows = [
        ("total cost (USD)", g["total_cost_usd"], b["total_cost_usd"]),
        ("total billable tokens", g["total_tokens"], b["total_tokens"]),
        ("mean latency ms (simulated)", g["mean_latency_ms_simulated"], b["mean_latency_ms_simulated"]),
        ("p95 latency ms (simulated)", g["p95_latency_ms_simulated"], b["p95_latency_ms_simulated"]),
        ("cache hit rate", g["cache_hit_rate"], b["cache_hit_rate"]),
        ("failure rate", g["failure_rate"], b["failure_rate"]),
        ("successes", g["successes"], b["successes"]),
        ("failures", g["failures"], b["failures"]),
        ("provider attempts", g["total_attempts"], b["total_attempts"]),
        ("retries", g["total_retries"], b["total_retries"]),
    ]
    for label, gv, bv in rows:
        print(f"{label:<34}{gv:>16}{bv:>16}")
    print("-" * 66)
    print(f"cache hits: exact={g['cache_hits_exact']} normalized={g['cache_hits_normalized']} misses={g['cache_misses']}")
    print(f"cost saved vs baseline: ${results['cost_saved_usd']:.6f} ({results['cost_saved_pct']}%)")
    u = results["unique_prompt_sensitivity"]
    print(f"sensitivity (500 unique prompts, no repeats): gateway ${u['gateway']['total_cost_usd']:.6f} "
          f"vs baseline ${u['baseline']['total_cost_usd']:.6f} ({u['cost_saved_pct']}% saved, routing only)")
    print(f"wall time: gateway {g['wall_time_s']}s, baseline {b['wall_time_s']}s (machine-dependent)")
    print(f"results written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
