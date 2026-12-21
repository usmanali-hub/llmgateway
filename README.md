# llmgateway

Routing, caching, cost tracking for LLM apps — a stdlib-only Python gateway with deterministic mock providers (no network, no API keys).

Every provider in this repo is a mock. Quality scores are constants, token counts use whitespace tokenization, latencies are simulated from provider profiles, and failures come from a seeded RNG. The point is the gateway machinery — routing, fallback, caching, budgets, rate limits, and per-request accounting — exercised end to end with reproducible numbers, not a claim about any real model.

## Results

Benchmark workload: 500 requests drawn from a pool of 80 unique prompts (`random.Random(1234)`), every 5th request uppercased and padded with extra whitespace to exercise the normalized cache tier. Gateway quality floor 0.80, so `mock-mini` (quality 0.72) is ineligible and `mock-standard` is the cheapest eligible provider. Baseline: always `mock-premium` (the most expensive provider), cache disabled, no routing. Same workload for both arms. Latencies are simulated provider latencies, not measured network latency. Full output in `benchmarks/results.json`.

| Metric | Gateway (routing + cache) | Baseline (mock-premium, no cache) |
|---|---:|---:|
| Total cost (USD) | 0.017216 | 0.408120 |
| Total billable tokens | 2,152 | 13,604 |
| Mean latency, ms (simulated) | 9.567 | 107.310 |
| p95 latency, ms (simulated) | 58.45 | 122.50 |
| Cache hit rate | 0.84 (280 exact, 140 normalized, 80 misses) | 0.00 |
| Failure rate | 0.0 (500/500 succeeded) | 0.0 (500/500 succeeded) |
| Provider attempts | 80 | 501 |
| Retries | 0 | 1 |

Cost saved vs baseline: $0.390904 (95.78%). That headline depends on the workload's repeat rate: 420 of 500 requests were cache hits. The benchmark also runs a sensitivity arm with 500 unique prompts and zero repeats, where the cache cannot help and only routing differs: gateway $0.126696 vs baseline $0.468780 (72.97% saved), mean simulated latency 54.881 ms vs 107.852 ms, p95 63.57 ms vs 123.65 ms, attempts 504 vs 501 (retries 4 vs 1). If a quality floor forced `mock-premium` for every request, the routing saving would be zero and only cache hits would save money.

Failure rate is 0.0 in both arms on this seed: the gateway made only 80 provider calls (the rest were cache hits) and none of the seeded draws failed, while the baseline's single seeded failure was recovered by its one retry. The failure machinery itself is covered by tests with forced failures, not by this benchmark sample.

## Mock providers

| Provider | Cost per 1k tokens (USD) | Quality | Base latency (ms) | Jitter (ms) | Seeded failure rate |
|---|---:|---:|---:|---:|---:|
| mock-mini | 0.002 | 0.72 | 20 | 10 | 0.02 |
| mock-standard | 0.008 | 0.88 | 45 | 20 | 0.01 |
| mock-premium | 0.030 | 0.97 | 90 | 35 | 0.005 |

Output length (8–31 tokens) and latency jitter are deterministic hashes of the prompt. Tests can force failures with `fail_next_n` / `always_fail`.

## What it does

- **Router** — ranks providers cheapest-first among those meeting a per-request quality floor (latency breaks ties). On failure it retries the same provider (`retries_per_provider`, default 1), then falls back to the next provider, bounded by `max_providers_to_try` (default 3).
- **Cache** — exact-match tier plus a normalized tier (casefold, whitespace collapsed). Entries carry the producing provider's quality and only serve requests whose floor that quality meets. TTL (default 300 s) and LRU eviction (default 1,000 entries), with hit/miss/expiration/eviction stats.
- **Cost tracker** — per-request and aggregate token/cost accounting, per-provider totals, and a budget cap. `budget_mode="reject"` refuses a request whose cheapest eligible provider would exceed the remaining budget; `budget_mode="downgrade"` falls back to a cheaper provider below the quality floor and marks the record `downgraded`.
- **Rate limiter** — token bucket per provider (capacity, refill per second). A limited provider is skipped for the next eligible one; if all are limited the request fails with the record attached.
- **Structured record** — every request returns a `RequestRecord`: provider, cache hit/type, input/output/total tokens, cost, simulated latency, attempts, retries, quality floor, provider quality, downgrade flag, rate-limited providers. Failed requests raise a `GatewayError` carrying the record, and the record is kept in `gateway.records`.

## Failure modes

Named plainly, in rough order of how much they limit real-world use:

1. **Mock providers only.** No real model is called. Quality scores are invented constants, so routing optimizes against those constants, not measured answer quality. Token counting is whitespace-based, not a real tokenizer, so cost figures are illustrative arithmetic, not billing predictions.
2. **Simulated latency.** Provider latency is base + deterministic jitter; a cache hit is a fixed simulated 1 ms. Nothing here measures network or model latency. Benchmark wall time (~0.005 s per arm) is reported in `results.json` but is machine-dependent and not the latency claim.
3. **Cache is lexical, not semantic.** Normalization covers case and whitespace only. The same question worded differently misses. A normalized hit also returns a response generated for a differently-cased prompt, which matters if casing carries meaning. The cache key has no notion of system prompt, temperature, or other request parameters because the mock API has none.
4. **Budget pre-check relies on the mock's exact estimate.** The mock's estimated output length equals its actual output length, so the pre-check is exact here. A real provider's output length is unknown before the call; the gateway's post-call guard would then raise after the provider had already billed, and it discards that response rather than charging the tracker — a real deployment would need reservation/reconciliation accounting instead.
5. **Downgrade mode trades quality for budget.** It knowingly serves a below-floor provider; the only signal is `record.downgraded`. Callers that ignore the flag get silently lower-quality answers.
6. **Rate limiting is skip, not queue.** A limited provider is skipped immediately; there is no waiting, backoff, or jitter delay between retries, and no circuit breaker — a failing provider is tried again fresh on the next request. One bucket token is consumed per provider visit, not per retry attempt on that provider.
7. **In-memory, single-process state.** Cache, cost totals, and rate-limiter buckets live in process memory and reset on restart. The code is not thread-safe and shares nothing across processes.
8. **Benchmark savings are workload-dependent.** The 95.78% figure needs an 84% cache hit rate. With zero repeats the saving is the 72.97% routing-only figure above, and with a premium-only quality floor plus zero repeats it would be 0%.

## Design decisions

- **Stdlib only, Python 3.12.** No dependencies to install for the library; pytest is the only dev dependency.
- **Deterministic mocks.** Seeded RNG failures and hash-derived output length/latency make tests and benchmarks reproducible run to run (benchmark numbers above are identical across reruns; only wall time varies).
- **Quality-aware cache.** A cached answer records its provider's quality and never serves a request with a higher floor — the cheap answer cannot silently satisfy a premium request.
- **Injectable clock.** Cache TTL and token-bucket refill take a clock callable, so TTL/refill tests run on a fake clock with no sleeping.
- **Failures carry records.** Every failure path raises with the structured record attached, so accounting covers failed requests too, not just successes.
- **Explicit budget mode.** Reject vs downgrade is a constructor choice, not a heuristic, and downgrades are flagged on the record.

## How to run

From the repo root, Python 3.12:

```bash
python3 -m llmgateway providers
python3 -m llmgateway complete "explain gravity simply" --quality-floor 0.8
python3 -m llmgateway complete "explain gravity simply" --budget 0.000001   # budget rejection, exit code 1
python3 benchmarks/benchmark.py        # prints the table above, writes benchmarks/results.json
python3 -m pip install pytest          # only test dependency
python3 -m pytest                      # 43 tests
```

Library use:

```python
from llmgateway import Gateway

gateway = Gateway(budget_usd=0.05, budget_mode="downgrade")
record = gateway.complete("explain gravity simply", quality_floor=0.8)
print(record.provider, record.cost_usd, record.cache_hit)
print(gateway.stats())
```

## Layout

- `llmgateway/providers.py` — mock providers, registry, token counting
- `llmgateway/router.py` — quality-floor ranking
- `llmgateway/cache.py` — exact + normalized cache, TTL, LRU
- `llmgateway/cost.py` — cost accounting and budget
- `llmgateway/rate_limiter.py` — token bucket
- `llmgateway/gateway.py` — orchestration and `RequestRecord`
- `llmgateway/cli.py` — `providers` / `complete` / `benchmark` commands
- `benchmarks/benchmark.py` — gateway vs baseline benchmark (+ unique-prompt sensitivity)
- `tests/` — pytest suite: routing, fallback, cache TTL/hits, cost math, budget modes, rate limiter, CLI

## License

MIT. See `LICENSE`.
