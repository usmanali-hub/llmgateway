"""Command-line interface: providers, complete, benchmark."""
from __future__ import annotations

import argparse
import json
import sys

from .gateway import Gateway, GatewayError
from .providers import default_providers


def _cmd_providers(_args: argparse.Namespace) -> int:
    rows = [
        {
            "name": p.name,
            "cost_per_1k_tokens_usd": p.cost_per_1k_tokens,
            "quality": p.quality,
            "base_latency_ms": p.base_latency_ms,
            "latency_jitter_ms": p.latency_jitter_ms,
            "failure_rate": p.failure_rate,
        }
        for p in default_providers()
    ]
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_complete(args: argparse.Namespace) -> int:
    gateway = Gateway(budget_usd=args.budget, budget_mode=args.budget_mode)
    try:
        record = gateway.complete(args.prompt, quality_floor=args.quality_floor)
    except GatewayError as exc:
        print(json.dumps({"error": str(exc), "record": exc.record.to_dict()}, indent=2))
        return 1
    print(json.dumps(record.to_dict(), indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    # Import here so `llmgateway complete` stays light.
    sys.path.insert(0, "benchmarks")
    try:
        from benchmark import run_benchmark  # type: ignore[import-not-found]
    except ImportError:
        print("benchmark script not found; run: python3 benchmarks/benchmark.py", file=sys.stderr)
        return 2
    results = run_benchmark(requests=args.requests, seed=args.seed)
    print(json.dumps(results, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmgateway", description="Routing, caching, cost tracking for LLM apps (mock providers, no network).")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("providers", help="list mock providers as JSON")

    p_complete = sub.add_parser("complete", help="run one prompt through the gateway")
    p_complete.add_argument("prompt")
    p_complete.add_argument("--quality-floor", type=float, default=0.0)
    p_complete.add_argument("--budget", type=float, default=None, help="budget cap in USD")
    p_complete.add_argument("--budget-mode", choices=["reject", "downgrade"], default="reject")

    p_bench = sub.add_parser("benchmark", help="run the gateway-vs-baseline benchmark")
    p_bench.add_argument("--requests", type=int, default=500)
    p_bench.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args(argv)
    if args.command == "providers":
        return _cmd_providers(args)
    if args.command == "complete":
        return _cmd_complete(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
