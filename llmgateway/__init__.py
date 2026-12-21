"""llmgateway: routing, caching, cost tracking for LLM apps (mock providers)."""
from .cache import ResponseCache, normalize
from .cost import CostTracker
from .gateway import (
    AllProvidersFailedError,
    BudgetRejectedError,
    Gateway,
    GatewayError,
    RateLimitedError,
    RequestRecord,
)
from .providers import MockProvider, ProviderRegistry, count_tokens, default_providers
from .rate_limiter import TokenBucket
from .router import NoEligibleProviderError, Router

__version__ = "0.1.0"

__all__ = [
    "AllProvidersFailedError",
    "BudgetRejectedError",
    "CostTracker",
    "Gateway",
    "GatewayError",
    "MockProvider",
    "NoEligibleProviderError",
    "ProviderRegistry",
    "RateLimitedError",
    "RequestRecord",
    "ResponseCache",
    "Router",
    "TokenBucket",
    "count_tokens",
    "default_providers",
    "normalize",
]
