"""Loading the gateway provider, and the one claim that needs checking.

The plan promises the redirect is **config only**. This module exists to hold
that promise to account: it loads the TOML, builds TinyHarness's own
`Provider` from it, and lets a test assert that the identity headers and the
pinned sampling actually reach a request. A provider table that looks right
and sends nothing is the failure this guards against.

It deliberately does not call `tinyharness.config.load_config`. That function
also resolves credentials, which means reading the user's `~/.tinyharness`
files; this lab needs no key and has no business opening them.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from tinyharness.llm.providers import Provider

CONFIG = Path(__file__).with_name("providers.toml")

#: The provider each kind of traffic uses. The optimizer is `batch` so that its
#: own benchmarking load is shed before the interactive load it measures.
INTERACTIVE = "gateway"
BATCH = "gateway_batch"

#: Sampling that must be identical on both providers, or the two tenants are
#: not running the same model configuration and no comparison between them
#: means anything.
PINNED_SAMPLING = ("temperature", "top_p", "seed")


class ProviderError(ValueError):
    """A provider table that cannot be used as the plan describes."""


def read_tables(path: Path | None = None) -> dict[str, dict[str, Any]]:
    raw = tomllib.loads((path or CONFIG).read_text(encoding="utf-8"))
    tables = raw.get("providers") or {}
    if not tables:
        raise ProviderError("no [providers.*] tables in the config")
    return tables


def load_providers(path: Path | None = None) -> dict[str, Provider]:
    """Build TinyHarness `Provider` objects. Validation is TinyHarness's own."""
    out: dict[str, Provider] = {}
    for name, table in read_tables(path).items():
        out[name] = Provider(name=name, **table)
    return out


def check(path: Path | None = None) -> dict[str, Provider]:
    """Load, and refuse a configuration that would silently measure nothing.

    Each refusal corresponds to something the plan depends on:

    * no `send_ids` - the agent-level and request-level traces cannot be joined
    * no pinned sampling - the run is not reproducible, seed included
    * both providers claiming one tenant - the per-tenant bucket is pointless
    * an `api_key_env` - the lab goes looking for a secret it does not have
    """
    providers = load_providers(path)
    for name in (INTERACTIVE, BATCH):
        if name not in providers:
            raise ProviderError(f"[providers.{name}] is missing")
    tenants = set()
    for name, p in providers.items():
        if not p.send_ids:
            raise ProviderError(f"{name}: send_ids must be true, or no call can be joined")
        if p.api_key_env:
            raise ProviderError(f"{name}: api_key_env must be empty; the gateway needs no key")
        missing = [k for k in PINNED_SAMPLING if k not in p.extra_body]
        if missing:
            raise ProviderError(f"{name}: sampling is not pinned; missing {', '.join(missing)}")
        tenant = p.extra_body.get("tenant")
        if not tenant:
            raise ProviderError(f"{name}: no tenant in extra_body")
        tenants.add(tenant)
    if len(tenants) < 2:
        raise ProviderError(
            "both providers claim one tenant, so the per-tenant bucket cannot "
            "shed the optimizer before the interactive traffic it measures"
        )
    sampling = [
        {k: p.extra_body.get(k) for k in PINNED_SAMPLING} for p in providers.values()
    ]
    if any(s != sampling[0] for s in sampling):
        raise ProviderError("the providers pin different sampling; no comparison is valid")
    return providers
