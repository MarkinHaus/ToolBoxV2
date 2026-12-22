"""Einziger Weg des Bench zu einem Modell: der `CompletionRouter`. Kein litellm, kein stiller Modellwechsel."""
from __future__ import annotations

import tempfile
from pathlib import Path

from toolboxv2.mods.isaa.base.llm_router import CompletionRouter
from toolboxv2.mods.isaa.base.llm_router.adapters.setup import setup_default_adapters
from toolboxv2.mods.isaa.base.llm_router.types import CompletionResult, ProviderError


class UnknownModel(ValueError):
    pass


def _router() -> CompletionRouter:
    from toolboxv2.mods.isaa.base.IntelligentRateLimiter.intelligent_rate_limiter import IntelligentRateLimiter
    # Der Limiter wiederholt 429/5xx, damit eine Lastspitze das Modell keine Punkte kostet.
    # Eigener, nie geschriebener Pfad: die gelernten Limits des Nutzers bleiben unberuehrt.
    limiter = IntelligentRateLimiter(
        config_path=Path(tempfile.gettempdir()) / "isaa_bench_no_limits.json", persist_learned_limits=False,
        enable_model_fallback=False, use_default_fallback_chains=False)
    router = CompletionRouter(rate_limiter=limiter, strict_mode=True)
    setup_default_adapters(router)
    return router


def known_providers() -> list[str]:
    return sorted(_router()._adapters)


def check_model(model: str) -> None:
    """Klare Meldung vor dem Lauf statt 26 gleicher Fehler darin."""
    try:
        _router().resolve(model)
    except ProviderError:
        raise UnknownModel(
            f"Modell '{model}': kein Anbieter im Router. Bekannt sind: {', '.join(known_providers())}. "
            "Ein Anbieter erscheint, sobald sein API-Schluessel gesetzt ist.") from None


async def complete(model: str, prompt: str, **kw) -> CompletionResult:
    from toolboxv2.mods.isaa.base.Agent.flow_agent import parse_media_from_query
    text, media = parse_media_from_query(prompt)
    content = [{"type": "text", "text": text}, *media] if media else prompt
    return await _router().complete(model, [{"role": "user", "content": content}], cache=False, **kw)


def reported_cost(result: CompletionResult) -> float | None:
    """Kosten nur, wenn der Anbieter sie nennt (z.B. OpenRouter)."""
    cost = ((result.raw or {}).get("usage") or {}).get("cost")
    return float(cost) if isinstance(cost, (int, float)) else None
