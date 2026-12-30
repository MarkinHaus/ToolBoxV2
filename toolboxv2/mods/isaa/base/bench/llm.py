"""Modellnamen vor dem Lauf pruefen, mit den Anbietern des `CompletionRouter`. Kein litellm."""
from __future__ import annotations

import tempfile
from pathlib import Path

from toolboxv2.mods.isaa.base.llm_router import CompletionRouter
from toolboxv2.mods.isaa.base.llm_router.adapters.setup import setup_default_adapters
from toolboxv2.mods.isaa.base.llm_router.types import ProviderError
from toolboxv2.tb_core.lang import T


class UnknownModel(ValueError):
    pass


def split_models(text: str) -> tuple[str, str]:
    """`fast` oder `fast,complex` -> (Fast, Complex). Ohne Angabe ist Complex dasselbe Modell."""
    parts = [p.strip() for p in text.split(",")]
    if not all(parts) or len(parts) > 2:
        raise ValueError(T("{0}: erwartet wird ein Modell oder zwei mit Komma, fast,complex", text))
    return parts[0], parts[-1]


def join_models(fast: str, complex_: str = "") -> str:
    return f"{fast},{complex_}" if complex_ and complex_ != fast else fast


def make_router() -> CompletionRouter:
    """Nur zum Nachsehen, welche Anbieter es gibt. Gemessen wird ueber den Agenten."""
    from toolboxv2.mods.isaa.base.IntelligentRateLimiter.intelligent_rate_limiter import IntelligentRateLimiter
    # Eigener, nie geschriebener Pfad: die gelernten Limits des Nutzers bleiben unberuehrt.
    limiter = IntelligentRateLimiter(
        config_path=Path(tempfile.gettempdir()) / "isaa_bench_no_limits.json", persist_learned_limits=False,
        enable_model_fallback=False, use_default_fallback_chains=False)
    router = CompletionRouter(rate_limiter=limiter, strict_mode=True)
    setup_default_adapters(router)
    return router


def known_providers() -> list[str]:
    return sorted(make_router()._adapters)


def check_model(model: str) -> None:
    """Klare Meldung vor dem Lauf statt gleicher Fehler darin."""
    try:
        make_router().resolve(model)
    except ProviderError:
        raise UnknownModel(T("Modell {0}: kein Anbieter im Router. Bekannt sind: {1}. Ein Anbieter erscheint, sobald "
                             "sein API-Schlüssel gesetzt ist.", model, ", ".join(known_providers()))) from None
