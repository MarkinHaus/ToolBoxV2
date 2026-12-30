"""Modellnamen vor dem Lauf pruefen, mit den Anbietern des `CompletionRouter`. Kein litellm."""
from __future__ import annotations

import re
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


def runs_here(models: str) -> bool:
    """Rechnet eines davon auf einem einzelnen Rechner des Nutzers? Dort warten gleichzeitige Anfragen aufeinander,
    ohne dass es jemand meldet, und das Zeitlimit laeuft. `ollama/...:cloud` reicht Ollama nur weiter."""
    return any(m.split("/")[0] in ("ollama", "strata", "needle") and not re.search(r"[:-]cloud$", m)
               for m in split_models(models))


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
