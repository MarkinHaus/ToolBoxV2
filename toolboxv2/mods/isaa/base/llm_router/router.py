"""CompletionRouter — central entry point for LLM completions."""
from __future__ import annotations

import os
import time
from typing import AsyncIterator

from .types import CompletionResult, StreamChunk, EmbedResult, ProviderError, UsageData
from .adapter import ProviderAdapter
from .budget import BudgetTracker
from .stream_metrics import StreamMetrics


LONGEST_WAIT = 600.0        # Sekunden. Eine laengere Sperre (Tageslimit) wird gemeldet statt abgewartet


class WaitClock:
    """Wie lange wurde insgesamt auf den Anbieter gewartet: Backoff, eigene Grenzen, verlorene Versuche.
    Gleichzeitiges Warten zaehlt einmal, laufendes zaehlt mit."""

    def __init__(self):
        self._total = self._upto = 0.0
        self._open: dict[object, float] = {}

    def begin(self, key, since: float) -> None:
        self._open[key] = since

    def end(self, key) -> None:
        since, now = self._open.pop(key), time.monotonic()
        self._total += max(0.0, now - max(since, self._upto))
        self._upto = now

    @property
    def seconds(self) -> float:
        running = max(0.0, time.monotonic() - max(min(self._open.values()), self._upto)) if self._open else 0.0
        return self._total + running


class CompletionRouter:

    # Fehler des Anbieters (Schluessel, Guthaben, Modell fehlt): Warten hilft nicht, ein Fallback schon.
    # 429 landet hier nur, wenn Warten nicht hilft, siehe classify_error
    PROVIDER_DEAD = {401, 402, 403, 404, 429}

    def __init__(self, session=None, rate_limiter=None, strict_mode: bool = False,
                 max_wait: float | None = None, patience: float = 0.0):
        """max_wait: laenger als so viele Sekunden wird vor einer Wiederholung nicht gewartet.
        patience: so viele Sekunden wird ein Aufruf bei Ausfall und Rate-Limit mindestens weiter versucht, auch wenn
        ISAA_LLM_RETRIES verbraucht ist. Wie oft jemand abgelehnt wird, haengt davon ab, wie viele gleichzeitig fragen."""
        self.patience = patience
        self.rate_patience: float | None = None     # eigene Geduld bei Rate-Limit, sonst patience
        self._clock = WaitClock()
        self._session = session
        self._max_wait = max_wait
        self._rate_limiter = rate_limiter
        self._adapters: dict[str, ProviderAdapter] = {}
        self._api_key_map: dict[str, str] = {}
        self._strict_mode = strict_mode
        self._litellm_fallback: ProviderAdapter | None = None
        self._budget = BudgetTracker()
        self._logger = None

    def _get_logger(self):
        if self._logger is None:
            try:
                from toolboxv2 import get_logger
                self._logger = get_logger()
            except ImportError:
                import logging
                self._logger = logging.getLogger("llm_router")
        return self._logger

    @property
    def session(self):
        """Lazy session resolution."""
        if self._session is None:
            from toolboxv2.utils.system.session import Session
            self._session = Session()
        return self._session.session

    @property
    def waited(self) -> float:
        """Sekunden, die alle Aufrufe bisher auf den Anbieter gewartet haben statt mit ihm zu arbeiten."""
        return self._clock.seconds

    @property
    def budget(self) -> BudgetTracker:
        return self._budget

    def register(self, prefix: str, adapter: ProviderAdapter, env_key_name: str = None):
        self._adapters[prefix] = adapter
        if env_key_name:
            self._api_key_map[prefix] = env_key_name

    def resolve(self, model_string: str) -> tuple[ProviderAdapter, str, str]:
        """Returns (adapter, actual_model, prefix).
        actual_model has the prefix stripped."""
        for prefix, adapter in self._adapters.items():
            if model_string.startswith(prefix + "/"):
                actual_model = model_string[len(prefix) + 1:]
                return adapter, actual_model, prefix
        if self._strict_mode:
            raise ProviderError(
                f"No adapter for model '{model_string}' and strict_mode=True",
                status_code=0, body="", model=model_string,
            )
        return self._get_litellm_fallback(), model_string, ""

    def quick_key(self, prefix: str, api_key: str) -> str:
        if prefix not in self._api_key_map:
            return api_key
        #if api_key:
        #    return api_key
        env_key_name = self._api_key_map[prefix]
        _api_key = os.getenv(env_key_name)
        if _api_key is not None and _api_key != api_key:
            return _api_key
        return api_key

    async def _resolve_fallback(self, used_model: str, error: Exception) -> str | None:
        """Ermittle das aktuelle Fallback-Modell nach einem Provider-Fehler.

        Robust gegen Struktur-Varianten des Rate-Limiters:
        - handle_rate_limit_error() liefert (backoff, fallback_model) direkt
        - fallback: ModelFallbackManager.get_active_model() via .fallback_manager
        """
        if not self._rate_limiter:
            return None
        if len(self._rate_limiter.candidates(used_model)) < 2:
            return None                     # kein Ersatz da: das Modell auch nicht grundlos sperren
        s_err = str(error)
        # 400 = Content-/Request-Fehler (z.B. Bild-Parse 1210): Ein anderes Modell
        # bekommt dasselbe kaputte Payload — Modell-Hopping ist verschwendet.
        if 'HTTP 400' in s_err or '"code":"1210"' in s_err:
            return None
        try:
            res = await self._rate_limiter.handle_rate_limit_error(
                model=used_model, error=error, is_rate_limit="429" in str(error),
            )
            if res:
                fb = res[1] if isinstance(res, tuple) and len(res) >= 2 else None
                if fb and fb.lower() != used_model.lower():
                    return fb
        except Exception:
            pass
        fb_mgr = getattr(self._rate_limiter, "fallback_manager", None)
        if fb_mgr is None:
            return None
        try:
            active, is_fb = await fb_mgr.get_active_model(used_model)
            if is_fb and active and active.lower() != used_model.lower():
                return active
        except Exception:
            pass
        return None

    @staticmethod
    def _max_retries() -> int:
        try:
            return max(0, int(os.getenv("ISAA_LLM_RETRIES", "3")))
        except ValueError:
            return 3

    async def _pick(self, model: str, messages: list, api_key: str, adapter, actual_model: str, prefix: str):
        """Modell und Key fuer den naechsten Versuch vom Rate-Limiter: acquire() wartet einen
        gesetzten Backoff ab und liefert ggf. das aktive Fallback-Modell und einen anderen Key."""
        if not self._rate_limiter:
            return model, api_key, adapter, actual_model
        if (wait := self._rate_limiter.next_free_in(model)) > self._longest():
            raise ProviderError(f"{model}: rate limit of the provider, free again in {wait / 60:.0f} min",
                                status_code=429, body="", model=model, retry_after=wait)
        used_model, limiter_key = await self._rate_limiter.acquire(
            model=model, estimated_input_tokens=sum(len(str(m)) for m in messages) // 4)
        adapter, actual_model, used_prefix = self.resolve(used_model)
        if used_prefix != prefix:                        # anderer Anbieter: nie den Schluessel des ersten
            api_key = self.quick_key(used_prefix, "")
        return used_model, limiter_key or api_key, adapter, actual_model

    def _longest(self) -> float:
        return max(LONGEST_WAIT, self.patience, self.rate_patience or 0.0)

    async def _retry(self, model: str, used_model: str, error: Exception, attempt: int, waited: float) -> float | None:
        """Wiederholen ueber den Rate-Limiter (IRL): Rate-Limit (429) und voruebergehende Fehler
        (Verbindungsabbruch, 5xx) meldet der Router an handle_rate_limit_error(); der IRL zaehlt sie,
        setzt den Backoff (Retry-After aus der Meldung bzw. exponentiell), sperrt ggf. den Key und
        loest den Fallback aus. Das naechste _pick() wartet dann und waehlt neu. PROVIDER_DEAD geht nur
        an ein freies Modell der Fallback-Kette weiter. Andere Fehler (400, Schema) werden nicht wiederholt.
        Jedes Modell der Kette kommt zusaetzlich zu den Wiederholungen einmal dran. Danach zaehlt die Geduld:
        `waited` Sekunden hat dieser Aufruf schon gewartet.
        Rueckgabe: Sekunden bis zum naechsten Versuch, None = aufgeben."""
        if not self._rate_limiter:
            return None
        fallbacks = len(self._rate_limiter.candidates(model)) - 1
        limit = self._max_retries() + fallbacks
        from toolboxv2.mods.isaa.base.IntelligentRateLimiter.intelligent_rate_limiter import classify_error
        kind = classify_error(error)
        dead = kind is None and fallbacks and getattr(error, "status_code", None) in self.PROVIDER_DEAD
        if kind is None and not dead:
            return None
        await self._rate_limiter.handle_rate_limit_error(
            model=used_model, error=error, is_rate_limit=kind == "rate_limit")
        patience = self.rate_patience if kind == "rate_limit" and self.rate_patience is not None else self.patience
        if attempt >= limit and (dead or waited >= patience):
            return None
        wait = self._rate_limiter.next_free_in(model)
        if (dead and wait) or wait > (self._longest() if self._max_wait is None else self._max_wait):
            return None
        self._get_logger().warning(
            f"[llm_router] {used_model}: {kind or 'Anbieterfehler'} ({type(error).__name__}: {str(error)[:200]}) "
            f"- Versuch {attempt + 1}, weiter in {wait:.1f}s")
        return max(wait, 0.5)

    async def complete(self, model: str, messages: list,
                       tools: list | None = None, **kw) -> CompletionResult:
        adapter, actual_model, prefix = self.resolve(model)

        # Prompt-Caching injection
        cache_enabled = kw.pop("cache", True)  # default ON
        cache_ttl = kw.pop("cache_ttl", "5m")
        if cache_enabled:
            from .cache_control import inject_cache_breakpoints
            messages, tools = inject_cache_breakpoints(messages, tools, prefix, cache_ttl)

        # Budget pre-check (estimate input tokens as chars//4)
        est = sum(len(str(m)) for m in messages) // 4
        self._budget.check(model, est)
        base_key = self.quick_key(prefix, kw.pop("api_key", ""))
        attempt, waited, me, since = 0, 0.0, object(), time.monotonic()
        while True:
            self._clock.begin(me, since)
            try:
                used_model, api_key, adapter, actual_model = await self._pick(
                    model, messages, base_key, adapter, actual_model, prefix)
            finally:
                self._clock.end(me)
            since = time.monotonic()
            try:
                result = await adapter.complete(self.session, api_key, actual_model,
                                                messages, tools, **kw)
                break
            except Exception as e:
                if (wait := await self._retry(model, used_model, e, attempt, waited)) is not None:
                    attempt, waited = attempt + 1, waited + wait
                    continue
                if attempt:
                    raise                                # der Rate-Limiter hatte seine Versuche
                fallback_model = await self._resolve_fallback(used_model, e)
                # Fallback-Retry: wenn der Limiter ein anderes aktives Modell liefert,
                # direkt 1x damit wiederholen statt den Task craschen zu lassen.
                if fallback_model and fallback_model.lower() != used_model.lower() and not kw.get("_fallback_retry"):
                    try:
                        return await self.complete(fallback_model, messages, tools=tools,
                                                   _fallback_retry=True,
                                                   **{k: v for k, v in kw.items() if k != "_fallback_retry"})
                    except Exception:
                        pass
                raise
        self._budget.track(model, result.usage)
        if self._rate_limiter:
            self._rate_limiter.report_success(model=used_model, tokens_used=result.usage.total_tokens)
        return result

    async def stream(self, model: str, messages: list,
                     tools: list | None = None,
                     collect_metrics: bool = False, **kw) -> AsyncIterator[StreamChunk]:
        metrics = StreamMetrics() if collect_metrics else kw.pop("metrics", None)
        adapter, actual_model, prefix = self.resolve(model)
        # Prompt-Caching injection
        cache_enabled = kw.pop("cache", True)  # default ON
        cache_ttl = kw.pop("cache_ttl", "5m")
        if cache_enabled:
            from .cache_control import inject_cache_breakpoints
            messages, tools = inject_cache_breakpoints(messages, tools, prefix, cache_ttl)

        est = sum(len(str(m)) for m in messages) // 4
        self._budget.check(model, est)
        base_key = self.quick_key(prefix, kw.pop("api_key", ""))
        attempt, waited, me, since = 0, 0.0, object(), time.monotonic()
        while True:
            self._clock.begin(me, since)
            try:
                used_model, api_key, adapter, actual_model = await self._pick(
                    model, messages, base_key, adapter, actual_model, prefix)
            finally:
                self._clock.end(me)
            since = time.monotonic()
            started = False
            try:
                async for chunk in adapter.stream(self.session, api_key, actual_model,
                                                  messages, tools, metrics=metrics, **kw):
                    # leere Stuecke (Rolle, stilles Denken) hat der Aufrufer nicht als Antwort gesehen
                    started = started or bool(chunk.content or chunk.tool_call_delta or chunk.finish_reason)
                    yield chunk
                    if chunk.usage:
                        self._budget.track(model, chunk.usage)
                break
            except Exception as e:
                # Nur VOR dem ersten Text wiederholen (typisch: tote Keep-Alive-Verbindung, 429);
                # danach hat der Aufrufer schon Teile der Antwort - doppelte Ausgabe waere schlimmer.
                if started:
                    raise
                if (wait := await self._retry(model, used_model, e, attempt, waited)) is not None:
                    attempt, waited = attempt + 1, waited + wait
                    continue
                if attempt:
                    raise
                fallback_model = await self._resolve_fallback(used_model, e)
                if fallback_model and fallback_model.lower() != used_model.lower() and not kw.get("_fallback_retry"):
                    # 1x mit Fallback-Modell neu streamen statt craschen
                    try:
                        async for chunk in self.stream(fallback_model, messages,
                                                       tools=tools, metrics=metrics,
                                                       _fallback_retry=True,
                                                       **{k: v for k, v in kw.items() if k != "_fallback_retry"}):
                            yield chunk
                        return
                    except Exception:
                        pass
                raise
        token_used = None
        if metrics:
            metrics.t_end = time.perf_counter()
            if metrics.token_count == 0 and metrics.chunk_count > 0:
                token_used = metrics.token_count = metrics.chunk_count

            self._get_logger().debug(
                f"[stream] {model} TTFT={metrics.ttft_ms:.0f}ms "
                f"TPS={metrics.tps:.0f} total={metrics.total_ms:.0f}ms"
            )
        if self._rate_limiter:
            self._rate_limiter.report_success(model=used_model, tokens_used=token_used)

    async def stream_with_metrics(self, model: str, messages: list,
                                  tools: list | None = None, **kw):
        """Returns (async_iterator, metrics) tuple."""
        metrics = StreamMetrics()

        async def _inner():
            async for chunk in self.stream(model, messages, tools,
                                           metrics=metrics, **kw):
                yield chunk

        return _inner(), metrics

    async def embed(self, model: str, texts: list[str], **kw) -> EmbedResult:
        adapter, actual_model, prefix = self.resolve(model)
        api_key = self.quick_key(prefix, kw.pop("api_key", ""))
        return await adapter.embed(self.session, api_key, actual_model, texts, **kw)

    def _get_litellm_fallback(self) -> ProviderAdapter:
        if self._litellm_fallback is None:
            from .adapters.litellm_fallback import LiteLLMFallbackAdapter
            self._litellm_fallback = LiteLLMFallbackAdapter()
        return self._litellm_fallback
