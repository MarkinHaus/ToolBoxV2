"""Router und Rate-Limiter gegen einen Anbieter, der ausfaellt wie im Betrieb: echtes HTTP, echte Adapter.

Doubles: nur der Anbieter (HTTP-Server). Die Backoff-Zeiten sind verkleinert (SCALE), die Regeln nicht."""
import asyncio
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp import web

from toolboxv2.mods.isaa.base.IntelligentRateLimiter import intelligent_rate_limiter as irl
from toolboxv2.mods.isaa.base.llm_router.adapters.anthropic import AnthropicAdapter
from toolboxv2.mods.isaa.base.llm_router.adapters.openai_compat import OpenAICompatAdapter
from toolboxv2.mods.isaa.base.llm_router.router import CompletionRouter
from toolboxv2.mods.isaa.base.llm_router.types import ProviderError

SCALE = 0.01
# Wortlaut aus dem Betrieb: ein Ausfall des Anbieters, den ein Zwischenhaendler als 400 weitergibt
UPSTREAM = {"error": {"message": '[400]: {"error":{"type":"server_error","message":"Upstream request failed: '
                                 'Model is unavailable."}}', "type": "invalid_request_error", "code": "bad_request"}}
SCHEMA = {"error": {"message": "Invalid schema for function 'shell': 'command' is not of type 'object'",
                    "type": "invalid_request_error", "code": "invalid_function_parameters"}}
CUT = {"error": {"message": "Provider returned error", "code": 502}, "choices": [
    {"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]}


class Provider:
    """behave(nummer, laufende) -> None (Antwort) oder (art, wert): ("status", (code, body, header)),
    ("json", body) = 200 mit diesem Body, ("sse", [ereignisse]) = 200 und dann nur das, "drop", "html", "empty"."""

    def __init__(self, behave):
        self.behave, self.n, self.running, self.peak, self.models = behave, 0, 0, 0, []

    async def __aenter__(self):
        app = web.Application()
        app.router.add_post("/v1/{tail:.*}", self.handle)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.base = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"
        self.http = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *a):
        await self.http.close()
        await self.runner.cleanup()

    async def handle(self, request):
        body = await request.json()
        self.n += 1
        self.running += 1
        self.peak = max(self.peak, self.running)
        self.models.append(body["model"])
        try:
            what = self.behave(self.n, self.running, body)
            await asyncio.sleep(0.005)
            return await self.reply(request, body, what)
        finally:
            self.running -= 1

    async def reply(self, request, body, what):
        kind, value = what if isinstance(what, tuple) else (what, None)
        if kind == "status":
            code, data, headers = value
            return web.json_response(data, status=code, headers=headers)
        if kind == "json":
            return web.json_response(value)
        if kind == "html":
            return web.Response(text="<html>Bad gateway</html>", content_type="text/html")
        if kind == "drop":
            request.transport.close()
            return web.Response()
        answer = {"content": f"ok {body['messages'][-1]['content']}"}
        if not body.get("stream"):
            return web.json_response({"choices": [{"message": answer, "finish_reason": "stop"}], "usage": {}})
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await out.prepare(request)
        events = value if kind in ("sse", "sse_drop") else [] if kind == "empty" else [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": answer, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "prompt_tokens_details": None}}]
        for ev in events:
            await out.write(f"data: {json.dumps(ev)}\n\n".encode())
        if kind == "sse_drop":
            request.transport.close()
            return out
        if kind != "empty":
            await out.write(b"data: [DONE]\n\n")
        return out


def make(provider, patience=60.0, chain=(), adapter=OpenAICompatAdapter):
    limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json", default_rpm=100_000,
                                         default_rps=100_000, persist_learned_limits=False,
                                         use_default_fallback_chains=False)
    if not chain:               # mit Ersatzmodell wird nicht gewartet, da bleiben die echten Zeiten
        real = limiter._calculate_backoff
        limiter._calculate_backoff = lambda delay, n: real(delay, n) * SCALE
    router = CompletionRouter(rate_limiter=limiter, strict_mode=True, patience=patience)
    router._session = type("S", (), {"session": provider.http})()
    router.register("t", adapter(provider.base.removesuffix("/v1") if adapter is AnthropicAdapter else provider.base))
    if chain:
        limiter.add_fallback_chain("t/m", list(chain))
    return router, limiter


async def ask(router, text="x", stream=False):
    msgs = [{"role": "user", "content": text}]
    if stream:
        return "".join([c.content or "" async for c in router.stream("t/m", msgs, cache=False)])
    return (await router.complete("t/m", msgs, cache=False)).content


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 60))


class EinFehler(unittest.TestCase):
    """Der erste Aufruf scheitert, der zweite geht."""

    def once(self, what, stream, **kw):
        async def go():
            async with Provider(lambda n, r, b: what if n == 1 else None) as p:
                router, _ = make(p, **kw)
                try:
                    return await ask(router, stream=stream), p.n, p.models
                except Exception as e:
                    return e, p.n, p.models
        with patch.dict(os.environ, {"ISAA_LLM_RETRIES": "3"}):
            return run(go())

    def test_ausfall_wird_wiederholt_wie_auch_immer_er_verpackt_ist(self):
        faelle = {
            "400 mit server_error darin": ("status", (400, UPSTREAM, {})),
            "400 mit 429 darin": ("status", (400, {"error": {"message": "[429]: too many requests"}}, {})),
            "400 mit 503 darin": ("status", (400, {"error": {"message": '[503]: {"error":"no upstream"}'}}, {})),
            "200 mit Fehler": ("json", UPSTREAM),
            "200 mit Fehler und Code": ("json", {"error": {"message": "Provider returned error", "code": 502}}),
            "200 mit HTML": "html",
            "Verbindung weg": "drop",
            "500": ("status", (500, {"error": "x"}, {})),
            "529": ("status", (529, {"error": {"type": "overloaded_error"}}, {})),
        }
        for name, what in faelle.items():
            for stream in (False, True):
                with self.subTest(name, stream=stream):
                    self.assertEqual(("ok x", 2), self.once(what, stream)[:2])

    def test_stream_der_vor_dem_ersten_text_stirbt(self):
        leer = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
        for name, what in {"Fehler als erstes Ereignis": ("sse", [UPSTREAM]), "Fehler nach leerem Stueck": ("sse", [leer, CUT]),
                           "nichts": "empty", "Abbruch nach leerem Stueck": ("sse_drop", [leer])}.items():
            with self.subTest(name):
                self.assertEqual(("ok x", 2), self.once(what, True)[:2])

    def test_stream_der_mitten_im_text_stirbt_meldet_es(self):
        """Nie als fertige Antwort ausgeben. Wiederholen kann hier nur, wer den halben Text verwerfen kann (Engine)."""
        halb = {"choices": [{"index": 0, "delta": {"content": "hal"}, "finish_reason": None}]}
        for what in (("sse", [halb, CUT]), ("sse_drop", [halb])):
            err, n, _ = self.once(what, True)
            self.assertIsInstance(err, Exception, what)
            self.assertEqual("transient", irl.classify_error(err), repr(err))
            self.assertEqual(1, n)

    def test_eigene_fehler_werden_nicht_wiederholt(self):
        for body in (SCHEMA, {"error": {"message": "context length exceeded", "type": "invalid_request_error"}}):
            for stream in (False, True):
                for kette in ((), ("t/b",)):
                    with self.subTest(body["error"]["message"], stream=stream, kette=kette):
                        err, n, _ = self.once(("status", (400, body, {})), stream, chain=kette)
                        self.assertIsInstance(err, ProviderError)
                        self.assertEqual(1, n)

    def test_verpackter_ausfall_nimmt_das_ersatzmodell(self):
        for stream in (False, True):
            self.assertEqual(("ok x", 2, ["m", "b"]), self.once(("status", (400, UPSTREAM, {})), stream, chain=("t/b",)))

    def test_anthropic_fehler_im_stream(self):
        async def go():
            seen = []

            def behave(n, r, b):
                seen.append(n)
                if n == 1:
                    return "sse", [{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}]
                return "sse", [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
                               {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}]
            async with Provider(behave) as p:
                return await ask(make(p, adapter=AnthropicAdapter)[0], stream=True), len(seen)
        self.assertEqual(("ok", 2), run(go()))


class Wartezeit(unittest.TestCase):
    def test_angaben_des_anbieters(self):
        limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json", persist_learned_limits=False)
        for text, want in {"Please try again in 429ms": 0.429, "Please try again in 1m2.5s": 62.5, "try again in 7": 7,
                           "Please retry in 41.5s": 41.5, '"retryDelay": "17s"': 17, "try again in 2h3m0s": 7380,
                           '"retry_after": 3.5': 3.5, "nichts davon": None}.items():
            self.assertEqual(want, limiter._extract_retry_delay(text), text)

    def test_retry_after_aus_der_kopfzeile(self):
        async def go():
            async with Provider(lambda n, r, b: ("status", (429, {"error": "x"}, {"Retry-After": "9"})) if n == 1 else None) as p:
                router, limiter = make(p)
                delays, real = [], limiter._calculate_backoff
                limiter._calculate_backoff = lambda d, n: delays.append(d) or real(d, n)
                await ask(router)
                return delays
        self.assertEqual([9.0], run(go()))

    def test_gleichzeitige_absagen_zaehlen_als_eine(self):
        """Zehn Anfragen in derselben Sekunde abgelehnt: einmal warten, nicht 2^10 Sekunden."""
        async def go():
            limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json",
                                                 persist_learned_limits=False, use_default_fallback_chains=False)
            err = ProviderError("HTTP 429", 429, "", "m")
            await asyncio.gather(*(limiter.handle_rate_limit_error("t/m", err) for _ in range(10)))
            return limiter.next_free_in("t/m")
        self.assertLess(run(go()), 2)

    def test_wer_gerade_nur_kurz_wartet_uebersieht_die_neue_sperre_nicht(self):
        async def go():
            limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json",
                                                 persist_learned_limits=False, use_default_fallback_chains=False)
            state = limiter.states[limiter._get_key("t", "m")]
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            state.backoff_until = irl.time.time() + 0.1
            waiting = asyncio.create_task(limiter.acquire("t/m"))
            await asyncio.sleep(0.05)
            state.backoff_until = irl.time.time() + 0.3
            await waiting
            return loop.time() - t0
        self.assertGreater(run(go()), 0.33)

    def test_winzige_grenzen_halten_nichts_fuer_immer_an(self):
        """rpm=1 ergab 0 erlaubte Anfragen und einen IndexError, eine zu grosse Anfrage wartete ewig."""
        for grenze in ({"rpm": 1}, {"rps": 1}, {"rpm": 0}, {"input_tpm": 100}):
            with self.subTest(grenze):
                async def go():
                    limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json",
                                                         persist_learned_limits=False)
                    limiter.set_limits("t/m", **grenze)
                    return await asyncio.wait_for(limiter.acquire("t/m", estimated_input_tokens=5000), 2)
                self.assertEqual("t/m", run(go())[0])

    def test_seltsame_fehlertexte_werfen_den_limiter_nicht_um(self):
        async def go():
            limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json", persist_learned_limits=False)
            for text in ('{"x": 1, "error": {"details": null}}', '{ "error": {"details": [{"@type": "a.QuotaFailure", "violations": '
                         '[{"quotaMetric": "requests", "quotaValue": "viele"}]}]} }', "limit: 0 requests per minute"):
                await limiter.handle_rate_limit_error("t/m", ProviderError(text, 429, "", "m"))
        run(go())

    def test_kaputter_eintrag_in_der_datei_nimmt_die_anderen_nicht_mit(self):
        f = Path(tempfile.mkdtemp()) / "l.json"
        f.write_text(json.dumps({"limits": {"t::a": {"neu": 1}, "t::m": {"provider": "t", "model": "m", "requests_per_minute": 7}}}))
        self.assertEqual(7, irl.IntelligentRateLimiter(config_path=f).limits["t::m"].requests_per_minute)

    def test_stundenlange_sperre_wird_gemeldet_statt_abgewartet(self):
        async def go():
            async with Provider(lambda n, r, b: ("status", (429, {"error": "daily limit, try again in 5h0m0s"}, {}))) as p:
                router, limiter = make(p)
                limiter._calculate_backoff = lambda d, n: d or 1
                out = []
                for _ in range(2):              # der zweite Aufruf trifft schon auf die Sperre
                    try:
                        await asyncio.wait_for(ask(router), 3)
                    except ProviderError as e:
                        out.append(e.status_code)
                return out, p.n
        self.assertEqual(([429, 429], 1), run(go()))

    def test_die_geduld_ist_begrenzt(self):
        async def go(patience):
            async with Provider(lambda n, r, b: ("status", (503, {"error": "x"}, {}))) as p:
                router, limiter = make(p, patience=patience)
                limiter._calculate_backoff = lambda d, n: 0.05
                with self.assertRaises(ProviderError):
                    await ask(router)
                return p.n
        with patch.dict(os.environ, {"ISAA_LLM_RETRIES": "1"}):
            self.assertEqual(2, run(go(0)))
            self.assertLess(5, run(go(5)))      # jede Wiederholung zaehlt mindestens eine halbe Sekunde

    def test_gewartete_zeit_wird_gezaehlt(self):
        async def go():
            async with Provider(lambda n, r, b: ("status", (429, {"error": "x"}, {})) if n <= 3 else None) as p:
                router, limiter = make(p)
                limiter._calculate_backoff = lambda d, n: 0.3
                before = router.waited
                await asyncio.gather(*(ask(router, str(i)) for i in range(3)))
                return before, router.waited
        before, waited = run(go())
        self.assertEqual(0, before)
        self.assertTrue(0.25 < waited < 0.7, waited)        # gleichzeitiges Warten zaehlt einmal


class Belastung(unittest.TestCase):
    def last(self, behave, anfragen=60, **kw):
        async def go():
            async with Provider(behave) as p:
                router, _ = make(p, **kw)
                got = await asyncio.gather(*(ask(router, str(i), stream=i % 2 == 0) for i in range(anfragen)),
                                           return_exceptions=True)
                return got, p
        return run(go())

    def alle_richtig(self, got):
        falsch = {i: g for i, g in enumerate(got) if g != f"ok {i}"}
        self.assertEqual({}, falsch)

    def test_anbieter_erlaubt_nur_zwei_gleichzeitig(self):
        got, _ = self.last(lambda n, running, b: ("status", (429, {"error": "too many requests"}, {})) if running > 2 else None)
        self.alle_richtig(got)

    def test_jeder_dritte_aufruf_faellt_irgendwie_aus(self):
        for seed in range(5):
            rnd = random.Random(seed)
            arten = [("status", (400, UPSTREAM, {})), ("status", (429, {}, {"Retry-After": "1"})), ("status", (503, {}, {})),
                     ("status", (500, {}, {})), ("json", UPSTREAM), "html", "drop", "drop"]
            got, _ = self.last(lambda n, r, b, rnd=rnd: rnd.choice(arten) if rnd.random() < 0.35 else None)
            with self.subTest(seed):
                self.alle_richtig(got)

    def test_modell_faellt_ganz_aus_und_das_ersatzmodell_traegt(self):
        got, p = self.last(lambda n, r, b: ("status", (400, UPSTREAM, {})) if b["model"] == "m" else None, chain=("t/b",))
        self.alle_richtig(got)

    def test_ausfall_fuer_eine_weile_dann_wieder_da(self):
        got, p = self.last(lambda n, r, b: ("status", (400, UPSTREAM, {})) if n <= 200 else None)
        self.alle_richtig(got)

    def test_acht_prozesse_die_nichts_voneinander_wissen(self):
        """Wie im Bench: jede Aufgabe hat ihren eigenen Router. Zusammen halten sie die Grenze des Anbieters ein."""
        async def go():
            async with Provider(lambda n, running, b: ("status", (429, {}, {})) if running > 2 else None) as p:
                async def aufgabe(k):
                    router, _ = make(p)
                    return [await ask(router, f"{k}.{i}", stream=True) for i in range(10)]
                return await asyncio.gather(*(aufgabe(k) for k in range(8)))
        self.assertEqual([[f"ok {k}.{i}" for i in range(10)] for k in range(8)], run(go()))


if __name__ == "__main__":
    unittest.main()
