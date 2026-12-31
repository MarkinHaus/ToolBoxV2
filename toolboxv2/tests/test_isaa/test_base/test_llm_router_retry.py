"""Router wiederholt ueber den IntelligentRateLimiter (IRL): Verbindungsabbruch, 5xx und 429 gehen an
handle_rate_limit_error() (Backoff, Fallback, Key-Sperre), das naechste acquire() wartet und waehlt
neu. Im Stream nur vor dem ersten Chunk. Anfragefehler (400/401) werden nicht wiederholt."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from toolboxv2.mods.isaa.base.IntelligentRateLimiter import intelligent_rate_limiter as irl
from toolboxv2.mods.isaa.base.llm_router.router import CompletionRouter
from toolboxv2.mods.isaa.base.llm_router.types import CompletionResult, ProviderError, StreamChunk, UsageData


class Flaky:
    """Adapter: die ersten `fails` Aufrufe werfen `error` (im Stream optional nach einem Chunk)."""

    def __init__(self, error, fails=1, after_chunk=False):
        self.error, self.fails, self.after_chunk, self.calls = error, fails, after_chunk, 0

    async def complete(self, session, api_key, model, messages, tools, **kw):
        self.calls += 1
        if self.calls <= self.fails:
            raise self.error
        return CompletionResult(content="ok", tool_calls=None, finish_reason="stop", usage=UsageData(), model=model)

    async def stream(self, session, api_key, model, messages, tools, metrics=None, **kw):
        self.calls += 1
        if self.calls <= self.fails:
            if self.after_chunk:
                yield StreamChunk(content="teil")
            raise self.error
        yield StreamChunk(content="ok")


def router(adapter):
    limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "limits.json",
                                         persist_learned_limits=False, use_default_fallback_chains=False)
    r = CompletionRouter(session=MagicMock(), rate_limiter=limiter, strict_mode=True)
    r._session = MagicMock()
    type(r._session).session = property(lambda self: MagicMock())
    r.register("t", adapter)
    return r, limiter


async def collect(r):
    return [c.content async for c in r.stream("t/m", [{"role": "user", "content": "x"}], cache=False)]


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.waits = []

        async def no_wait(seconds, *a, **k):              # Backoff des IRL mitschreiben statt warten
            self.waits.append(seconds)
        self.patch = patch.object(irl.asyncio, "sleep", no_wait)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_server_disconnected_retried_with_irl_backoff(self):
        a = Flaky(aiohttp.ServerDisconnectedError())
        r, limiter = router(a)
        res = asyncio.run(r.complete("t/m", [{"role": "user", "content": "x"}], cache=False))
        self.assertEqual((res.content, a.calls), ("ok", 2))
        self.assertTrue(self.waits and self.waits[0] >= 0.5, self.waits)   # Backoff kommt vom IRL

    def test_429_uses_retry_after_from_message(self):
        a = Flaky(ProviderError("HTTP 429: Please retry in 7s", 429, "", "m"))
        r, _ = router(a)
        asyncio.run(r.complete("t/m", [], cache=False))
        self.assertEqual(a.calls, 2)
        self.assertTrue(any(5.0 <= w <= 9.0 for w in self.waits), self.waits)   # 7 s +- Jitter des IRL

    def test_503_gives_up_after_limit(self):
        a = Flaky(ProviderError("HTTP 503: down", 503, "", "m"), fails=99)
        r, _ = router(a)
        with self.assertRaises(ProviderError):
            asyncio.run(r.complete("t/m", [], cache=False))
        self.assertEqual(a.calls, 1 + CompletionRouter._max_retries())

    def test_request_errors_not_retried(self):
        for status in (400, 401):
            a = Flaky(ProviderError(f"HTTP {status}", status, "", "m"))
            r, _ = router(a)
            with self.assertRaises(ProviderError):
                asyncio.run(r.complete("t/m", [], cache=False))
            self.assertEqual(a.calls, 1, status)

    def test_stream_retried_before_first_chunk_only(self):
        a = Flaky(aiohttp.ServerDisconnectedError())
        self.assertEqual(asyncio.run(collect(router(a)[0])), ["ok"])
        b = Flaky(aiohttp.ServerDisconnectedError(), after_chunk=True)
        with self.assertRaises(aiohttp.ServerDisconnectedError):
            asyncio.run(collect(router(b)[0]))
        self.assertEqual(b.calls, 1)


class FallbackKetteTest(unittest.TestCase):
    """Handpruefung: drei Anbieter, eigener Schluessel je Anbieter. Vorher bekam B den Schluessel von A,
    C wurde nie gefragt und aus `Mo` wurde `mo`."""

    def anfragen(self, *fehler, runden=1, wartezeit="", stream=False):
        self.log = []

        class Anbieter:
            def __init__(self, name, err):
                self.name, self.err = name, err

            async def complete(s, session, api_key, model, messages, tools, **kw):
                self.log.append((s.name, model, api_key))
                if s.err:
                    raise ProviderError(f"HTTP {s.err}: weg {wartezeit}", s.err, "", model)
                return CompletionResult(content=s.name, tool_calls=None, finish_reason="stop", usage=UsageData(),
                                        model=model)

            async def stream(s, session, api_key, model, messages, tools, metrics=None, **kw):
                yield StreamChunk(content=(await s.complete(session, api_key, model, messages, tools)).content)

        limiter = irl.IntelligentRateLimiter(config_path=Path(tempfile.mkdtemp()) / "l.json",
                                             persist_learned_limits=False, use_default_fallback_chains=False)
        r = CompletionRouter(session=MagicMock(), rate_limiter=limiter, strict_mode=True)
        env = {}
        for name, err in zip("abc", fehler):
            r.register(name, Anbieter(name, err), f"K_{name}")
            env[f"K_{name}"] = f"schluessel-{name}"
        limiter.add_fallback_chain("a/Mo", ["b/Mo", "c/Mo"])

        async def los():
            if stream:
                return [c.content async for c in r.stream("a/Mo", [{"role": "user", "content": "x"}], cache=False)]
            return [(await r.complete("a/Mo", [{"role": "user", "content": "x"}], cache=False)).content
                    for _ in range(runden)]
        with patch.dict("os.environ", env):
            return asyncio.run(asyncio.wait_for(los(), 20))

    def test_anderer_anbieter_bekommt_seinen_schluessel_und_die_schreibweise_bleibt(self):
        self.assertEqual(["b"], self.anfragen(429, 0, 0))
        self.assertEqual([("a", "Mo", "schluessel-a"), ("b", "Mo", "schluessel-b")], self.log)

    def test_kette_geht_bis_zum_letzten_modell(self):
        for fehler in ((429, 429, 0), (503, 429, 0), (401, 429, 0), (429, 401, 0)):
            with self.subTest(fehler):
                self.assertEqual(["c"], self.anfragen(*fehler))
                self.assertEqual(["a", "b", "c"], [x[0] for x in self.log])

    def test_stream_nimmt_dieselbe_kette(self):
        self.assertEqual(["c"], self.anfragen(429, 429, 0, stream=True))
        self.assertEqual([(n, "Mo", f"schluessel-{n}") for n in "abc"], self.log)

    def test_gesperrtes_modell_wird_nicht_wieder_gefragt_solange_ein_freies_da_ist(self):
        """Tageslimit bei A und B: jede weitere Anfrage geht direkt an C, ohne zu warten."""
        self.assertEqual(["c"] * 5, self.anfragen(429, 429, 0, runden=5, wartezeit="Please retry in 3600s"))
        self.assertEqual(["a", "b", "c", "c", "c", "c", "c"], [x[0] for x in self.log])

    def test_anfragefehler_wechselt_kein_modell(self):
        with self.assertRaises(ProviderError):
            self.anfragen(400, 0, 0)
        self.assertEqual(["a"], [x[0] for x in self.log])


class ClassifyTest(unittest.TestCase):
    def test_classification(self):
        transient = [aiohttp.ServerDisconnectedError(), ConnectionResetError(), asyncio.TimeoutError(),
                     ProviderError("HTTP 502", 502, "", "m"),
                     RuntimeError("litellm.APIConnectionError: Server disconnected")]
        try:
            raise RuntimeError("Agent crashed") from aiohttp.ServerDisconnectedError()
        except RuntimeError as wrapped:
            transient.append(wrapped)
        for e in transient:
            self.assertEqual(irl.classify_error(e), "transient", repr(e))
        self.assertEqual(irl.classify_error(ProviderError("HTTP 429", 429, "", "m")), "rate_limit")
        for e in (ProviderError("HTTP 400", 400, "", "m"), ValueError("bad tool schema"), KeyError("x")):
            self.assertIsNone(irl.classify_error(e), repr(e))


ZAI_LEER = '{"error":{"code":"1113","message":"Insufficient balance or no resource package. Please recharge."}}'


class KeinGuthabenTest(unittest.TestCase):
    """Bench-Lauf vom 2026-12-30: z.ai meldet ein leeres Guthaben mit 429, der Router fragte 5 Minuten lang weiter."""

    def test_wird_nicht_wiederholt(self):
        for text in ('{"error":{"code":"1309","message":"Your GLM Coding Plan package has expired"}}',
                     '{"error":{"code":1310,"message":"Weekly/Monthly Limit Exhausted"}}',
                     '{"error":{"code":"1311","message":"Your plan does not yet include access to glm-x"}}',
                     '{"error":{"code":"insufficient_quota"}}'):
            a = Flaky(ProviderError(f"HTTP 429: {text}", 429, text, "m"), fails=99)
            r, _ = router(a)
            r.patience = 300
            with self.subTest(text[:40]), self.assertRaises(ProviderError):
                asyncio.run(r.complete("t/m", [], cache=False))
            self.assertEqual(1, a.calls, text)

    def test_zai_meldet_auch_ratenbegrenzung_als_leeres_guthaben(self):
        """Owner, 2026-12-31: 1113 kommt im Coding Plan auch bei zu vielen Anfragen zugleich. Dann geht es nach dem Warten weiter."""
        for text in (ZAI_LEER,
                     '{"error":{"code":"1308","message":"Usage limit reached for 5 hour. Your limit will reset at 2026-12-31 03:00:00"}}'):
            a = Flaky(ProviderError(f"HTTP 429: {text}", 429, text, "m"), fails=8)
            r, _ = router(a)
            r.rate_patience = 1500
            with self.subTest(text[:40]), patch.object(irl.asyncio, "sleep", AsyncMock()), \
                    patch.object(irl.IntelligentRateLimiter, "next_free_in", lambda *_: 0.0):
                self.assertEqual("ok", asyncio.run(r.complete("t/m", [], cache=False)).content)
            self.assertEqual(9, a.calls)
            self.assertEqual("rate_limit", irl.classify_error(RuntimeError(f"429 {text}")), "auch ohne Status, z. B. aus litellm")

    def test_geduld_gilt_je_art(self):
        for error, geduld in ((ProviderError("HTTP 429", 429, "", "m"), 1500), (ProviderError("HTTP 503", 503, "", "m"), 300)):
            r, limiter = router(Flaky(None, fails=0))
            r.patience, r.rate_patience = 300, 1500
            for waited, weiter in ((geduld - 1, True), (geduld, False)):
                with self.subTest(error=str(error), waited=waited):
                    wait = asyncio.run(r._retry("t/m", "t/m", error, 99, waited))
                    self.assertEqual(weiter, wait is not None)

    def test_echte_ratenbegrenzung_bleibt_eine(self):
        for text in ('{"error":{"code":"1302","message":"Rate limit reached for requests"}}',
                     '{"error":{"code":"1305","message":"The service may be temporarily overloaded"}}',
                     "You exceeded your current quota. Please retry in 7s"):
            self.assertEqual("rate_limit", irl.classify_error(ProviderError(f"HTTP 429: {text}", 429, text, "m")), text)

    def test_ersatzmodell_springt_ein(self):
        a, b = Flaky(ProviderError(f"HTTP 429: {ZAI_LEER}", 429, ZAI_LEER, "m"), fails=99), Flaky(None, fails=0)
        r, limiter = router(a)
        r.register("u", b)
        limiter.add_fallback_chain("t/m", ["u/m"])
        self.assertEqual("ok", asyncio.run(r.complete("t/m", [], cache=False)).content)
        self.assertEqual((1, 1), (a.calls, b.calls))

    def test_zai_nennt_den_anderen_endpunkt(self):
        """`zai/` bucht vom Guthaben ab, der Coding Plan hat einen eigenen Endpunkt."""
        from toolboxv2.mods.isaa.base.llm_router.adapters.zai import ZAIAdapter

        class Antwort:
            status, headers = 429, {}

            async def text(self):
                return ZAI_LEER
        for plan, erwartet in ((False, "zglm/glm-5.3"), (True, "zai/glm-5.3")):
            with self.assertRaises(ProviderError) as cm:
                asyncio.run(ZAIAdapter(use_coding_plan=plan).check_status(Antwort(), "glm-5.3"))
            self.assertIn(erwartet, str(cm.exception))
            self.assertIn("1113", str(cm.exception))
            self.assertEqual("rate_limit", irl.classify_error(cm.exception))


class WartezeitTest(unittest.TestCase):
    def setUp(self):
        self.pfad = Path(tempfile.mkdtemp()) / "limits.json"
        self.limiter = irl.IntelligentRateLimiter(config_path=self.pfad, use_default_fallback_chains=False)

    def test_nie_frueher_als_der_anbieter_sagt(self):
        werte = [self.limiter._calculate_backoff(7.0, 1) for _ in range(300)]
        self.assertGreaterEqual(min(werte), 7.0)
        self.assertLessEqual(max(werte), 7.0 * 1.2)

    def test_ohne_angabe_verdoppelt_bis_eine_minute(self):
        for n, soll in ((1, 1), (2, 2), (3, 4), (6, 32), (7, 60), (5000, 60)):
            for _ in range(50):
                self.assertAlmostEqual(soll, self.limiter._calculate_backoff(None, n), delta=max(soll * 0.2, 0.001))

    def test_meldung_ohne_angabe_ist_lesbar(self):
        with self.assertLogs(irl.logger.name if hasattr(irl.logger, "name") else None, "WARNING") as log:
            asyncio.run(self.limiter.handle_rate_limit_error("t/m", ProviderError("HTTP 429", 429, "", "m")))
        self.assertNotIn("None", log.output[0].split("Fallback")[0])

    def test_leere_datei_ist_kein_fehler(self):
        """Rest eines Absturzes: Die Datei ist da, aber leer."""
        self.pfad.write_text("")
        with patch.object(irl.logger, "warning") as warnung:
            irl.IntelligentRateLimiter(config_path=self.pfad, use_default_fallback_chains=False)
        warnung.assert_not_called()


if __name__ == "__main__":
    unittest.main()
