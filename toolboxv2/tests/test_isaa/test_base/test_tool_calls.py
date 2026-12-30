"""Werkzeug-Aufrufe vom Anbieter bis zur naechsten Anfrage: echter FlowAgent, Router, Adapter und beide Engines.

Doubles: nur der Anbieter. Er gibt Stuecke in den Formen zurueck, die Anbieter wirklich schicken (siehe SHAPES)."""
import asyncio
import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionEngine
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent, _args_state, _join_args
from toolboxv2.mods.isaa.base.Agent.page.core import PageEngine, Reply
from toolboxv2.mods.isaa.base.Agent.page.isaa import FlowAgentLLM
from toolboxv2.mods.isaa.base.Agent.page.testing import ScriptedLLM
from toolboxv2.mods.isaa.base.Agent.types import AgentModelData
from toolboxv2.mods.isaa.base.llm_router.adapters.litellm_fallback import LiteLLMFallbackAdapter
from toolboxv2.mods.isaa.base.llm_router.adapters.setup import setup_default_adapters

KEYS = ("NINEROUTER_KEY GEMINI_API_KEY ZAI_API_KEY ANTHROPIC_API_KEY OPENAI_API_KEY MISTRAL_API_KEY "
        "OPENROUTER_API_KEY DEEPSEEK_API_KEY COHERE_API_KEY").split()
FINAL = '{"answer":"fertig","success":true}'
A, B = '{"p":"a"}', '{"p":"b"}'
NAMES = ("read", "write")
TOOLS = [{"type": "function", "function": {"name": n, "description": n, "parameters": {
    "type": "object", "properties": {"p": {"type": "string"}}}}} for n in NAMES]


def ev(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def tc(call_id=None, name=None, args=None, **more):
    func = {k: v for k, v in (("name", name), ("arguments", args)) if v is not None}
    return {**({"id": call_id} if call_id else {}), "function": func, **more}


def calls(*tcs, **delta):
    return ev({"tool_calls": list(tcs), **delta})


def whole(*tcs, finish="tool_calls", **message):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": list(tcs), **message},
                         "finish_reason": finish}]}


END = ev({}, "tool_calls")
DONE = [calls(tc("cf", "final_answer", FINAL, index=0)), END]


class Response:
    status, headers = 200, {}

    def __init__(self, reply):
        self.reply, self.content = reply, self

    async def iter_any(self):
        for e in self.reply:
            yield f"data: {json.dumps(e)}\n".encode()

    async def json(self):
        return self.reply

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class Provider:
    """Antwortet der Reihe nach aus script (Liste = Stream, dict = am Stueck). Merkt sich jede Anfrage.
    every=False: nur die der Schleife zaehlen, nicht die Nebenaufrufe eines Laufs (Zusammenfassen, Lernen)."""

    def __init__(self, script):
        self.every = True
        self.script, self.sent, self.urls = list(script), [], []
        self.session = self

    def post(self, url, json=None, headers=None):
        main = self.every or "final_answer" in str(json.get("tools"))
        reply = self.script.pop(0) if main and self.script else None
        if main:
            self.sent.append(copy.deepcopy(json))
            self.urls.append(url)
        text = {"content": "ok"}
        return Response(reply or ([ev(text, "stop")] if json.get("stream") else {"choices": [{"message": text}]}))


class Case(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        env = patch.dict(os.environ, {"MOCK_EXTERNAL_SERVICES": "true", "ISAA_LLM_RETRIES": "0"})
        env.start()
        self.addCleanup(env.stop)

    def agent(self, model, script):
        self.provider = Provider(script)
        agent = FlowAgent(AgentModelData(name=f"tc_{self.dir.name}", fast_llm_model=model, complex_llm_model=model,
                                         system_message="Test"), auto_load_checkpoint=False)
        agent.router._session, agent.router._rate_limiter = self.provider, None
        setup_default_adapters(agent.router, dict.fromkeys(KEYS, "x"))
        return agent

    async def ask(self, model, *script, stream=True, messages=None):
        """Eine Anfrage: [(id, name, argumente)], Text."""
        agent = self.agent(model, script)
        out = await agent.a_run_llm_completion(messages=messages or [{"role": "user", "content": "hi"}], tools=TOOLS,
                                               stream=stream, get_response_message=True, with_context=False)
        if callable(out):
            async for item in out():
                last = item
            out = last
        return [(c.id, c.function.name, c.function.arguments) for c in out.tool_calls or []], out.content or ""

    async def work(self, model, *script, stream=True):
        """Ein ganzer Lauf: (ausgefuehrte Werkzeuge, Antwort, Ereignisse)."""
        ran, events = [], []

        def read(p: str = "") -> str:
            ran.append(("read", p))
            return "inhalt"

        def write(p: str = "") -> str:
            ran.append(("write", p))
            return "geschrieben"
        agent = self.agent(model, script)
        for f in (read, write):
            agent.add_tool(f, f.__name__, f.__name__, category=["tc"])
        self.provider.every = False
        engine = ExecutionEngine(agent)
        if not stream:
            return ran, await engine.execute("aufgabe", session_id="s", max_iterations=4), events
        run, ctx = await engine.execute_stream("aufgabe", session_id="s", max_iterations=4)
        events = [e async for e in run(ctx)]
        return ran, next((e["answer"] for e in events if e.get("type") == "final_answer"), None), events

    def answers(self, request=1):
        """Antworten auf die Aufrufe des letzten Zugs; jede id genau einmal, direkt dahinter."""
        messages = self.provider.sent[request]["messages"]
        at = max(i for i, m in enumerate(messages) if m.get("tool_calls"))
        ids = [c["id"] for c in messages[at]["tool_calls"]]
        found = {m["tool_call_id"]: m["content"] for m in messages[at + 1:at + 1 + len(ids)]}
        self.assertEqual(sorted(ids), sorted(found))
        return [found[i] for i in ids]


SHAPES = {      # Anbieter: Stuecke. Immer dieselben zwei Aufrufe.
    "OpenAI: Nummer, zerstueckelt": ("openai/x", [
        calls(tc("c0", "read", "", index=0)), calls(tc(None, None, '{"p":', index=0)), calls(tc(None, None, '"a"}', index=0)),
        calls(tc("c1", "write", "", index=1)), calls(tc(None, None, B, index=1)), END]),
    "alle in einem Stueck": ("openai/x", [calls(tc("c0", "read", A, index=0), tc("c1", "write", B, index=1)), END]),
    "Mistral: ohne Nummer in einem Stueck": ("mistral/x", [calls(tc("gSIMJiOkT", "read", A), tc("aB3dE6gH9", "write", B)), END]),
    "Gemini: ohne Nummer, einzeln": ("gemini/x", [calls(tc("c0", "read", A)), calls(tc("c1", "write", B)), ev({}, "stop")]),
    "Ollama: Nummer immer 0": ("9rou/x", [calls(tc("c0", "read", A, index=0)), calls(tc("c1", "write", B, index=0)), END]),
    "Nummer null": ("9rou/x", [calls(tc("c0", "read", A, index=None)), calls(tc("c1", "write", B, index=None)), END]),
    "Kimi: ohne Nummer, beide zerstueckelt": ("9rou/x", [
        calls(tc("r_0", "read", ""), tc("w_1", "write", "")), calls(tc(None, None, '{"p":'), tc(None, None, '{"p":')),
        calls(tc(None, None, '"a"}'), tc(None, None, '"b"}')), END]),
    "Nummer beginnt bei 1": ("openrouter/x", [calls(tc("c0", "read", A, index=1)), calls(tc("c1", "write", B, index=2)), END]),
    "ohne id": ("openrouter/x", [calls(tc(None, "read", A, index=0)), calls(tc(None, "write", B, index=1)), END]),
    "gleiche id": ("9rou/x", [calls(tc("s", "read", A, index=0)), calls(tc("s", "write", B, index=1)), END]),
    "neue id und Name in jedem Stueck": ("9rou/x", [
        calls(tc("a1", "read", '{"p":', index=0)), calls(tc("a2", "read", '"a"}', index=0)),
        calls(tc("b1", "write", '{"p":', index=1)), calls(tc("b2", "write", '"b"}', index=1)), END]),
    "GLM: Leerstueck am Ende": ("zglm/x", [
        calls(tc("c0", "read", A, index=0)), calls(tc("c1", "write", B, index=1)),
        calls({"id": "x", "function": {"name": None, "arguments": None}}), END]),
}


class Reading(Case):

    async def test_every_provider_shape_gives_the_same_two_calls(self):
        for title, (model, chunks) in SHAPES.items():
            with self.subTest(title):
                got, _ = await self.ask(model, chunks)
                self.assertEqual([("read", A), ("write", B)], [c[1:] for c in got])
                self.assertEqual(2, len({c[0] for c in got if c[0]}))
                self.assertEqual(1, len(self.provider.sent), "nicht noch einmal fragen")

    async def test_empty_piece_after_text_is_no_call(self):
        got, text = await self.ask("zglm/x", [ev({"content": "Fertig."}), calls({"id": None, "function": {
            "name": None, "arguments": None}}), ev({}, "stop")])
        self.assertEqual(([], "Fertig.", 1), (got, text, len(self.provider.sent)))

    async def test_calls_without_arguments(self):
        for title, args in (("null", None), ("leer", ""), ("Objekt", {})):
            tcs = [{"id": f"c{i}", "function": {"name": n, "arguments": args}, "index": i} for i, n in enumerate(NAMES)]
            for stream, reply in ((True, [calls(*tcs), END]), (False, whole(*tcs))):
                with self.subTest(title, stream=stream):
                    got, _ = await self.ask("openai/x", reply, stream=stream)
                    self.assertEqual([("c0", "read", "{}"), ("c1", "write", "{}")], got)
                    self.assertEqual(1, len(self.provider.sent))

    async def test_anthropic_call_without_arguments(self):
        got, _ = await self.ask("anthropic/x", [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read"}},
            {"type": "content_block_stop", "index": 0}, {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}])
        self.assertEqual([("toolu_1", "read", "{}")], got)

    async def test_litellm_bundled_calls_without_ids(self):
        def ns(value):
            if isinstance(value, dict):
                return SimpleNamespace(**{k: ns(v) for k, v in value.items()})
            return [ns(v) for v in value] if isinstance(value, list) else value

        async def acompletion(stream=False, **_):
            two = [{"id": None, "index": 0, "function": {"name": n, "arguments": a}} for n, a in (("read", A), ("write", B))]
            if not stream:
                return ns({"model": "x", "usage": None, "choices": [
                    {"message": {"content": None, "tool_calls": two}, "finish_reason": "tool_calls"}]})

            async def chunks():
                yield ns({"usage": None, "choices": [{"delta": {"content": None, "tool_calls": two}, "finish_reason": "tool_calls"}]})
            return chunks()
        adapter = LiteLLMFallbackAdapter()
        adapter._litellm = SimpleNamespace(acompletion=acompletion)
        got = (await adapter.complete(None, "", "x", [], TOOLS)).tool_calls
        self.assertEqual([("read", {"p": "a"}), ("write", {"p": "b"})], [(c.name, c.arguments) for c in got])
        self.assertEqual(2, len({c.id for c in got if c.id}))
        parts = [c.tool_call_delta async for c in adapter.stream(None, "", "x", [], TOOLS)]
        self.assertEqual([(0, "read", A), (1, "write", B)], [(d.index, d.name, d.arguments_delta) for d in parts])

    async def test_ids_when_not_streaming(self):
        got, _ = await self.ask("openai/x", whole(tc(None, "read", A), tc("s", "read", A), tc("s", "write", B)), stream=False)
        self.assertEqual(3, len({c[0] for c in got if c[0]}))

    async def test_cut_off_arguments_are_completed(self):
        head, rest = '{"p":"ab', 'cd"}'
        for title, answer in (("Rest", rest), ("alles noch einmal", '{"p":"abcd"}'), ("im Codezaun", f"```json\n{rest}\n```")):
            for stream in (True, False):
                first = [calls(tc("c0", "write", head, index=0)), ev({}, "length")] if stream else whole(
                    tc("c0", "write", head), finish="length")
                more = [ev({"content": answer}, "stop")] if stream else {"choices": [{"message": {"content": answer}}]}
                with self.subTest(title, stream=stream):
                    got, _ = await self.ask("openai/x", first, more, stream=stream)
                    self.assertEqual([("write", {"p": "abcd"})], [(c[1], json.loads(c[2])) for c in got])

    def test_cut_or_broken(self):
        for text, state in (('{}', "ok"), ('{"p":"a', "cut"), ('{"p":["a"', "cut"), ('{"p":"}', "cut"), ("", "cut"),
                            ('{"p": a}', "broken"), ("{'p': 'a'}", "broken")):
            with self.subTest(text):
                self.assertEqual(state, _args_state(text))
        self.assertEqual('{"p":"ab"}', _join_args('{"p":"a', 'b"}'))


class History(Case):
    CALL = {"id": "toolu_01ABC", "type": "function", "function": {"name": "read", "arguments": A}}

    def past(self, call=None, **extra):
        return [{"role": "system", "content": "S"}, {"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{**self.CALL, **(call or {})}], **extra},
                {"role": "tool", "tool_call_id": "toolu_01ABC", "content": "inhalt"},
                {"role": "system", "content": "spaet"}, {"role": "assistant", "content": "alt"},
                {"role": "system", "content": "noch spaeter"}, {"role": "user", "content": "weiter"}]

    async def sent(self, model, messages):
        await self.ask(model, [ev({"content": "ok"}, "stop")], messages=messages)
        return self.provider.sent[0]["messages"]

    async def test_mistral_rules(self):
        got = await self.sent("mistral/x", self.past())
        for before, m in zip(got, got[1:]):
            self.assertFalse(m["role"] == "system" and before["role"] != "system", "system mitten im Verlauf")
            self.assertFalse(m["role"] == "user" and before["role"] == "tool", "user direkt nach tool")
        call_id = got[2]["tool_calls"][0]["id"]
        self.assertRegex(call_id, r"^[a-zA-Z0-9]{9}$")
        self.assertEqual(call_id, got[3]["tool_call_id"])
        self.assertIn("inhalt", got[3]["content"])
        self.assertIn("spaet", got[3]["content"])
        self.assertIn("noch spaeter", str(got[4:]))

    async def test_signature_goes_back_to_gemini_and_to_nobody_else(self):
        extra = {"extra_content": {"google": {"thought_signature": "SIG=="}}}
        ran, answer, _ = await self.work("gemini/x", [calls(tc("c0", "read", A, **extra)), ev({}, "stop")], DONE)
        self.assertEqual(([("read", "a")], "fertig"), (ran, answer))
        call = next(m for m in self.provider.sent[1]["messages"] if m.get("tool_calls"))["tool_calls"][0]
        self.assertEqual(extra["extra_content"], call.get("extra_content"))
        self.assertNotIn("SIG==", str(await self.sent("openai/x", self.past(extra))))

    async def test_thoughts_go_back_to_deepseek_and_to_nobody_else(self):
        thought = [ev({"reasoning_content": "ich "}), ev({"reasoning_content": "denke"}), calls(tc("c0", "read", A, index=0)), END]
        for model, expected in (("deepseek/x", "ich denke"), ("zglm/x", None), ("openai/x", None)):
            with self.subTest(model):
                await self.work(model, thought, DONE)
                message = next(m for m in self.provider.sent[1]["messages"] if m.get("tool_calls"))
                self.assertEqual(expected, message.get("reasoning_content"))
        old = await self.sent("deepseek/x", self.past())
        self.assertTrue(all(m.get("reasoning_content") for m in old if m["role"] == "assistant"))

    async def test_cohere_address(self):
        await self.sent("cohere/x", self.past())
        self.assertEqual("https://api.cohere.ai/compatibility/v1/chat/completions", self.provider.urls[0])


class Running(Case):

    async def test_final_answer_beside_other_calls_runs_nothing_and_says_so(self):
        both = [tc("c0", "write", A, index=0), tc("c1", "final_answer", FINAL, index=1)]
        for stream, first, last in ((True, [calls(*both), END], DONE), (False, whole(*both), whole(tc("cf", "final_answer", FINAL)))):
            with self.subTest(stream=stream):
                ran, answer, events = await self.work("zglm/x", first, last, stream=stream)
                self.assertEqual(([], "fertig", 2), (ran, answer, len(self.provider.sent)))
                self.assertTrue(all(a.startswith("[not run]") for a in self.answers()))
                self.assertNotIn("write", [e.get("name") for e in events if e.get("type") == "tool_start"])

    async def test_refused_final_answer_is_answered(self):
        for title, args in (("ohne answer", '{"success":true}'), ("kaputt", '{"answer": x}')):
            with self.subTest(title):
                _, answer, _ = await self.work("zglm/x", [calls(tc("c0", "final_answer", args, index=0)), END], DONE)
                self.assertEqual("fertig", answer)
                self.assertTrue(self.answers()[0].startswith("[not run]"))

    async def test_broken_arguments_do_not_run(self):
        for title, broken in (("abgerissen", '{"p":"wich'), ("kein JSON", '{"p": wichtig}')):
            for stream in (True, False):
                two = [tc("c0", "write", broken, index=0), tc("c1", "read", B, index=1)]
                script = ([calls(*two), END], DONE) if stream else (whole(*two), whole(tc("cf", "final_answer", FINAL)))
                with self.subTest(title, stream=stream):
                    ran, _, _ = await self.work("zglm/x", *script, stream=stream)
                    self.assertEqual([("read", "b")], ran)
                    self.assertIn("Invalid JSON", self.answers()[0])

    def shift(self, *more, stream=True):
        focus = tc("cs", "shift_focus", '{"summary_of_achievements":"a gelesen","next_objective":"b schreiben"}', index=0)
        return [calls(focus, *more), END] if stream else whole(focus, *more)

    async def test_shift_focus_clears_the_history_and_the_run_goes_on(self):
        for model, stream, pieces in (("zglm/x", True, True), ("zglm/x", False, False), ("ollama/x", True, False)):
            say = (lambda c: [calls(c), END]) if pieces else whole
            with self.subTest(model=model, stream=stream):
                ran, answer, _ = await self.work(model, say(tc("c0", "read", A, index=0)), self.shift(stream=pieces),
                                                 say(tc("c1", "write", B, index=0)), say(tc("cf", "final_answer", FINAL, index=0)),
                                                 stream=stream)
                self.assertEqual(([("read", "a"), ("write", "b")], "fertig"), (ran, answer))
                self.assertIn("Fokus erfolgreich gewechselt", self.answers(2)[0])
                before, after = (self.provider.sent[i]["messages"] for i in (1, 2))
                self.assertIn("inhalt", str(before))
                self.assertNotIn("inhalt", str([m for m in after if m["role"] == "tool"]))
                ids = {c["id"] for m in after for c in m.get("tool_calls") or []}
                self.assertEqual(ids, {m["tool_call_id"] for m in after if m["role"] == "tool"})
                for text in ("a gelesen", "b schreiben", "Auftrag: aufgabe"):
                    self.assertIn(text, str([m for m in after if m["role"] != "assistant"]))

    async def test_shift_focus_beside_other_calls_runs_nothing(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                last = DONE if stream else whole(tc("cf", "final_answer", FINAL))
                ran, answer, _ = await self.work("zglm/x", self.shift(tc("c1", "write", B, index=1), stream=stream), last, stream=stream)
                self.assertEqual(([], "fertig"), (ran, answer))
                self.assertTrue(all(a.startswith("[not run]") and "shift_focus ALONE" in a for a in self.answers()))

    async def test_shift_focus_does_not_keep_a_run_alive_forever(self):
        await self.work("zglm/x", *[self.shift() for _ in range(90)])
        self.assertLess(len(self.provider.sent), 4 + 5 * 10 + 5)

    async def test_finished_calls_are_not_asked_for_again(self):
        two = [calls(tc("c0", "write", A, index=0)), calls(tc("c1", "write", B, index=1))]
        for title, first in (("finish=length", [*two, ev({}, "length")]),
                             ("offener Codezaun", [ev({"content": "So:\n```py\n"}), *two, END])):
            with self.subTest(title):
                ran, _, _ = await self.work("zglm/x", first, DONE)
                self.assertEqual([("write", "a"), ("write", "b")], ran)
                self.assertEqual(2, len(self.provider.sent))


class Page(Case):
    EXAMPLE = 'So:\n```json\n[{"name": "final_answer", "args": {"answer": "falsch"}}]\n```'

    async def reply(self, *chunks):
        parts = [p async for p in FlowAgentLLM(self.agent("zglm/x", [list(chunks)])).stream([{"role": "user", "content": "x"}], TOOLS)]
        text = "".join(p for p in parts if isinstance(p, str))
        return text, [c for p in parts if isinstance(p, Reply) for c in p.calls]

    async def test_text_never_becomes_a_call(self):
        for text in (self.EXAMPLE, "```json\n[1,2]\n```"):
            with self.subTest(text):
                shown, got = await self.reply(ev({"content": text}), calls(tc("c0", "read", A, index=0)), END)
                self.assertEqual((text, [("read", {"p": "a"})]), (shown, [(c.name, c.args) for c in got]))
                self.assertEqual(text, await self.run_engine(text))

    async def test_completed_arguments_are_not_shown_as_text(self):
        agent = self.agent("zglm/x", [[ev({"content": "Los."}), calls(tc("c0", "write", '{"p":"ab', index=0)), ev({}, "length")],
                                      [ev({"content": 'cd"}'}, "stop")]])
        parts = [p async for p in FlowAgentLLM(agent).stream([{"role": "user", "content": "x"}], TOOLS)]
        self.assertEqual(["Los."], parts[:-1])
        self.assertEqual([{"p": "abcd"}], [c.args for c in parts[-1].calls])

    async def test_argument_may_contain_a_code_fence(self):
        code = "x = [1]```"
        _, got = await self.reply(calls(tc("c0", "write", json.dumps({"p": code}), index=0)), END)
        self.assertEqual([{"p": code}], [c.args for c in got])

    async def test_broken_arguments_do_not_run(self):
        _, got = await self.reply(calls(tc("c0", "final_answer", '{"answer": x}', index=0), tc("c1", "read", B, index=1)), END)
        self.assertEqual([True, False], [bool(c.error) for c in got])
        self.llm = ScriptedLLM([Reply(calls=got[:1]), Reply("gut")])
        self.assertEqual("gut", await self.run_engine(None))
        self.assertIn("did not run", str(self.llm.calls[1]))

    async def run_engine(self, text):
        llm = self.llm if text is None else ScriptedLLM(stream_chunks=[[text]])
        engine = PageEngine(Path(tempfile.mkdtemp(dir=self.dir)), llm)
        events = [e async for e in engine.stream("q", "s")]
        await asyncio.sleep(0)
        return next(e["answer"] for e in events if e["type"] == "final_answer")


if __name__ == "__main__":
    unittest.main()
