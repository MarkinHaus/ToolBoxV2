"""The start of every request stays the same, so that the provider's prompt cache is used,
and the hit rate reaches icli, icli2 and the Isaa UI.

Real FlowAgent, engine, router and adapters; only the HTTP session is replaced (see test_context_load).

Run: python -m pytest toolboxv2/tests/test_isaa/test_base/test_agent/test_prompt_cache.py -v
"""
import asyncio
import json
import unittest
from types import SimpleNamespace

from toolboxv2.mods.isaa.base.llm_router.adapters.anthropic import AnthropicAdapter
from toolboxv2.mods.isaa.base.llm_router.adapters.minimax import MiniMaxAdapter
from toolboxv2.mods.isaa.base.llm_router.adapters.openai_compat import OpenAICompatAdapter
from toolboxv2.mods.isaa.base.llm_router.cache_control import inject_cache_breakpoints
from toolboxv2.mods.isaa.base.llm_router.tool_calls import late_system_as_user
from toolboxv2.tests.test_isaa.test_base.test_agent.test_context_load import (
    FINAL, TEST_TIMEOUT_S, FakeProviderHttp, _anthropic_side, _ContextLoadBase, anthropic_sse, oai, oai_sse,
)

CHANGING = "--- DYNAMIC TOOL SLOTS"


def _write(i):
    return {"id": f"call_w{i}", "name": "vfs_shell", "args": {"reason": "test", "command": f"write /global/n{i}.md Notiz {i}"}}


class Http(FakeProviderHttp):
    """Structured side calls also send a tool to Anthropic; they must not take the agent's answers."""

    def __init__(self, scripted, side):
        super().__init__(scripted, side)
        self.agent_calls = []

    def post(self, url, json=None, headers=None):
        if "final_answer" in str(json.get("tools")):
            self.agent_calls.append(json)
            return super().post(url, json, headers)
        return super().post(url, {**json, "tools": None}, headers)


def _blocks(payload):
    """[(text without marker, marked?)] in the order Anthropic caches: tools, system, messages."""
    system = payload.get("system") or []
    parts = [("tool", t) for t in payload.get("tools", [])]
    parts += [("system", b) for b in ([{"type": "text", "text": system}] if isinstance(system, str) else system)]
    for m in payload["messages"]:
        content = m["content"]
        parts += [(m["role"], b) for b in ([{"type": "text", "text": content}] if isinstance(content, str) else content)]
    return [(role + json.dumps({k: v for k, v in b.items() if k != "cache_control"}, sort_keys=True), "cache_control" in b)
            for role, b in parts]


class PromptCacheRun(_ContextLoadBase):

    async def run_agent(self, prefix, adapter, answers, side=None):
        http = Http(answers, side)
        agent = self.make_agent(prefix, adapter, http)

        async def collect():
            return [c async for c in agent.a_stream("Schreibe Notizen", session_id=self._testMethodName)]
        chunks = await asyncio.wait_for(collect(), TEST_TIMEOUT_S)
        return http.agent_calls, chunks

    async def test_anthropic_finds_the_history_of_the_request_before(self):
        answers = [lambda _s, i=i: anthropic_sse([_write(i)], 100, 900, 0) for i in range(4)]
        answers.append(lambda _s: anthropic_sse([FINAL], 100, 900, 0))
        sent, _ = await self.run_agent("anthropic", AnthropicAdapter(base_url="http://provider.invalid"),
                                       answers, side=_anthropic_side)
        self.assertEqual(len(sent), 5)
        requests = [_blocks(p) for p in sent]
        for n, blocks in enumerate(requests):
            marks = [i for i, (_, marked) in enumerate(blocks) if marked]
            self.assertLessEqual(len(marks), 4)
            changing = [i for i, (text, _) in enumerate(blocks) if CHANGING in text and not text.startswith("tool")]
            self.assertLess(marks[-1], changing[-1], "the changing block must not be cached")
        for before, now in zip(requests[1:], requests[2:]):
            end = max(i for i, (_, marked) in enumerate(before) if marked) + 1
            self.assertEqual([t for t, _ in before[:end]], [t for t, _ in now[:end]])
            self.assertTrue(now[end - 1][1], "a marker where the request before ended")
            self.assertIn("tool_result", before[end - 1][0])

    async def test_anthropic_gets_tool_results_first(self):
        sent, _ = await self.run_agent("anthropic", AnthropicAdapter(base_url="http://provider.invalid"), [
            lambda _s: anthropic_sse([_write(1), _write(2)], 100, 0, 0),
            lambda _s: anthropic_sse([FINAL], 100, 0, 0)], side=_anthropic_side)
        messages = sent[1]["messages"]
        at = next(i for i, m in enumerate(messages) if m["role"] == "assistant" and any(
            b["type"] == "tool_use" for b in m["content"]))
        self.assertEqual([b["type"] for b in messages[at + 1]["content"]], ["tool_result", "tool_result"])
        self.assertTrue(messages[-1]["content"].startswith("[System]\n" + CHANGING))

    async def test_minimax_keeps_the_start_of_the_request(self):
        sent, _ = await self.run_agent("minimax", MiniMaxAdapter("http://provider.invalid/v1"),
                                       [oai(tool_calls=[_write(i)]) for i in range(3)] + [oai(tool_calls=[FINAL])])
        self.assertEqual(len(sent), 4)
        for before, now in zip(sent[1:], sent[2:]):
            self.assertEqual([m["role"] for m in now["messages"]].count("system"), 1)
            self.assertIn(CHANGING, before["messages"][-1]["content"])
            self.assertEqual(before["messages"][:-1], now["messages"][:len(before["messages"]) - 1])

    async def test_hit_rate_of_run_and_last_call(self):
        _, chunks = await self.run_agent("anthropic", AnthropicAdapter(base_url="http://provider.invalid"), [
            lambda _s: anthropic_sse([_write(1)], 200, 0, 800),
            lambda _s: anthropic_sse([_write(2)], 100, 900, 0),
            lambda _s: anthropic_sse([FINAL], 100, 900, 0)], side=_anthropic_side)
        rates = {c["iter"]: (c["cache_pct"], c["cache_last_pct"]) for c in chunks if c["type"] == "tool_result"}
        self.assertEqual({k: rates[k] for k in (1, 2)}, {1: (0, 0), 2: (45, 90)})
        overview = await self._agents[0].context_overview(self._testMethodName, print_visual=False)
        self.assertEqual(overview["cache"]["cache_pct"], 60)
        self.assertEqual({k: v for k, v in chunks[-1].items() if k.startswith("cache_")},
                         {"cache_pct": 60, "cache_last_pct": 90, "cache_read": 1800, "cache_total": 3000})

    async def test_cached_tokens_are_part_of_the_prompt_at_openai(self):
        def answer(_s):
            kind, lines = oai_sse(tool_calls=[FINAL])
            usage = {"prompt_tokens": 1000, "completion_tokens": 5, "total_tokens": 1005,
                     "prompt_tokens_details": {"cached_tokens": 750}}
            return kind, [*lines[:-1], "data: " + json.dumps({"choices": [], "usage": usage}), lines[-1]]
        _, chunks = await self.run_agent("tstoai", OpenAICompatAdapter("http://provider.invalid/v1"), [answer])
        self.assertEqual((chunks[-1]["cache_pct"], chunks[-1]["cache_total"]), (75, 1000))

    async def test_nothing_reported_is_not_zero(self):
        _, chunks = await self.run_agent("tstoai", OpenAICompatAdapter("http://provider.invalid/v1"),
                                         [oai(tool_calls=[FINAL], usage=(1000, 5))])
        self.assertFalse([c for c in chunks if "cache_pct" in c])

    async def test_continued_answers_count_too(self):
        def cut(_s):
            kind, lines = oai_sse(content="Teil eins ist noch nicht fertig ")
            usage = {"prompt_tokens": 1000, "completion_tokens": 5, "total_tokens": 1005,
                     "prompt_tokens_details": {"cached_tokens": 0}}
            lines = [ln.replace('"stop"', '"length"') for ln in lines]
            return kind, [*lines[:-1], "data: " + json.dumps({"choices": [], "usage": usage}), lines[-1]]

        def rest(_s):
            kind, lines = oai_sse(tool_calls=[FINAL])
            usage = {"prompt_tokens": 1000, "completion_tokens": 5, "total_tokens": 1005,
                     "prompt_tokens_details": {"cached_tokens": 1000}}
            return kind, [*lines[:-1], "data: " + json.dumps({"choices": [], "usage": usage}), lines[-1]]
        _, chunks = await self.run_agent("tstoai", OpenAICompatAdapter("http://provider.invalid/v1"), [cut, rest])
        self.assertEqual((chunks[-1]["cache_pct"], chunks[-1]["cache_total"]), (50, 2000))


class Messages(unittest.TestCase):

    def test_text_between_parallel_results_comes_after_them(self):
        call = {"role": "assistant", "content": None, "tool_calls": [
            {"id": i, "function": {"name": "f", "arguments": "{}"}} for i in "ab"]}
        messages = [{"role": "system", "content": "fest"}, {"role": "system", "content": "auch fest"},
                    {"role": "user", "content": "los"}, call,
                    {"role": "tool", "tool_call_id": "a", "content": "1"}, {"role": "system", "content": "Achtung"},
                    {"role": "tool", "tool_call_id": "b", "content": "2"}, {"role": "system", "content": " "},
                    {"role": "assistant", "content": "gut"}]
        self.assertEqual([(m["role"], m["content"]) for m in late_system_as_user(messages)], [
            ("system", "fest"), ("system", "auch fest"), ("user", "los"), ("assistant", None),
            ("tool", "1"), ("tool", "2"), ("user", "[System]\nAchtung"), ("assistant", "gut")])
        self.assertEqual([m["role"] for m in MiniMaxAdapter()._sanitize_messages(messages)],
                         ["system", "user", "assistant", "tool", "tool", "user", "assistant"])

    def test_markers_change_neither_the_input_nor_other_providers(self):
        messages = [{"role": "system", "content": "x" * 4000}, {"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b"}, {"role": "system", "content": "neu"},
                    {"role": "user", "content": "c"}]
        copy = json.loads(json.dumps(messages))
        marked, _ = inject_cache_breakpoints(messages, None, "anthropic")
        self.assertEqual(messages, copy)
        self.assertEqual([i for i, m in enumerate(marked) if "cache_control" in m], [0, 1, 2])
        self.assertIs(inject_cache_breakpoints(messages, None, "openrouter")[0], messages)

    def test_no_marker_on_empty_text(self):
        for content in ("", " ", None):
            payload = AnthropicAdapter().build_payload("m", [
                {"role": "user", "content": content, "cache_control": {"type": "ephemeral"}}], None)
            self.assertNotIn("cache_control", json.dumps(payload))


class Displays(unittest.TestCase):
    CHUNK = {"type": "status", "agent": "self", "iter": 2, "max_iter": 9, "tokens_used": 10, "tokens_max": 100,
             "cache_pct": 74, "cache_last_pct": 91, "cache_read": 740, "cache_total": 1000}

    def _view(self, *chunks):
        from toolboxv2.flows.isaa.icli import TaskView, ingest_chunk
        view = TaskView(task_id="t1", agent_name="self", query="q")
        for c in chunks:
            ingest_chunk(view, c)
        return view

    @staticmethod
    def _toolbar(view):
        from toolboxv2.flows.isaa.icli import render_footer_toolbar
        return "".join(part[1] for part in render_footer_toolbar({"t1": view}, "t1"))

    def test_icli(self):
        self.assertIn(" 10% cache  74% ", self._toolbar(self._view(self.CHUNK)))
        sub = {**self.CHUNK, "_sub_agent_id": "sub_1", "cache_read": 10}
        self.assertIn("cache  74%", self._toolbar(self._view(self.CHUNK, sub)))
        silent = {k: v for k, v in self.CHUNK.items() if not k.startswith("cache")}
        self.assertNotIn("cache", self._toolbar(self._view(silent)))

    def test_icli_overlay(self):
        from toolboxv2.flows.isaa.task_overlay import TaskOverlay
        view = self._view(self.CHUNK)
        text = "".join(p[1] for p in TaskOverlay._render_stats(type("O", (), {"_depth": 1})(), view))
        self.assertIn("tok 10/100 (10%)  cache 74% (last 91%)", text)

    def test_isaa_ui(self):
        from toolboxv2.mods.isaa.ui.stream_bridge import RunningStream, StreamBridge
        run = RunningStream(chat_id="c", agent_name="self")
        self.assertIsNone(run.cache_pct)
        run.observe("status", self.CHUNK)
        bridge = SimpleNamespace(_running={"c": run}, is_running=lambda _c: True)
        live = StreamBridge.live(bridge, "c")
        self.assertEqual((live["cache_pct"], live["cache_last_pct"]), (74, 91))

    def test_icli2_footer(self):
        from toolboxv2.mods.isaa.extras.icli2.app import ICli2
        from toolboxv2.mods.isaa.extras.icli2.engine import Engine
        cached = self.CHUNK

        class Backend:
            def attach(self, spawn):
                pass

            async def boot(self):
                return {"agent": "self", "session": "s", "model": "m", "complex_model": "m", "mounts": 0, "user": "",
                        "features": [], "history": []}

            async def is_running(self, *_):
                return False

            async def stream(self, agent, session, query):
                yield {**cached, "_sub_agent_id": "sub_1", "cache_pct": 1}
                yield cached if query == "mit" else {k: v for k, v in cached.items() if not k.startswith("cache")}
                yield {"type": "done", "success": True}

            def __getattr__(self, name):
                async def nothing(*a, **k):
                    return {}
                return nothing

        async def run():
            engine = Engine(Backend())
            engine.start()
            app = ICli2(engine)
            seen = []
            async with app.run_test(size=(120, 24)) as pilot:
                await wait(pilot, lambda: app.ready)
                for word, sign in (("mit", lambda: app.cache_pct == 74), ("ohne", lambda: app.cache_pct is None)):
                    await pilot.press(*word, "enter")
                    await wait(pilot, sign)
                    await pilot.pause(0.3)
                    seen.append(app.w_foot.render().plain)
            return seen

        async def wait(pilot, ready):
            for _ in range(100):
                if ready():
                    return
                await pilot.pause(0.05)
            self.fail("nothing arrived")
        with_cache, without = asyncio.run(run())
        self.assertIn("tok · Cache 74 %", with_cache)
        self.assertIn(" tok", without)
        self.assertNotIn("Cache", without)

    def test_icli2_context_list(self):
        from toolboxv2.mods.isaa.extras.icli2.backend import IsaaBackend
        overview = {"t_effective": 10, "limit": 100, "cache": {k: v for k, v in self.CHUNK.items() if k.startswith("cache")}}

        async def agent():
            async def context_overview(*a, **k):
                return overview
            return SimpleNamespace(context_overview=context_overview)
        host = SimpleNamespace(_agent=agent, session="s")
        _, rows = asyncio.run(IsaaBackend._rows_context(host))
        text = "\n".join(r["label"] for r in rows)
        self.assertIn("74 % aus dem Cache gelesen\nletzter Aufruf 91 %\n0.7k von 1.0k gelesenen Tokens", text)
        overview["cache"] = {}
        _, rows = asyncio.run(IsaaBackend._rows_context(host))
        self.assertNotIn("Cache", str(rows))


if __name__ == "__main__":
    unittest.main()
