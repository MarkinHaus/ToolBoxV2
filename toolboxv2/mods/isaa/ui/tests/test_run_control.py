"""Run control of the chat: pause/resume, step limit, steering, rollback, live state and /live.

Real StreamBridge, FlowAgent, engine and VFS; only the LLM (MockRouter) and the embedding are replaced."""
from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from toolboxv2 import get_app
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent, MockRouter
from toolboxv2.mods.isaa.base.Agent.sub_agent import sub_agent_log_root
from toolboxv2.mods.isaa.base.Agent.types import AgentModelData
from toolboxv2.mods.isaa.ui.chat_store import ChatStore
from toolboxv2.mods.isaa.ui.routes import chats as chats_routes, live as live_routes
from toolboxv2.mods.isaa.ui.stream_bridge import BridgeBroadcaster, StreamBridge


async def _embed(texts, dimensions=256, **_):
    return np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                     .random(dimensions, dtype=np.float32) for t in texts])


def tc(tool, **args):
    return {"tool_calls": [{"name": tool, "arguments": args}]}


def fin(answer):
    return tc("final_answer", answer=answer, success=True)


def shell(cmd):
    return tc("vfs_shell", reason="test", command=cmd)


class Router(MockRouter):
    """Plays `steps`; a step may be an async function that acts during the model call."""

    def __init__(self):
        super().__init__([])
        self.steps, self.seen = [], []

    async def stream(self, *, messages=None, tools=None, **kw):
        self.seen.append([dict(m) for m in messages])
        step = self.steps.pop(0) if self.steps else fin("fertig")
        if inspect.isfunction(step):
            step = await step()
        self.queue.append(step)
        async for chunk in super().stream(**kw):
            yield chunk

    async def complete(self, **kw):
        self.queue.append("Zusammenfassung")
        return await super().complete(**kw)


class Isaa:
    def __init__(self, name, agent):
        self.agent, self.config = agent, {f"agent-instance-{name}": agent}

    async def get_agent(self, name):
        return self.agent


class App:
    """Collects the handlers of a route module."""

    def __init__(self):
        self.routes = {}

    def __getattr__(self, method):
        def route(path):
            def add(fn):
                self.routes[method.upper(), path] = fn
                return fn
            return add
        return route


def request(body=None, **query):
    return SimpleNamespace(json_data=body, query_params={k: [str(v)] for k, v in query.items()})


class Base(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        get_app().get_mod("isaa")
        patches = [patch.dict(os.environ, {"AGENT_NARRATOR_ENABLED": "false"})]
        patches += [patch.object(m, "litellm_embed", _embed) for m in list(sys.modules.values())
                    if getattr(m, "litellm_embed", None) is not None]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.name = f"rc_{uuid.uuid4().hex[:8]}"
        self.agent = FlowAgent(AgentModelData(
            name=self.name, fast_llm_model="openrouter/mock/mock", complex_llm_model="openrouter/mock/mock",
            enable_docker=False, enable_lsp=False), auto_load_checkpoint=False)
        self.router = self.agent._router = Router()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = ChatStore(tmp.name)
        self.chat = self.store.create(agent=self.name).chat_id
        self.sent = []

        async def send(chat_id, frame):
            self.sent.append(frame)
        self.send = send
        self.isaa = Isaa(self.name, self.agent)
        self.bridge = StreamBridge(self.isaa, self.store, BridgeBroadcaster(send=send))
        self.app = App()
        for module in (live_routes, chats_routes):
            module.register(self.app, {"store": self.store, "bridge": self.bridge, "isaa": self.isaa})

    # -- helpers ------------------------------------------------------------
    def restart(self):
        """New process: same files, nothing in memory."""
        self.agent = FlowAgent(AgentModelData(
            name=self.name, fast_llm_model="openrouter/mock/mock", complex_llm_model="openrouter/mock/mock",
            enable_docker=False, enable_lsp=False), auto_load_checkpoint=False)
        self.agent._router = self.router
        self.isaa.agent = self.isaa.config[f"agent-instance-{self.name}"] = self.agent
        self.bridge = StreamBridge(self.isaa, self.store, BridgeBroadcaster(send=self.send))

    async def idle(self):
        for _ in range(1000):
            if not self.bridge.is_running(self.chat):
                return
            await asyncio.sleep(0.01)
        self.fail("the run does not end")

    async def say(self, text):
        self.assertTrue(await self.bridge.start(self.chat, self.name, text))
        await self.idle()

    def frames(self, *kinds):
        return [f for f in self.store.read_all(self.chat) if not kinds or f["type"] in kinds]

    def during(self, action, then):
        """A step: await action() while the model is "thinking", then answer `then`."""
        async def step():
            await action()
            return then
        return step

    @property
    def engine(self):
        return self.agent._get_execution_engine()

    def session(self):
        return self.agent.session_manager.get(self.chat)

    async def get_live(self, load=0):
        return await self.app.routes["GET", "/api/chats/{chat_id}/live"](self.chat, request(load=load))


class SubAgentFrames(Base):

    async def test_chunks_of_a_sub_agent_neither_reach_the_chat_nor_end_the_run(self):
        sub = {"_sub_agent_id": "sub_1", "run_id": "other", "iter": 9}

        async def a_stream(query, session_id):
            yield {"type": "iteration_start", "iter": 1, "run_id": "main"}
            yield {**sub, "type": "content", "chunk": "from the sub"}
            yield {**sub, "type": "max_iterations", "answer": "sub limit"}
            yield {**sub, "type": "final_answer", "answer": "sub answer"}
            yield {"type": "content", "chunk": "from the main", "iter": 1}
            yield {"type": "final_answer", "answer": "from the main", "iter": 1}
        self.agent.a_stream = a_stream

        rs = await self.bridge.run_and_wait(self.chat, self.name, "go")

        self.assertEqual(("done", "from the main"), (rs.status, rs.answer))
        self.assertNotIn("sub", str([f for f in self.frames() if f["type"] != "user_msg"]))
        self.assertEqual(["done"], [f["type"] for f in self.frames("done", "max_iterations")])


class PauseAndResume(Base):

    async def test_pause_then_resume_goes_on_with_the_same_run(self):
        self.router.steps = [self.during(lambda: self.bridge.pause(self.chat), shell("echo MARKE")),
                             fin("weiter gemacht")]
        await self.say("arbeite")

        self.assertIn({"type": "pausing"}, self.sent)
        self.assertEqual([], self.frames("pausing"))
        state = self.bridge.resumable(self.chat)
        self.assertEqual(("paused", 1), (state["reason"], state["iteration"]))
        self.assertEqual(state, (await self.get_live())["resumable"])

        first, second = await self.bridge.resume(self.chat), await self.bridge.resume(self.chat)
        await self.idle()

        self.assertEqual((True, False), (first, second), "a double click starts one run")
        self.assertEqual(["paused"], [f["reason"] for f in self.frames("resumed")])
        self.assertEqual(1, len(self.frames("user_msg")))
        self.assertEqual(state["run_id"], self.frames("final_answer")[0]["run_id"])
        self.assertIn("MARKE", str(self.router.seen[-1]), "the resumed call knows the tool result")
        self.assertIsNone(self.bridge.resumable(self.chat))

    async def test_step_limit_then_resume(self):
        self.agent.a_stream = functools.partial(self.agent.a_stream, max_iterations=2)
        self.router.steps = [shell("echo eins"), shell("echo zwei")]
        await self.say("arbeite")

        self.assertEqual(1, len(self.frames("max_iterations")))
        self.assertEqual("done", self.frames()[-1]["type"], "the engine sends done behind the limit")
        self.assertEqual("max_iterations", self.bridge.resumable(self.chat)["reason"])
        self.isaa.config.clear()  # agent not loaded: the frames say it
        self.assertEqual("max_iterations", self.bridge.resumable(self.chat)["reason"])
        self.isaa.config[f"agent-instance-{self.name}"] = self.agent

        self.router.steps = [fin("jetzt fertig")]
        self.assertTrue(await self.bridge.resume(self.chat))
        await self.idle()

        self.assertEqual(["max_iterations"], [f["reason"] for f in self.frames("resumed")])
        self.assertEqual("jetzt fertig", self.frames("final_answer")[-1]["answer"])
        self.assertIsNone(self.bridge.resumable(self.chat))

    async def test_resume_after_a_restart(self):
        for reason in ("paused", "max_iterations"):
            with self.subTest(reason):
                self.chat = self.store.create(agent=self.name).chat_id
                stop = {"paused": self.during(lambda: self.bridge.pause(self.chat), shell("echo MARKE")),
                        "max_iterations": shell("echo MARKE")}[reason]
                self.router.steps = [stop]
                with patch.object(self.agent, "a_stream",
                                  functools.partial(self.agent.a_stream, max_iterations=1 if reason != "paused" else 30)):
                    await self.say("arbeite")
                await self.engine.wait_all_pending_finalizes()

                self.restart()
                self.assertEqual(reason, self.bridge.resumable(self.chat)["reason"])
                self.router.steps = [fin("nach dem Neustart")]
                self.assertTrue(await self.bridge.resume(self.chat))
                await self.idle()

                self.assertEqual("nach dem Neustart", self.frames("final_answer")[-1]["answer"])
                self.assertIn("MARKE", str(self.router.seen[-1]))
                await self.engine.wait_all_pending_finalizes()
                self.restart()
                self.assertIsNone(self.bridge.resumable(self.chat), "it is finished now")

    async def test_a_finished_run_cannot_be_resumed(self):
        await self.say("kurz")
        self.assertIsNone(self.bridge.resumable(self.chat))

        await self.bridge.resume(self.chat)
        await self.idle()

        self.assertIn({"type": "notice", "code": "not_resumable"}, self.sent)
        self.assertEqual([], self.frames("resumed", "notice"))
        self.assertEqual(1, len(self.router.seen))


class Steering(Base):

    def hint(self, text):
        return lambda: self.bridge.steer(self.chat, text)

    async def test_a_hint_is_in_the_next_model_call_behind_the_tool_result(self):
        self.router.steps = [self.during(self.hint("HINWEIS"), shell("echo eins")), fin("ok")]
        await self.say("arbeite")

        roles = [(m["role"], str(m.get("content"))) for m in self.router.seen[1]]
        at = roles.index(("user", "[STEERING] HINWEIS"))
        self.assertLess(max(i for i, (role, _) in enumerate(roles) if role == "tool"), at)
        self.assertEqual(["HINWEIS"], [f["text"] for f in self.frames("steering")])
        self.assertEqual(1, len(self.frames("user_msg")))

    async def test_a_hint_before_the_engine_has_a_context_is_not_lost(self):
        self.router.steps = [fin("ok")]
        await self.bridge.start(self.chat, self.name, "arbeite")
        self.assertTrue(await self.bridge.steer(self.chat, "SOFORT"))
        await self.idle()

        self.assertIn("[STEERING] SOFORT", [m.get("content") for m in self.router.seen[0]])
        self.assertEqual(1, len(self.router.seen))

    async def test_a_hint_that_came_too_late_is_the_next_message(self):
        self.router.steps = [self.during(self.hint("ZU SPAET"), fin("erste")), fin("zweite")]
        await self.say("arbeite")

        self.assertEqual([("arbeite", None), ("ZU SPAET", "steering")],
                         [(f["text"], f.get("source")) for f in self.frames("user_msg")])
        self.assertEqual(["erste", "zweite"], [f["answer"] for f in self.frames("final_answer")])

    async def test_a_hint_of_a_paused_run_goes_with_the_resume(self):
        async def hint_and_pause():
            await self.bridge.pause(self.chat)
            await self.bridge.steer(self.chat, "SPAETER")
        self.router.steps = [self.during(hint_and_pause, shell("echo eins")), fin("ok")]
        await self.say("arbeite")
        self.assertEqual(1, len(self.router.seen), "a paused run makes no further call")

        await self.bridge.resume(self.chat)
        await self.idle()

        self.assertIn("[STEERING] SPAETER", [m.get("content") for m in self.router.seen[1]])
        self.assertEqual(1, len(self.frames("user_msg")))

    async def test_no_run_nothing_to_steer(self):
        self.assertFalse(await self.bridge.steer(self.chat, "x"))


class LiveState(Base):

    async def test_live_shows_this_chats_run(self):
        seen = []

        async def look():
            await self.bridge.steer(self.chat, "x")
            seen.append(await self.get_live())
        self.router.steps = [shell("echo eins"), self.during(look, fin("ok"))]
        await self.say("arbeite")

        live = seen[0]["live"]
        self.assertTrue(seen[0]["running"])
        self.assertEqual(("thinking", 2, 1), (live["phase"], live["iteration"], live["steering_waiting"]))
        self.assertGreater(live["tokens_max"], 0)
        self.assertGreater(live["context_pct"], 0)
        self.assertIsNone((await self.get_live())["live"])

    async def test_refused_answer_because_of_open_notes_is_shown(self):
        self.engine.notes_gate = True
        self.router.steps = [
            shell("mkdir -p /notes/job"),
            shell("echo '- [ ] offener Punkt' > /notes/job/checklist.md"),
            tc("vfs_view", path="/notes/job/checklist.md"),
            shell("echo vier"), shell("echo fuenf"), shell("echo sechs"),
            fin("erstmal"), fin("trotzdem"),
        ]
        await self.say("arbeite")

        warnings = [f for f in self.frames("warning") if f.get("reason") == "notes_gate"]
        self.assertEqual([["offener Punkt"]], [f["open_items"] for f in warnings])
        self.assertIn("checklist", warnings[0]["message"])


    async def test_the_notes_of_another_chat_do_not_hold_back_the_answer(self):
        self.engine.notes_gate = True
        other = self.store.create(agent=self.name).chat_id

        async def busy_elsewhere():                     # another chat runs while this one works; it has open items
            await self.bridge.start(other, self.name, "anderer")
            while self.bridge.is_running(other):
                await asyncio.sleep(0.01)
            vfs = (await self.agent.session_manager.get_or_create(other)).vfs
            vfs.mkdir("/notes/fremd", parents=True)
            vfs.create("/notes/fremd/checklist.md", "- [ ] fremder Punkt")
            vfs.open("/notes/fremd/checklist.md")
        self.router.steps = [shell(f"echo {i}") for i in range(6)] + [
            self.during(busy_elsewhere, fin("meine Antwort"))]
        await self.say("arbeite")

        self.assertEqual("meine Antwort", self.frames("final_answer")[-1]["answer"])
        self.assertEqual([], [f for f in self.frames("warning") if f.get("reason") == "notes_gate"])


class Rollback(Base):

    async def two_turns(self):
        self.router.steps = [fin("ANTWORT-EINS")]
        await self.say("FRAGE-EINS")
        self.session().vfs.create("/keep.txt", "alt")
        self.router.steps = [shell("echo neu > /keep.txt"), shell("echo x > /new.txt"), fin("ANTWORT-ZWEI")]
        await self.say("FRAGE-ZWEI")
        await self.engine.wait_all_pending_finalizes()
        self.assertIn("neu", self.session().vfs.read("/keep.txt")["content"])
        frames = self.frames()
        start = [i for i, f in enumerate(frames) if f["type"] == "user_msg"][1]
        return next(f["step_id"] for f in frames[start:] if f["type"] == "iteration_start")

    async def test_rollback_restores_files_and_history_and_the_next_run_is_fresh(self):
        step = await self.two_turns()

        result = await self.bridge.rollback(self.chat, step)

        vfs = self.session().vfs
        self.assertEqual("alt", vfs.read("/keep.txt")["content"])
        self.assertFalse(vfs.read("/new.txt")["success"])
        self.assertEqual((2, [], True), (result["files_reverted"], result["files_failed"], result["memory"]))
        self.assertEqual("rollback_done", self.sent[-1]["type"])
        history = self.session().get_history()
        self.assertEqual([("user", "FRAGE-EINS"), ("assistant", "ANTWORT-EINS"), ("user", "FRAGE-ZWEI")],
                         [(m["role"], m["content"]) for m in history])

        await self.say("FRAGE-DREI")
        told = str(self.router.seen[-1])                # with the hits of the long-term memory
        self.assertIn("ANTWORT-EINS", told)
        self.assertNotIn("ANTWORT-ZWEI", told)
        self.assertNotIn("echo neu", told, "the old run was resumed")
        again = await self.bridge.rollback(self.chat, self.frames("iteration_start")[0]["step_id"])
        self.assertEqual(1, again["files_reverted"], "only /keep.txt: reverted changes are not applied twice")

    async def test_rollback_after_a_restart_reports_that_files_stay(self):
        step = await self.two_turns()
        self.bridge._marks.clear()

        result = await self.app.routes["POST", "/api/chats/{chat_id}/rollback"](
            self.chat, request({"step_id": step}))

        self.assertIsNone(result["files_reverted"])
        self.assertIn("neu", self.session().vfs.read("/keep.txt")["content"])
        self.assertNotIn("ANTWORT-ZWEI", str(self.session().get_history()))
        self.assertIsNone(await self.bridge.rollback(self.chat, "no:such:step"))

    async def test_rollback_ends_a_running_answer(self):
        hold = asyncio.Event()
        commit = self.engine._commit_run_slow

        async def slow_commit(*args):  # the engine writes into the history after the run has ended
            await asyncio.sleep(0.3)
            await commit(*args)
        self.engine._commit_run_slow = slow_commit

        async def wait():
            await asyncio.wait_for(hold.wait(), 3)
        self.router.steps = [shell("echo x > /new.txt"), self.during(wait, fin("nie"))]
        await self.bridge.start(self.chat, self.name, "arbeite")
        for _ in range(500):
            if len(self.router.seen) == 2:
                break
            await asyncio.sleep(0.01)
        step = self.frames("iteration_start")[0]["step_id"]
        asyncio.get_running_loop().call_later(0.2, hold.set)

        result = await self.bridge.rollback(self.chat, step)
        await self.engine.wait_all_pending_finalizes()

        self.assertFalse(self.bridge.is_running(self.chat))
        self.assertEqual(1, result["files_reverted"])
        self.assertEqual(["user_msg"], [f["type"] for f in self.frames() if f["type"] != "status"])
        self.assertEqual(["user"], [m["role"] for m in self.session().get_history()])
        self.assertEqual({}, {k: v for k, v in self.engine._session_last_run.items() if k == self.chat})


class Routes(Base):

    def stored_sub(self, status="running"):
        folder = sub_agent_log_root(None, self.name, self.chat) / "sub_ab12"
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(
            '{"id": "sub_ab12", "status": "%s", "resumable": true, "started_at": 1.0, "result": "R"}' % status)
        (folder / "history.jsonl").write_text(
            "".join('{"step": %d, "type": "text", "content": "c"}\n' % i for i in range(250)))
        (folder / "summary.md").write_text("# S")

    async def test_live_without_an_agent_reads_sub_agents_from_disk_and_builds_nothing(self):
        self.stored_sub()
        self.isaa.config.clear()

        async def never(name):
            raise AssertionError("load=0 must not build an agent")
        self.isaa.get_agent = never

        data = await self.get_live()

        self.assertEqual((False, False, [], None), (data["running"], data["loaded"], data["notes"], data["live"]))
        self.assertEqual([("sub_ab12", "lost", False)],
                         [(s["id"], s["status"], s["resumable"]) for s in data["sub_agents"]])
        self.assertNotIn("result", data["sub_agents"][0])

    async def test_thousands_of_sub_agents_only_the_newest_are_sent(self):
        folder = sub_agent_log_root(None, self.name, self.chat)
        with patch.object(live_routes, "SUB_AGENTS", 5):
            for i in range(12):
                sub = folder / f"sub_{i:x}"
                sub.mkdir(parents=True)
                (sub / "meta.json").write_text('{"id": "sub_%x", "status": "completed", "started_at": %d}' % (i, i))
                os.utime(sub, (i, i))
            data = await self.get_live()
        self.assertEqual(([f"sub_{i:x}" for i in (11, 10, 9, 8, 7)], 12),
                         ([s["id"] for s in data["sub_agents"]], data["sub_agents_total"]))

    async def test_notes_are_read_without_opening_them(self):
        session = await self.agent.session_manager.get_or_create(self.chat)
        session.vfs.mkdir("/notes/job", parents=True)
        session.vfs.write("/notes/job/checklist.md", "- [x] eins\n- [ ] zwei\n")
        session.vfs.write("/notes/job/findings.md", "Fund\nACTIVE: lesen\nNEXT: schreiben\n")
        before = {p: f.state for p, f in session.vfs.files.items()}

        note = (await self.get_live())["notes"][0]

        self.assertEqual(("job", 1, 2, "lesen", "schreiben"),
                         (note["name"], note["done"], note["total"], note["active"], note["next"]))
        self.assertEqual({"text": "zwei", "done": False}, note["items"][1])
        self.assertIsNone(note["files"]["open"])
        self.assertEqual(before, {p: f.state for p, f in session.vfs.files.items()})

    async def test_detail_pages_the_events_and_checks_the_id(self):
        self.stored_sub("completed")
        detail = self.app.routes["GET", "/api/chats/{chat_id}/sub_agents/{sub_id}"]

        last = await detail(self.chat, "sub_ab12", request())
        more = await detail(self.chat, "sub_ab12", request(after=240))

        self.assertEqual((200, 50, 250), (len(last["events"]), last["events"][0]["step"], last["next_after"]))
        self.assertEqual((10, 250, "R", "# S"),
                         (len(more["events"]), more["next_after"], more["result"], more["summary"]))
        self.assertEqual(404, (await detail(self.chat, "../../x", request()))[0])
        for action in ("stop", "resume"):
            handler = self.app.routes["POST", f"/api/chats/{{chat_id}}/sub_agents/{{sub_id}}/{action}"]
            args = (request({}),) if action == "resume" else ()
            self.assertEqual(409, (await handler(self.chat, "sub_ab12", *args))[0])


class WebSocketOps(Base):

    async def test_send_during_a_run_is_a_hint_and_steer_without_a_run_a_message(self):
        from toolboxv2.mods.isaa.ui.app import ChatWSHandler
        ws = ChatWSHandler()
        ws.attach(self.bridge, self.store)
        replies = []

        async def reply(frame):
            replies.append(frame)
        ctx = SimpleNamespace(conn_id="c", send=reply)
        await ws.on_message({"op": "hello", "chat_id": self.chat}, ctx)
        self.router.steps = [self.during(lambda: ws.on_message(
            {"op": "send", "text": "DABEI", "attachments": [{"vfs_path": "/up.txt"}]}, ctx), shell("echo 1")),
            fin("ok")]

        await ws.on_message({"op": "steer", "text": "erste"}, ctx)
        await self.idle()

        self.assertEqual(["erste"], [f["text"] for f in self.frames("user_msg")])
        self.assertEqual(["DABEI\n\n[Attached: /up.txt]"], [f["text"] for f in self.frames("steering")])

    async def test_answers_of_a_form_are_a_message_or_a_hint(self):
        from toolboxv2.mods.isaa.ui.app import ChatWSHandler
        ws = ChatWSHandler()
        ws.attach(self.bridge, self.store)

        async def ignore(frame):
            pass
        ctx = SimpleNamespace(conn_id="c", send=ignore)
        await ws.on_message({"op": "hello", "chat_id": self.chat}, ctx)

        def submit(text, action="submit"):
            return ws.on_message({"op": "widget_action", "widget_id": "w1", "action": action,
                                  "payload": {"a": "1"}, "text": text}, ctx)
        await submit("")
        await submit("von einem anderen Knopf", action="clicked")
        self.assertFalse(self.bridge.is_running(self.chat))
        self.router.steps = [self.during(lambda: submit("ZWEITE"), shell("echo 1")), fin("ok")]

        await submit("ERSTE")
        await self.idle()

        self.assertEqual(["ERSTE"], [f["text"] for f in self.frames("user_msg")])
        self.assertEqual(["ZWEITE"], [f["text"] for f in self.frames("steering")])
        self.assertEqual(["submit", "clicked", "submit", "submit"], [f["action"] for f in self.frames("widget_event")])

    async def test_a_new_page_gets_everything_its_widgets_need(self):
        """The page builds its widgets from the stored chat; templates may come from another chat of the agent."""
        from toolboxv2.mods.isaa.ui.app import ChatWSHandler
        from toolboxv2.mods.isaa.ui.stream_bridge import _ui_templates_dir
        ws = ChatWSHandler()
        ws.attach(self.bridge, self.store)
        folder = _ui_templates_dir(self.store, self.name)
        folder.mkdir(parents=True)
        (folder / "karte.json").write_text('{"template_id": "karte", "name": "Karte", "adapter": "form"}', encoding="utf-8")
        self.store.append(self.chat, {"type": "widget_create", "widget_id": "w1", "template": "karte", "props": {}})

        async def page(conn_id):
            got = []

            async def send(frame):
                got.append(frame)
            ctx = SimpleNamespace(conn_id=conn_id, send=send)
            await ws.on_message({"op": "hello", "chat_id": self.chat}, ctx)
            return ctx, got

        ctx, got = await page("first")
        self.assertEqual(["karte"], [f["template_id"] for f in got if f["type"] == "template_register"])
        self.assertEqual("resync_done", got[-1]["type"])
        await ws.on_message({"op": "widget_action", "widget_id": "w1", "action": "closed", "payload": {}}, ctx)
        _, got = await page("after a reload")
        self.assertEqual([("widget_create", None), ("widget_event", "closed")],
                         [(f["type"], f.get("action")) for f in got if f.get("widget_id") == "w1"])

    async def test_the_first_page_starts_the_jobs_once_on_the_loop_of_the_chats(self):
        started = []

        class Scheduler:
            _running = False

            async def start(self):
                self._running = True
                started.append(asyncio.get_running_loop())

            async def fire_missed_jobs(self):
                started.append("missed")
        self.isaa.job_scheduler = Scheduler()
        from toolboxv2.mods.isaa.ui.app import ChatWSHandler
        handler = ChatWSHandler()
        handler.attach(self.bridge, self.store)
        for conn in ("a", "b"):
            await handler.on_connect(SimpleNamespace(conn_id=conn))
        await asyncio.gather(*handler._tasks)
        self.assertEqual([asyncio.get_running_loop(), "missed"], started)


if __name__ == "__main__":
    unittest.main()
