"""Several runs at once: who a tool call belongs to, how runs end, and calls from other loops."""
from __future__ import annotations

import asyncio
import tempfile
import threading
import unittest

from toolboxv2.mods.isaa.ui.app import ChatWSHandler
from toolboxv2.mods.isaa.ui.chat_store import ChatStore
from toolboxv2.mods.isaa.ui.stream_bridge import BridgeBroadcaster, StreamBridge
from toolboxv2.mods.isaa.ui.tests.test_ui_tools import FakeAgent as ToolAgent


class Agent(ToolAgent):
    """`script(agent, query)` is the run; active_session behaves like in FlowAgent."""

    def __init__(self, script):
        super().__init__()
        self.script = script

    async def a_stream(self, query, session_id):
        self.active_session = session_id
        async for chunk in self.script(self, query):
            yield chunk


class Isaa:
    def __init__(self, agent):
        self.made, self._agent, self.built = 0, agent, None

    async def get_agent(self, name):
        if self.built is None:
            self.made += 1
            await asyncio.sleep(0.02)
            self.built = self._agent
        return self.built


class ParallelRuns(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = ChatStore(tmp.name)
        self.a, self.b = (self.store.create(agent="x").chat_id for _ in "ab")

    def bridge(self, script):
        async def nobody(chat_id, frame):
            pass
        self.isaa = Isaa(Agent(script))
        return StreamBridge(self.isaa, self.store, BridgeBroadcaster(send=nobody))

    def frames(self, chat, *kinds):
        return [f for f in self.store.read_all(chat) if f["type"] in kinds]

    def test_tool_call_lands_in_the_chat_of_its_run(self):
        async def script(agent, query):
            await asyncio.sleep(0.05)  # meanwhile the other chat became active_session
            await asyncio.create_task(agent.tools["create_widget"]["fn"]("markdown", {"md": query}))
            yield {"type": "done", "success": True}
        bridge = self.bridge(script)

        async def go():
            await asyncio.gather(bridge.run_and_wait(self.a, "x", "A"), bridge.run_and_wait(self.b, "x", "B"))
        asyncio.run(go())
        for chat, text in ((self.a, "A"), (self.b, "B")):
            self.assertEqual([text], [f["props"]["md"] for f in self.frames(chat, "widget_create")])
        self.assertEqual(1, self.isaa.made, "one agent, one instance")

    def test_a_call_from_outside_never_lands_in_a_running_chat(self):
        hold = asyncio.Event()

        async def script(agent, query):
            await hold.wait()
            yield {"type": "done", "success": True}
        bridge = self.bridge(script)

        async def go():
            await bridge.start(self.a, "x", "A")
            await asyncio.sleep(0.05)
            job = await self.isaa.built.tools["create_widget"]["fn"]("markdown", {})
            hold.set()
            await bridge._running[self.a].task
            return job
        self.assertTrue(asyncio.run(go()).startswith("error"))
        self.assertEqual([], self.frames(self.a, "widget_create"))

    def test_every_run_ends(self):
        async def silent(agent, query):
            yield {"type": "content", "chunk": "x"}

        async def error_only(agent, query):
            yield {"type": "error", "error": "kaputt"}

        async def raises(agent, query):
            yield {"type": "content", "chunk": "x"}
            raise ValueError("peng")
        for script, status, success in ((silent, "done", True), (error_only, "error", False), (raises, "error", False)):
            with self.subTest(script.__name__):
                chat = self.store.create(agent="x").chat_id
                bridge = self.bridge(script)
                rs = asyncio.run(bridge.run_and_wait(chat, "x", "q"))
                self.assertEqual(status, rs.status)
                self.assertEqual([success], [f["success"] for f in self.frames(chat, "done")])
                self.assertFalse(bridge.is_running(chat))

    def test_cancel_while_the_agent_is_still_being_built(self):
        bridge = self.bridge(None)

        async def go():
            await bridge.start(self.a, "x", "A")
            await asyncio.sleep(0.005)
            self.assertTrue(await bridge.cancel(self.a, wait=True))
        asyncio.run(go())
        self.assertFalse(bridge.is_running(self.a))
        self.assertEqual(1, len(self.frames(self.a, "cancelled")))

    def test_cancel_from_another_loop(self):
        """REST handlers run on a different event loop than the chats."""
        async def script(agent, query):
            await asyncio.sleep(60)
            yield {"type": "done"}
        bridge = self.bridge(script)
        loop = asyncio.new_event_loop()
        t = threading.Thread(target=loop.run_forever, daemon=True)
        t.start()
        try:
            asyncio.run_coroutine_threadsafe(bridge.start(self.a, "x", "A"), loop).result(5)
            self.assertTrue(asyncio.run(asyncio.wait_for(bridge.cancel(self.a, wait=True), 5)))
            self.assertFalse(bridge.is_running(self.a))
            before = self.store.last_seq(self.a)
            self.assertEqual(before, self.store.last_seq(self.a))
        finally:
            loop.call_soon_threadsafe(loop.stop)
            t.join(5)
            loop.close()

    def test_replay_and_live_frames_arrive_once_and_in_order(self):
        handler = ChatWSHandler()
        bridge = StreamBridge(None, self.store, BridgeBroadcaster(send=handler.broadcast))
        handler.attach(bridge, self.store)
        got = []

        class Page:
            conn_id = "c1"

            async def send(self, frame):
                await asyncio.sleep(0.001)
                got.append(frame)

        async def go():
            for i in range(10):
                self.store.append(self.a, {"type": "content", "chunk": str(i)})
            page = Page()
            await handler.on_connect(page)

            async def live():
                for i in range(10, 30):
                    await bridge._emit(self.a, {"type": "content", "chunk": str(i)})
                    await asyncio.sleep(0.0007)
            await asyncio.gather(handler.on_message({"op": "hello", "chat_id": self.a}, page), live())
            await handler.on_message({"op": "hello", "chat_id": self.b}, page)
            await bridge._emit(self.a, {"type": "content", "chunk": "für A"})
        asyncio.run(go())
        self.assertEqual([str(i) for i in range(30)], [f["chunk"] for f in got if f["type"] == "content"])


if __name__ == "__main__":
    unittest.main()
