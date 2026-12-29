"""Sub-Agents auf V3 und page: gleiche Zusagen in beiden Engines (Specs E6-E20, tb_way/isaa_sub_agents).

Echter FlowAgent, echte Engine, echtes VFS; ersetzt sind nur die beiden Prozessgrenzen LLM (MockRouter) und
Embedding. Jeder Test laeuft in beiden Engines; `V3` und `Page` unterscheiden sich nur im Schalter und darin,
wie das Modell ein Tool aufruft."""
import asyncio
import hashlib
import inspect
import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import numpy as np

from toolboxv2 import get_app
from toolboxv2.mods.isaa.base.Agent import sub_agent as sa
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent, MockRouter
from toolboxv2.mods.isaa.base.Agent.types import AgentModelData


async def _embed(texts, dimensions=256, **_):
    return np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                     .random(dimensions, dtype=np.float32) for t in texts])


def tc(tool, **args):
    return {"tool_calls": [{"name": tool, "arguments": args}]}


def fin(answer, success=True):
    return tc("final_answer", answer=answer, success=success)


def spawn(ids=None, **kw):
    return tc("spawn_sub_agent", **{"task": "KEY:a zaehle Dateien", "output_dir": "o", **kw})


class Router(MockRouter):
    """Antworten des Subs aus einer Liste, die des Mains aus Funktionen(ids der Subs) -> Antwort."""

    def __init__(self, test, main, sub, delay=0.0):
        super().__init__([])
        self.test, self.main, self.sub, self.delay, self.seen = test, list(main), list(sub), delay, []

    async def stream(self, *, messages=None, tools=None, **kw):
        is_sub = "SUB-AGENT" in str(messages[0]) and "KEY:" in str(messages)
        self.seen.append(("sub" if is_sub else "main", [dict(m) for m in messages], tools))
        if is_sub:
            if self.delay:
                await asyncio.sleep(self.delay)
            step = self.sub.pop(0) if self.sub else fin("leer")
        else:
            step = self.main.pop(0) if self.main else fin("main fertig")
            if inspect.isfunction(step):
                step = step(self.test.ids())
        if isinstance(step, Exception):
            raise step
        self.queue.append(step)
        async for chunk in super().stream(**kw):
            yield chunk

    async def complete(self, *, messages=None, **kw):
        self.queue.append("Zusammenfassung")
        return await super().complete(**kw)

    def calls(self, who):
        return [m for w, m, _ in self.seen if w == who]


class Base:
    ENGINE = ""

    def setUp(self):
        self.isaa = get_app().get_mod("isaa")
        env = {"ISAA_SUB_AGENT_ENGINE": self.ENGINE, "AGENT_NARRATOR_ENABLED": "false",
               "DEFAULT_MAX_HISTORY_LENGTH": "100"}
        patches = [patch.dict(os.environ, env), patch.object(sa, "RETRY_DELAYS", (0.01, 0.02), create=True)]
        patches += [patch.object(m, "litellm_embed", _embed) for m in list(sys.modules.values())
                    if getattr(m, "litellm_embed", None) is not None]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.agent = FlowAgent(AgentModelData(
            name=f"sub_{uuid.uuid4().hex[:8]}", fast_llm_model="openrouter/mock/mock",
            complex_llm_model="openrouter/mock/mock", enable_docker=False, enable_lsp=False),
            auto_load_checkpoint=False)
        self.out = f"o_{uuid.uuid4().hex[:8]}"

    # -- Helfer -------------------------------------------------------------
    @property
    def engine(self):
        return self.agent._get_execution_engine()

    def managers(self):
        per_chat = getattr(self.engine, "_sub_managers", None)
        return list(per_chat.values()) if per_chat is not None else [m for m in [self.engine._sub_agent_manager] if m]

    def ids(self):
        return [sid for m in self.managers() for sid in {**m._completed, **m._sub_agents}]

    def tool(self, name, **args):
        """Tool-Aufruf des Subs"""
        raise NotImplementedError

    def shell(self, cmd):
        return self.tool("vfs_shell", reason="test", command=cmd)

    def spawn(self, ids=None, **kw):
        return spawn(output_dir=self.out, **kw)

    async def play(self, main, sub, delay=0.0, session="s1", query="los"):
        """Main-Auftrag abspielen -> Tool-Antworten, die der Main zu sehen bekommt"""
        self.router = self.agent._router = Router(self, main, sub, delay)
        results = []
        async for c in self.agent.a_stream(query, session_id=session):
            if c.get("type") == "tool_result" and not c.get("_sub_agent_id"):
                results.append(c["result"])
        return results

    async def settle(self, cond, seconds=10):
        for _ in range(int(seconds / 0.02)):
            if cond():
                return True
            await asyncio.sleep(0.02)
        return bool(cond())


class Contract(Base):
    # -- Ergebnis (E11, E13, E20) ---------------------------------------------
    async def test_answer_reaches_main_for_spawn_and_wait_for(self):
        res = await self.play(
            [self.spawn(), lambda i: self.spawn(wait=False), lambda i: tc("wait_for", sub_agent_ids=i[-1:])],
            [fin("ANTWORT-1"), fin("ANTWORT-2")])
        self.assertIn("ANTWORT-1", res[0])
        self.assertIn("ANTWORT-2", res[2])

    async def test_partial_result_and_real_files_on_failure(self):
        res = await self.play([self.spawn()], [self.shell(f"write /global/sub/{self.out}/echt.txt x"),
                                               fin("TEILERGEBNIS", False)])
        self.assertIn("TEILERGEBNIS", res[0])
        self.assertIn("echt.txt", res[0])
        self.assertNotIn("without success flag", res[0])

    async def test_paths_in_messages_exist(self):
        res = await self.play([self.spawn(wait=False), lambda i: tc("wait_for", sub_agent_ids=i)], [fin("x")])
        for text in res:
            self.assertIn(f"/global/sub/{self.out}", text)
            self.assertNotIn(f" /sub/{self.out}", text)

    async def test_agent_is_told_about_context_and_resume(self):
        await self.play([], [])
        tools = {t["function"]["name"]: t["function"]["description"] for t in self.router.seen[0][2]}
        self.assertIn("summary.md", tools["spawn_sub_agent"])
        self.assertIn("resume_sub_agent", tools["spawn_sub_agent"])
        self.assertIn("keep running", tools["wait_for"])

    # -- Kontext-Zugriff (E12) ------------------------------------------------
    async def test_main_reads_summary_and_history_of_sub(self):
        def cat(name):
            return lambda i: tc("vfs_shell", reason="t", command=f"cat {self.managers()[0].context_path(i[0])}/{name}")

        res = await self.play([self.spawn(), cat("summary.md"), cat(self.HISTORY),
                               lambda i: tc("sub_agents_status", sub_agent_id=i[0])],
                              [self.shell("echo GEHEIMER-SCHRITT"), fin("fertig")])
        path = self.managers()[0].context_path(self.ids()[0])
        self.assertIn(path, res[0])
        self.assertIn(path, res[3])
        self.assertIn("KEY:a", res[1])
        self.assertIn("GEHEIMER-SCHRITT", res[2])

    async def test_context_files_are_readonly(self):
        res = await self.play(
            [self.spawn(), lambda i: tc("vfs_shell", reason="t",
                                        command=f"write {self.managers()[0].context_path(i[0])}/summary.md KAPUTT"),
             lambda i: tc("vfs_shell", reason="t",
                          command=f"cat {self.managers()[0].context_path(i[0])}/summary.md")], [fin("x")])
        self.assertNotIn("KAPUTT", res[2])

    # -- Aufgabe bleibt sichtbar (E7) -----------------------------------------
    async def test_task_stays_in_prompt(self):
        await self.play([self.spawn()], [self.shell(f"echo {i}") for i in range(24)] + [fin("x")])
        self.assertIn("zaehle Dateien", str(self.router.calls("sub")[-1]))

    # -- Resume (E8) ----------------------------------------------------------
    async def test_resume_after_max_iterations_really_continues(self):
        res = await self.play(
            [self.spawn(max_iterations=3),
             lambda i: tc("resume_sub_agent", sub_agent_id=i[0], additional_iterations=5, context="NEUER-HINWEIS")],
            [self.shell("echo EINS"), self.shell("echo ZWEI"), self.shell("echo DREI"), fin("NACH-RESUME")])
        self.assertIn("resume_sub_agent", res[0])
        self.assertIn("NACH-RESUME", res[1])
        self.assertEqual(len(self.router.calls("sub")), 4)
        self.assertIn("NEUER-HINWEIS", str(self.router.calls("sub")[3]))
        self.assertIn("DREI", str(self.router.calls("sub")[3]))

    async def test_resume_that_hits_the_limit_again_is_not_reported_as_success(self):
        res = await self.play(
            [self.spawn(max_iterations=2),
             lambda i: tc("resume_sub_agent", sub_agent_id=i[0], additional_iterations=2),
             lambda i: tc("resume_sub_agent", sub_agent_id=i[0], additional_iterations=3)],
            [self.shell(f"echo {i}") for i in range(4)] + [fin("DRITTER-ANLAUF")])
        self.assertNotIn("✅", res[1])
        self.assertIn("max_iterations", res[1])
        self.assertIn("DRITTER-ANLAUF", res[2])

    async def test_resume_without_wait_returns_at_once(self):
        res = await self.play(
            [self.spawn(max_iterations=1),
             lambda i: tc("resume_sub_agent", sub_agent_id=i[0], additional_iterations=3, wait=False),
             lambda i: tc("wait_for", sub_agent_ids=i)],
            [self.shell("echo 1"), fin("SPAETER")], delay=0.1)
        self.assertNotIn("SPAETER", res[1])
        self.assertIn("SPAETER", res[2])

    async def test_resume_of_completed_sub_explains_what_to_do(self):
        res = await self.play([self.spawn(), lambda i: tc("resume_sub_agent", sub_agent_id=i[0])], [fin("x")])
        self.assertIn("completed", res[1])
        self.assertIn("spawn_sub_agent", res[1])

    # -- wait_for (E9) ----------------------------------------------------------
    async def test_wait_timeout_keeps_sub_running(self):
        res = await self.play(
            [self.spawn(wait=False), lambda i: tc("wait_for", sub_agent_ids=i, timeout=1),
             lambda i: tc("wait_for", sub_agent_ids=i, timeout=30)],
            [self.shell(f"echo {i}") for i in range(12)] + [fin("DOCH-NOCH")], delay=0.15)
        self.assertIn("running", res[1])
        self.assertIn("DOCH-NOCH", res[2])

    # -- Fehler (E10) -----------------------------------------------------------
    async def test_single_api_error_is_retried(self):
        res = await self.play([self.spawn()], [self.shell("echo 1"), ConnectionError("503 upstream"), fin("OK")])
        self.assertIn("OK", res[0])
        self.assertIn("✅", res[0])

    async def test_lasting_api_error_pauses_and_resume_finishes(self):
        res = await self.play(
            [self.spawn(), lambda i: tc("resume_sub_agent", sub_agent_id=i[0])],
            [self.shell("echo VORHER")] + [ConnectionError("503 upstream")] * 3 + [fin("GERETTET")])
        self.assertEqual(len(self.router.calls("sub")), 5)
        self.assertIn("paused", res[0])
        self.assertIn("503 upstream", res[0])
        self.assertIn("resume_sub_agent", res[0])
        self.assertIn("GERETTET", res[1])
        self.assertIn("VORHER", str(self.router.calls("sub")[-1]))

    async def test_permanent_error_is_not_retried(self):
        err = ValueError("401 invalid api key")
        err.status_code = 401
        res = await self.play([self.spawn()], [err])
        self.assertEqual(len(self.router.calls("sub")), 1)
        self.assertIn("401 invalid api key", res[0])

    async def test_empty_replies_pause_instead_of_burning_iterations(self):
        res = await self.play([self.spawn(max_iterations=20)], [{"content": ""}] * 30)
        self.assertEqual(len(self.router.calls("sub")), 3)
        self.assertIn("paused", res[0])
        self.assertNotIn("✅", res[0])

    # -- VFS (E14, E15) ---------------------------------------------------------
    async def test_writes_only_into_own_folder(self):
        inside = f"/global/sub/{self.out}"
        cmds = ["write /fremd.txt HACK", "append /main.txt HACK", "rm /main.txt", "mv /main.txt /weg.txt",
                f"mv /main.txt {inside}/geklaut.txt", "mkdir /neu", f"write {inside}/../flucht.txt HACK",
                f"cp /main.txt {inside}/kopie.txt", "edit /main.txt 1 1 HACK", "touch /leer.txt"]
        session = await self.agent.session_manager.get_or_create("s1")
        session.vfs.write("/main.txt", "ORIGINAL")
        await self.play([self.spawn()], [self.shell(c) for c in cmds] + [fin("x")])
        vfs = session.vfs
        self.assertEqual(vfs.read("/main.txt").get("content"), "ORIGINAL")
        for p in ("/fremd.txt", "/weg.txt", "/neu", "/leer.txt", "/global/sub/flucht.txt", f"{inside}/geklaut.txt"):
            self.assertFalse(vfs._path_exists(p), p)
        self.assertEqual(vfs.read(f"{inside}/kopie.txt").get("content"), "ORIGINAL")

    async def test_sub_reads_files_of_main(self):
        session = await self.agent.session_manager.get_or_create("s1")
        session.vfs.write("/main.txt", "NUR-BEIM-MAIN")
        await self.play([self.spawn()], [self.shell("cat /main.txt"), fin("x")])
        self.assertIn("NUR-BEIM-MAIN", str(self.router.calls("sub")[1]))

    async def test_open_files_of_sub_stay_out_of_main_prompt(self):
        session = await self.agent.session_manager.get_or_create("s1")
        session.vfs.write("/gross.txt", "INHALT-GROSS")
        await self.play([self.spawn(), fin("x")], [self.tool("vfs_view", path="/gross.txt"), fin("gelesen")])
        self.assertIn("INHALT-GROSS", str(self.router.calls("sub")[1]))
        # the memory recall may quote the main agent's own files, also from earlier test runs
        prompt = [m for m in self.router.calls("main")[1] if "MEMORY/VFS RECALL" not in str(m.get("content"))]
        self.assertNotIn("INHALT-GROSS", str(prompt))

    # -- Zuordnung, Aufraeumen, Speicher (E16-E19) --------------------------------
    async def test_subs_belong_to_the_chat_that_started_them(self):
        for sid in ("chat1", "chat2"):
            s = await self.agent.session_manager.get_or_create(sid)
            s.vfs.write("/wer.txt", f"ICH-BIN-{sid}")
        for sid in ("chat1", "chat2"):
            await self.play([self.spawn()], [self.shell("cat /wer.txt"), fin("x")], session=sid)
            self.assertIn(f"ICH-BIN-{sid}", str(self.router.calls("sub")[1]))
        self.assertEqual({m.parent_session.session_id for m in self.managers()}, {"chat1", "chat2"})

    async def test_two_chats_at_once(self):
        """Zwei Chats spawnen gleichzeitig - keiner bekommt Subs oder Chunks des anderen."""
        async def chat(sid):
            tags = set()
            async for c in self.agent.a_stream(f"los {sid}", session_id=sid):
                if c.get("_sub_agent_id"):
                    tags.add(c["_sub_agent_id"])
            return tags

        self.router = self.agent._router = Router(self, [self.spawn(), self.spawn()],
                                                  [self.shell("echo 1")] * 2 + [fin("x")] * 2, 0.05)
        a, b = await asyncio.gather(chat("c1"), chat("c2"))
        self.assertTrue(a and b)
        self.assertFalse(a & b)

    async def test_finished_subs_are_released(self):
        await self.play([self.spawn(), lambda i: self.spawn()], [fin("1"), fin("2")])
        sm, tm = self.agent.session_manager, self.agent.tool_manager
        self.assertTrue(await self.settle(lambda: not [s for s in sm.sessions if "__sub__" in s]))
        self.assertFalse([s for s in tm._session_registry if "__sub__" in s])
        self.assertFalse(self.managers()[0]._sub_agents)

    async def test_sub_does_not_replace_tools_of_main(self):
        await self.play([], [])
        before = self.agent.tool_manager._registry["vfs_shell"]
        await self.play([self.spawn()], [fin("x")])
        self.assertIs(self.agent.tool_manager._registry["vfs_shell"], before)

    async def test_chunk_queue_is_bounded_and_keeps_the_end(self):
        with patch.object(sa, "CHUNK_QUEUE_MAX", 20, create=True):
            await self.play([self.spawn(wait=False)], [self.shell(f"echo {i}") for i in range(25)] + [fin("ENDE")])
            m = self.managers()[0]
            self.assertTrue(await self.settle(lambda: m._completed))
            items = list(m._chunk_queue._queue)
        self.assertLessEqual(len(items), 20)
        self.assertTrue([c for c in items if (c.get("_sub_agent_meta") or {}).get("final")])

    async def test_tokens_are_counted_per_sub(self):
        await self.play([self.spawn(), lambda i: self.spawn()],
                        [self.shell("echo 1"), fin("1"), self.shell("echo 1"), fin("1")])
        a, b = (r.tokens_used for r in self.managers()[0]._completed.values())
        self.assertGreater(a, 0)
        self.assertLess(abs(a - b), 0.2 * a)

    async def test_status_of_running_sub(self):
        res = await self.play(
            [self.spawn(wait=False), lambda i: tc("sub_agents_status", sub_agent_id=i[0]),
             lambda i: tc("sub_agents_status"), lambda i: tc("wait_for", sub_agent_ids=i)],
            [self.shell("echo 1"), fin("x")], delay=0.1)
        self.assertIn("running", res[1])
        self.assertIn(self.ids()[0], res[2])


class V3(Contract, unittest.IsolatedAsyncioTestCase):
    ENGINE, HISTORY = "v3", "history.jsonl"

    def tool(self, name, **args):
        return tc(name, **args)


class Page(Contract, unittest.IsolatedAsyncioTestCase):
    ENGINE, HISTORY = "page", "history.jsonl"

    def tool(self, name, **args):
        return tc("tool", name=name, args=args)


class Switch(Base, unittest.IsolatedAsyncioTestCase):
    """E6: V3 ist Standard, page bleibt erreichbar."""

    def kind(self, env=None, amd=None):
        os.environ.pop("ISAA_SUB_AGENT_ENGINE", None)
        if env:
            os.environ["ISAA_SUB_AGENT_ENGINE"] = env
        if amd:
            self.agent.amd.sub_agent_engine = amd
        m = sa.SubAgentManager(self.engine, None)
        return m._sub_engine_kind()

    async def test_default_env_and_config(self):
        self.assertEqual(self.kind(), "v3")
        self.assertEqual(self.kind(env="page"), "page")
        self.assertEqual(self.kind(amd="page"), "page")
        self.assertEqual(self.kind(env="v3"), "v3")

    def manifest(self, value):
        """Engine-Config wie nach einem Start mit diesem Wert im Manifest."""
        from types import SimpleNamespace

        from toolboxv2.mods.isaa.base.Agent import execution_engine as ee
        from toolboxv2.tb_manifest.schema import IsaaEngineConfig
        app = SimpleNamespace(manifest=SimpleNamespace(isaa=SimpleNamespace(
            engine=IsaaEngineConfig.model_validate({"sub_agent_engine": value}))))
        with mock.patch.object(ee, "get_app", lambda *a, **k: app):
            ee.get_engine_config(refresh=True)
        self.addCleanup(ee.get_engine_config, refresh=True)

    async def test_manifest_decides_env_and_agent_override(self):
        self.manifest("page")
        self.assertEqual(self.kind(), "page")
        self.assertEqual(self.kind(env="v3"), "v3")
        self.assertEqual(self.kind(amd="v3"), "v3")
        self.assertEqual(self.kind(env="page", amd="v3"), "page")

    async def test_unknown_value_means_v3_and_is_reported(self):
        self.manifest("V4")
        with mock.patch.object(sa.logger, "warning") as warn:
            self.assertEqual(self.kind(), "v3")
        warn.assert_called_once()

    def test_shipped_manifest_says_v3(self):
        from toolboxv2.tb_manifest.loader import resolve_env_vars, read_raw
        from toolboxv2.tb_manifest.schema import TBManifest
        root = Path(sa.__file__).parents[4]
        self.assertIn("sub_agent_engine: v3", (root / "tb-manifest.yaml").read_text(encoding="utf-8"))
        shipped = TBManifest.model_validate(resolve_env_vars(read_raw(root / "tb-manifest.yaml")))
        self.assertEqual(shipped.isaa.engine.sub_agent_engine, "v3")


if __name__ == "__main__":
    unittest.main()
