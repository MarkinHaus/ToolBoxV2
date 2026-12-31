"""Builder switches that isolate an agent: with_only_custom_tools, with_private_global, with_sandbox.

Real FlowAgent, sessions, VFS and engine; docker only in the live class (TB_SANDBOX_DOCKER=<image with a server>)."""
import json
import os
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from toolboxv2 import get_app
from toolboxv2.mods.isaa.base.Agent.builder import AgentConfig, FlowAgentBuilder
from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionContext
from toolboxv2.mods.isaa.base.Agent.flow_agent import _SHARED_TOOLS
from toolboxv2.mods.isaa.base.Agent.vfs_memory_bridge import GLOBAL_INDEX_SPACE, VFSMemoryIndexer
from toolboxv2.mods.isaa.base.patch import sandbox_backend as sb
from toolboxv2.mods.isaa.base.patch.power_vfs import get_global_vfs
from toolboxv2.mods.isaa.base.patch.sandbox_tools import make_sandbox_import, make_sandbox_permissions
from toolboxv2.tests.test_isaa.test_base.test_agent.test_sub_agents_engines import Base, fin, tc


def ping() -> str:
    """Answers pong."""
    return "pong"


class Isolated(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.isaa = get_app().get_mod("isaa")
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.name = f"iso_{uuid.uuid4().hex[:8]}"

    def builder(self, name=None):
        return FlowAgentBuilder(AgentConfig(name=name or self.name)).with_checkpointing(False)

    async def session(self, builder, sid="s1"):
        agent = await builder.build()
        session = await agent.session_manager.get_or_create(sid)
        agent.init_session_tools(session)
        return agent, session

    def session_tools(self, agent, sid="s1"):
        return set(agent.tool_manager._session_registry.get(sid, {}))

    # -- tools ------------------------------------------------------------------
    async def test_only_custom_tools_leaves_those_of_the_builder(self):
        agent, _ = await self.session(self.builder().with_only_custom_tools().add_tool(ping, name="ping"))
        self.assertEqual(self.session_tools(agent), set())
        self.assertTrue(agent.tool_manager.exists("ping"))
        for name in ("vfs_shell", "sandbox_shell", "exec_code", "look_at", "fs_copy_to_vfs"):
            self.assertFalse(agent.tool_manager.exists(name), name)

    async def test_keeps_only_the_named_built_in_tools(self):
        agent, _ = await self.session(self.builder().with_only_custom_tools(keep=["sandbox_shell", "look_at"]))
        self.assertEqual(self.session_tools(agent), {"sandbox_shell", "look_at"})

    async def test_unknown_built_in_tool_is_an_error(self):
        with self.assertRaises(TypeError):
            self.builder().with_only_custom_tools("look_at")
        with self.assertRaisesRegex(ValueError, "sandbox_shel'"):
            await self.session(self.builder().with_only_custom_tools(keep=["sandbox_shel"]))

    async def talk(self, *steps):
        """An agent with ping and read alone answers with these steps -> (requests, answers of its tools)"""
        def read(path: str, parts: list[str] = None) -> str:
            """Read a file."""
            return "x" * 200_000 + "ENDE" if path == "gross" else path * 2
        agent, _ = await self.session(self.builder().with_only_custom_tools().with_dynamic_tools(False).with_sub_agents(False)
                                      .add_tool(ping).add_tool(read, category=["local"]))
        seen = []

        async def model(messages, tools=None, **kw):
            if tools is None:                           # a side call of isaa
                return SimpleNamespace(content="", tool_calls=None, usage=None)
            seen.append((json.loads(json.dumps(messages, default=str)), tools))
            name, args = steps[len(seen) - 1] if len(seen) <= len(steps) else ("final_answer", {"answer": "ok", "success": True})
            return SimpleNamespace(content=None, usage=None, tool_calls=[SimpleNamespace(
                id=f"c{len(seen)}", type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))])
        with mock.patch.object(agent, "a_run_llm_completion", model):
            self.assertEqual("ok", str(await agent.a_run("los", session_id="s1")))
        return seen, [m["content"] for m in seen[-1][0] if m["role"] == "tool"]

    async def test_its_own_tools_are_all_there_and_nothing_else_is_told(self):
        seen, _ = await self.talk()
        messages, tools = seen[0]
        self.assertEqual({"think", "final_answer", "ping", "read"}, {t["function"]["name"] for t in tools})
        prompt = "\n".join(str(m["content"]) for m in messages if m["role"] == "system")
        for text in ("- ping()", "- read(path: str, parts: list[str] = None)"):
            self.assertIn(text, prompt)
        for text in ("load_tools", "list_tools", "vfs", "No dynamic tools", "task_guid", "sandbox", "active_rules"):
            self.assertNotIn(text, prompt)
        parts = next(t for t in tools if t["function"]["name"] == "read")["function"]["parameters"]["properties"]["parts"]
        self.assertEqual({"type": "string"}, parts["items"])

    async def test_loading_tools_stays_the_default(self):
        for builder in (self.builder(f"{self.name}_a"), self.builder(f"{self.name}_b").with_only_custom_tools()):
            agent, session = await self.session(builder.add_tool(ping))
            engine, ctx = agent._get_execution_engine(), ExecutionContext(session_id="s1")
            engine._current_session = session
            names = {t["function"]["name"] for t in engine._get_tool_definitions(ctx)}
            self.assertLessEqual({"list_tools", "load_tools", "list_skills", "task_guid", "shift_focus"}, names)
            self.assertNotIn("ping", names)             # until it is loaded
            self.assertIn("load_tools", engine._build_dynamic_system_prompt(ctx))
            self.assertIn("vfs:/notes", engine._build_static_system_prompt(ctx, session))

    async def test_a_wrong_call_says_how_it_is_called(self):
        _, (wrong, unknown, load, good) = await self.talk(("read", {"file": "a"}), ("vfs_view", {"path": "a"}),
                                                          ("load_tools", {"tools": ["read"]}), ("read", {"path": "ab"}))
        for text in (wrong, unknown, load):
            self.assertIn("- read(path: str", text)
        self.assertIn("no tool vfs_view", unknown)
        self.assertEqual("abab", good)

    async def test_a_long_answer_is_no_dead_end(self):
        _, results = await self.talk(("read", {"path": "gross"}), ("read", {"path": "gross"}))
        for text in results:
            self.assertTrue(text.startswith("xxx") and text.endswith("ENDE"), text[:200])
            self.assertNotIn("vfs", text)

    async def test_without_the_switches_nothing_changes(self):
        agent, session = await self.session(self.builder())
        self.assertLessEqual({"vfs_shell", "sandbox_shell", "index_global_memory", "vfs_share_mount"},
                             self.session_tools(agent))
        self.assertEqual(session.vfs.mounts["/global"].local_path, os.path.abspath(get_global_vfs().local_path))
        self.assertIn("Host-weit geteilt", session.vfs.files["/vfs_guide.md"].content)

    async def test_building_does_not_register_the_agent(self):
        await self.session(self.builder().with_only_custom_tools().with_private_global(self.tmp / "g"))
        self.assertNotIn(self.name, self.isaa.config.get("agents-name-list", []))
        self.assertNotIn(f"agent-instance-{self.name}", self.isaa.config)

    # -- /global ----------------------------------------------------------------
    async def test_private_global_is_separate_in_both_directions(self):
        shared, mark = get_global_vfs(), f"iso_{uuid.uuid4().hex}.md"
        shared.write_file(mark, "from all")
        self.addCleanup(shared.delete_file, mark)
        _, one = await self.session(self.builder().with_private_global(self.tmp / "one"))
        _, two = await self.session(self.builder(self.name + "b").with_private_global(self.tmp / "two"))
        self.assertFalse(one.vfs.read(f"/global/{mark}")["success"])
        # a file of the same name goes to the own folder and leaves the shared one alone
        self.assertTrue(one.vfs.write(f"/global/{mark}", "mine")["success"])
        self.assertEqual((self.tmp / "one" / mark).read_text(), "mine")
        self.assertEqual(shared.read_file(mark)["content"], "from all")
        self.assertFalse(two.vfs.read(f"/global/{mark}")["success"])
        self.assertTrue(one.vfs.delete(f"/global/{mark}")["success"])
        self.assertTrue(shared.read_file(mark)["success"])

    async def test_nothing_reaches_the_shared_memory(self):
        agent, session = await self.session(self.builder().with_private_global(self.tmp / "g"))
        self.assertFalse(self.session_tools(agent) & _SHARED_TOOLS)
        session.vfs.write("/global/note.md", "secret")
        indexer = VFSMemoryIndexer(session)
        self.assertFalse(indexer._eligible("/global/note.md"))
        self.assertNotEqual(indexer._space_for("/global/note.md"), GLOBAL_INDEX_SPACE)
        with mock.patch.object(session._chat_session, "get_reference", mock.AsyncMock(return_value=[])) as asked:
            await session.get_reference("note", concepts=True)
        self.assertNotIn(GLOBAL_INDEX_SPACE, asked.call_args.kwargs["extra_spaces"])

    async def test_vault_stays_outside(self):
        (self.tmp / "vault").mkdir()
        with mock.patch("toolboxv2.tb_core.localUI.vault.current", return_value=self.tmp / "vault"):
            _, private = await self.session(self.builder().with_private_global(self.tmp / "g"))
            _, normal = await self.session(self.builder(self.name + "b"))
        self.assertNotIn("/vault", private.vfs.mounts)
        self.assertIn("/vault", normal.vfs.mounts)

    async def test_a_folder_that_cannot_be_used_stops_the_agent(self):
        (self.tmp / "file").write_text("x")
        with self.assertRaises(OSError):
            await self.session(self.builder().with_private_global(self.tmp / "file"))

    async def test_default_folders_differ_per_agent(self):
        a, b = (self.builder(n).with_private_global().config.private_global for n in ("x y", "x-y"))
        self.assertNotEqual(a, b)

    async def test_guide_tells_the_truth(self):
        _, session = await self.session(self.builder().with_private_global(self.tmp / "g"))
        guide = session.vfs.files["/vfs_guide.md"].content
        self.assertNotIn("Host-weit geteilt", guide)
        self.assertNotIn("sync ins VFS", guide)
        self.assertIn("nur lesbar", guide)

    async def test_sub_agents_docker_and_lsp_can_be_switched_off(self):
        for on in (True, False):
            b = self.builder(f"{self.name}_{on}").with_only_custom_tools(keep=["sandbox_shell"])
            if not on:
                b.with_sub_agents(False).with_docker(False).with_lsp(False)
            agent, session = await self.session(b, sid=f"s_{on}")
            engine = agent._get_execution_engine()
            engine._current_session = session
            names = {t["function"]["name"] for t in engine._get_tool_definitions(ExecutionContext(session_id=f"s_{on}"))}
            self.assertEqual(on, "spawn_sub_agent" in names)
            self.assertIn("sandbox_shell", names)
        self.assertEqual((False, False), (agent.amd.enable_docker, agent.amd.enable_lsp))

    async def test_a_port_that_somebody_else_took_is_tried_again(self):
        calls = []

        def docker(*args, **kw):
            calls.append(args)
            taken = args[0] == "run" and sum(c[0] == "run" for c in calls) == 1
            return mock.Mock(returncode=125 if taken or args[0] == "inspect" else 0, stdout="",
                             stderr="bind: address already in use" if taken else "")
        with mock.patch.object(sb, "_docker", docker), mock.patch.object(sb, "STATE_DIR", self.tmp):
            got = sb.DockerLifecycle(self.name)._ensure()
        self.assertTrue(got["success"], got)
        self.assertEqual(["inspect", "run", "rm", "run", "exec"], [c[0] for c in calls])

    async def test_shut_down_while_the_container_starts(self):
        box = sb.SandboxRegistry("x")
        stopped = []

        def ensure():
            box.shutdown()                              # somebody else, while docker is still busy
            return {"success": True, "base_url": "http://127.0.0.1:9"}
        with mock.patch.object(box.lifecycle, "ensure", ensure), \
                mock.patch.object(box.lifecycle, "stop", lambda: stopped.append(1)):
            self.assertFalse(box.backend_for_session("s")["success"])
        self.assertEqual((2, None), (len(stopped), box._base_url))      # the container that came up late is gone too

    async def test_config_survives_saving(self):
        config = (self.builder().with_only_custom_tools(keep=["look_at"]).with_private_global(self.tmp / "g")
                  .with_sandbox(import_dirs=[self.tmp], memory="1g").config)
        self.assertEqual(AgentConfig(**json.loads(config.model_dump_json())), config)

    # -- sandbox border ---------------------------------------------------------
    async def test_import_only_from_the_named_folders(self):
        project, other = self.tmp / "project", self.tmp / "project-secret"
        for folder in (project, other):
            folder.mkdir()
            (folder / "a.py").write_text("x")
        (project / "link.py").symlink_to(other / "a.py")
        _, session = await self.session(
            self.builder().with_private_global(self.tmp / "g").with_sandbox(import_dirs=[project]))
        backend = session._sandbox_backend = mock.Mock(workdir="/work/s1")
        backend.upload.return_value = backend.upload_dir.return_value = {"success": True}
        load = make_sandbox_import(session)
        self.assertTrue(load(str(project))["success"])               # a whole folder
        self.assertTrue(load(str(project / "a.py"))["success"])
        for closed in (other / "a.py", project / ".." / "project-secret", project / "link.py", "/etc/passwd"):
            self.assertIn("import blocked", load(str(closed)).get("stderr", ""), closed)

    async def test_an_empty_list_closes_the_border(self):
        _, session = await self.session(self.builder().with_sandbox(import_dirs=[]))
        session._sandbox_backend = mock.Mock(workdir="/work/s1")
        self.assertIn("import blocked", make_sandbox_import(session)(__file__)["stderr"])

    async def test_container_gets_only_the_private_folder(self):
        _, session = await self.session(self.builder().with_private_global(self.tmp / "g"))
        with mock.patch.dict(os.environ, {"TB_SANDBOX_MOUNTS": "/srv/x:/work/x"}):
            shown = make_sandbox_permissions(session)()["permissions"]["host_mounts"]
        self.assertEqual([(m["host"], m["sandbox"]) for m in shown],
                         [(str((self.tmp / "g").resolve()), "/work/global:ro")])


class SubAgents(Base, unittest.IsolatedAsyncioTestCase):
    """A sub-agent of an isolated agent stays inside the same private /global."""

    ENGINE = "v3"

    def tool(self, name, **args):
        return tc(name, **args)

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.private = tmp.name
        self.agent.amd.private_global = self.agent.session_manager.private_global = tmp.name

    async def test_files_of_a_sub_agent_stay_private(self):
        mark = f"{uuid.uuid4().hex}.md"
        await self.play([self.spawn(), fin("ok")],
                        [self.shell(f"write /global/sub/{self.out}/{mark} hallo"), fin("fertig")])
        self.assertEqual((Path(self.private) / "sub" / self.out / mark).read_text().strip(), "hallo")
        self.assertFalse(get_global_vfs().read_file(f"sub/{self.out}/{mark}")["success"])


@unittest.skipUnless(os.getenv("TB_SANDBOX_DOCKER"), "needs docker and TB_SANDBOX_DOCKER=<image>")
class RealContainers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for name, value in (("AIO_IMAGE", os.environ["TB_SANDBOX_DOCKER"]), ("STATE_DIR", self.tmp / "state"),
                            ("GLOBAL_DIR", self.tmp / "global")):
            p = mock.patch.object(sb, name, value)
            p.start()
            self.addCleanup(p.stop)

    def start(self, name, **kw):
        folder = self.tmp / name
        folder.mkdir(exist_ok=True)
        (folder / "note").write_text(name)
        life = sb.DockerLifecycle(name, sb.SandboxOptions(memory="128m", cpus=0.5, **kw), str(folder))
        self.addCleanup(life.stop)
        return life

    def test_parallel_start_limits_port_and_read_only_global(self):
        agents = [self.start(f"isotest-{uuid.uuid4().hex[:6]}-{i}") for i in range(4)]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda a: a.ensure(), agents))
        self.assertTrue(all(r["success"] for r in results), results)
        self.assertEqual(len({r["port"] for r in results}), 4)
        self.assertEqual(set(agents[0]._load()), {a.container for a in agents})
        for a in agents:
            info = json.loads(sb._docker("inspect", a.container).stdout)[0]["HostConfig"]
            self.assertEqual((info["Memory"], info["NanoCpus"]), (128 * 2**20, 5 * 10**8))
            self.assertEqual(info["PortBindings"]["8080/tcp"][0]["HostIp"], "127.0.0.1")
            self.assertEqual(sb._docker("exec", a.container, "cat", "/work/global/note").stdout, a.agent_name)
            self.assertNotEqual(
                sb._docker("exec", a.container, "ln", "-s", "/etc/passwd", "/work/global/x").returncode, 0)
        self.assertTrue(agents[0].ensure()["reused"])
        bigger = sb.DockerLifecycle(agents[0].agent_name, sb.SandboxOptions(memory="64m"), agents[0].private_global)
        self.assertFalse(bigger.ensure()["reused"])


if __name__ == "__main__":
    unittest.main()
