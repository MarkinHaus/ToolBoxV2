"""Skills of `npx skills add` and the switch for them (extras/npx_skills).

Real isaa module, FlowAgent and engines; only the LLM, the embedding and npx itself are replaced."""
import asyncio
import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import toolboxv2
from toolboxv2.mods.isaa import module as isaa_module
from toolboxv2.mods.isaa.extras import npx_skills as ns
from toolboxv2.mods.isaa.extras.npx_skills import commands
from toolboxv2.tests.test_isaa.test_base.test_agent.test_sub_agents_engines import Base, fin, tc


def put(root: Path, name: str, text: str = "Say BANANA.", description: str = "Use for fruit", files=()):
    folder = root / ".agents" / "skills" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{text}\n", encoding="utf-8")
    for f, content in dict(files).items():
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_text(content, encoding="utf-8")
    return folder


class Folders:
    """A home and a project of its own."""

    def folders(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.home, self.project = root / "home", root / "project"
        self.home.mkdir()
        self.project.mkdir()
        for p in (patch.object(ns, "global_folder", lambda: self.home / ns.FOLDER),
                  patch.object(ns, "project", lambda: self.project),
                  patch.object(commands, "project", lambda: self.project),
                  patch.object(ns, "_trust_file", lambda: root / "trust.json")):
            p.start()
            self.addCleanup(p.stop)

    names = staticmethod(lambda: [(s.name, s.scope) for s in ns.installed()])


class Reading(Folders, unittest.TestCase):
    def setUp(self):
        self.folders()

    def test_a_project_counts_only_after_it_was_trusted_and_then_wins(self):
        put(self.home, "a")
        put(self.project, "a")
        put(self.project, "b")
        self.assertEqual([("a", "global")], self.names())
        self.assertEqual(["a", "b"], [s.name for s in ns.waiting()])
        ns.trust()
        self.assertEqual([("a", "project"), ("b", "project")], self.names())
        self.assertEqual([], ns.waiting())
        ns.trust(yes=False)
        self.assertEqual([("a", "global")], self.names())

    def test_the_home_folder_is_no_project(self):
        put(self.home, "a")
        with patch.object(ns, "project", lambda: self.home):
            self.assertEqual(([("a", "global")], []), (self.names(), ns.waiting()))

    def test_changes_removal_and_broken_skills(self):
        folder = put(self.home, "a")
        (self.home / ns.FOLDER / "broken").mkdir()
        (self.home / ns.FOLDER / "broken" / "SKILL.md").write_text("no frontmatter", encoding="utf-8")
        self.assertEqual([("a", "global")], self.names())
        put(self.home, "a", description="Another and longer one\n")
        self.assertEqual("Another and longer one", ns.installed()[0].description)
        shutil.rmtree(folder)
        self.assertEqual([], self.names())

    def test_many_skills_stay_short(self):
        for i in range(60):
            put(self.home, f"skill-{i:02}", description="x" * 1000)
        block = ns._block(ns.installed())
        self.assertLess(len(block), ns.INDEX_CHARS + 60 * 15 + len(ns.HEAD))
        self.assertIn("- skill-59", block)

    def test_only_self_unless_somebody_chose(self):
        for name in ("self", "x"):
            self.assertEqual(name == "self", ns.effective(name, None))
            self.assertEqual((True, False), (ns.effective(name, True), ns.effective(name, False)))
        with self.assertRaises(ValueError):
            ns.valid("on")


class Switch(Folders, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folders()
        self.isaa = toolboxv2.get_app().get_mod("isaa")
        self.name = f"npx_{uuid.uuid4().hex[:8]}"
        self.file = Path(toolboxv2.get_app().data_dir) / "Agents" / self.name / "agent.json"

    async def asyncTearDown(self):
        await self.isaa.delete_agent(self.name)

    async def build(self):
        await self.isaa.register_agent(self.isaa.get_agent_builder(self.name, add_base_tools=False))
        return await self.isaa.get_agent(self.name)

    async def test_the_choice_survives_a_restart(self):
        agent = await self.build()
        self.assertFalse(agent.npx_skills)
        self.assertTrue(agent.set_npx_skills(True))
        self.isaa.config.pop(f"agent-instance-{self.name}", None)
        isaa_module.row_agent_builder_sto.pop(self.name, None)
        self.isaa.agent_data[self.name] = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertTrue((await self.isaa.get_agent(self.name)).npx_skills)

    async def test_an_agent_that_is_not_built_yet(self):
        await self.isaa.register_agent(self.isaa.get_agent_builder(self.name, add_base_tools=False))
        self.assertTrue(self.isaa.set_npx_skills(self.name, True))
        self.assertTrue((await self.isaa.get_agent(self.name)).npx_skills)

    async def test_the_command(self):
        agent = await self.build()
        put(self.project, "mine")
        for word, on in (("on", True), ("off", False), ("default", False)):
            await commands.run(self.isaa, self.name, f"npx {word}")
            self.assertEqual(on, agent.npx_skills, word)
        self.assertIn("mine", await commands.run(self.isaa, self.name, "npx"))
        await commands.run(self.isaa, self.name, "trust")
        self.assertEqual([("mine", "project")], self.names())
        with self.assertRaises(ValueError):
            await commands.run(self.isaa, self.name, "npx maybe")

        async def install(args):
            self.assertEqual(["add", "o/r", "-g", "-a", "universal", "-y", "--skill", "new"], args)
            put(self.home, "new")
            return ""
        with patch.object(commands, "_npx", install):
            answer = await commands.run(self.isaa, self.name, "add o/r --skill new")
        self.assertIn("new", answer)
        self.assertIn("/skill npx on", answer, "this agent does not read them")
        with patch.object(commands, "_npx", AsyncMock(return_value="")), self.assertRaises(ValueError):
            await commands.run(self.isaa, self.name, "remove nothing")

    def test_only_harmless_words_reach_npx(self):
        for words in (["o/r", "--copy"], ["-a", "claude-code"], ["o/r&calc"], ["$(id)"], [], ["a", "b"]):
            with self.assertRaises(ValueError, msg=words):
                commands.npx_args("add", words)
        self.assertEqual(["remove", "a", "-g", "-y"], commands.npx_args("remove", ["a"]))

    async def test_the_web_interface(self):
        from toolboxv2.mods.isaa.ui.routes import agents, skills
        from toolboxv2.mods.isaa.ui.tests.test_run_control import App, request
        agent, app = await self.build(), App()
        for route in (agents, skills):
            route.register(app, {"isaa": self.isaa, "bridge": None})
        put(self.home, "fruit")

        async def call(method, path, *args):
            result = app.routes[method, path](self.name, *args)
            return await result if asyncio.iscoroutine(result) else result
        config, listed = "/api/agents/{name}/config", "/api/agents/{name}/skills"
        self.assertIs(False, (await call("GET", config))["npx_skills_default"])
        self.assertNotIn("npx", [s["source"] for s in await call("GET", listed)])
        await call("PUT", config, request({"npx_skills": True}))
        self.assertTrue(agent.npx_skills)
        self.assertEqual(["fruit"], [s["name"] for s in await call("GET", listed) if s["source"] == "npx"])
        self.assertEqual(400, (await call("PUT", config, request({"npx_skills": "yes"})))[0])


class Runs(Folders, Base):
    def setUp(self):
        super().setUp()
        self.folders()
        put(self.home, "fruit", text="Say BANANA.\n" + "More about it.\n" * 600 + "THE END", files={"references/deep.md": "DEEP TEXT"})

    def prompts(self, who="main"):
        return [str(messages) for w, messages, _ in self.router.seen if w == who]

    async def test_switched_off_nothing_is_sent(self):
        await self.play([fin("ok")], [])
        self.assertNotIn(ns.HEAD, self.prompts()[0])

    async def test_listed_then_activated_with_its_files(self):
        self.agent.set_npx_skills(True)
        await self.play([tc("activate_skill", **{self.ARG: "fruit"}), fin("ok")], [], session="s")
        first, second = self.prompts()[:2]
        self.assertEqual(1, first.count("- fruit: Use for fruit"))
        self.assertNotIn("BANANA", first)
        self.assertIn("BANANA", second)
        self.assertIn("THE END", second, "a long text arrives whole")
        self.assertIn("vfs:/skills/fruit", second)
        vfs = self.agent.session_manager.get("s").vfs
        self.assertIn("DEEP TEXT", str(vfs.read("/skills/fruit/references/deep.md")))
        self.assertFalse(vfs.write("/skills/fruit/references/deep.md", "x")["success"])
        self.assertNotIn("npx_fruit", self.agent.session_manager.skills_manager.to_checkpoint()["skills"])

    async def test_a_removed_skill_is_gone_in_the_next_run(self):
        self.agent.set_npx_skills(True)
        await self.play([fin("ok")], [], session="a")
        self.assertIn("- fruit", self.prompts()[0])
        shutil.rmtree(self.home / ns.FOLDER / "fruit")
        await self.play([fin("ok")], [], session="b")
        self.assertNotIn(ns.HEAD, self.prompts()[0])


class V3(Runs, unittest.IsolatedAsyncioTestCase):
    ARG = "skill_id"

    async def test_sub_agents_do_not_get_the_list(self):
        self.agent.set_npx_skills(True)
        for engine in ("v3", "page"):
            with patch.dict(os.environ, {"ISAA_SUB_AGENT_ENGINE": engine}):
                await self.play([self.spawn(wait=True), fin("ok")], [fin("EINS")], session=engine)
            self.assertTrue(self.prompts("sub"))
            for prompt in self.prompts("sub"):
                self.assertNotIn(ns.HEAD, prompt)


class Page(Runs, unittest.IsolatedAsyncioTestCase):
    ARG = "name"

    def setUp(self):
        super().setUp()
        self.agent.amd.engine = "page"


@unittest.skipUnless(os.environ.get("TB_TEST_NPX") and shutil.which("npx"), "TB_TEST_NPX=1 runs the real npx")
class RealNpx(unittest.IsolatedAsyncioTestCase):
    async def test_add_and_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, source = Path(tmp).resolve() / "home", Path(tmp).resolve() / "repo"
            home.mkdir()
            shutil.copytree(put(Path(tmp) / "x", "real-one", files={"references/a.md": "A"}), source / "skills" / "real-one")
            env = {"HOME": str(home), "USERPROFILE": str(home), "DISABLE_TELEMETRY": "1"}
            with patch.dict(os.environ, env), patch.object(ns, "project", lambda: home):
                isaa = toolboxv2.get_app().get_mod("isaa")
                self.assertIn("real-one", await commands.run(isaa, "self", f"add {source}"))
                self.assertEqual(["real-one"], [s.name for s in ns.installed()])
                self.assertIn("real-one", await commands.run(isaa, "self", "remove real-one"))
                self.assertEqual([], ns.installed())


del Runs, Base
if __name__ == "__main__":
    unittest.main()
