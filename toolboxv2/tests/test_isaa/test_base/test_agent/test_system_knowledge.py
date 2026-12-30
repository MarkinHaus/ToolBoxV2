"""ToolBox knowledge of an agent and its switch (specs: docs/devdocs/tb_way/isaa_system_knowledge).

Real isaa module, FlowAgent, engines and docs; only the LLM and the embedding are replaced."""
import ast
import asyncio
import inspect
import json
import os
import re
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import toolboxv2
from toolboxv2.mods.isaa import module as isaa_module
from toolboxv2.mods.isaa.base.Agent.builder import AgentConfig
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent
from toolboxv2.mods.isaa.base.Agent.sub_agent import current_sub
from toolboxv2.mods.isaa.base.Agent.types import AgentModelData
from toolboxv2.mods.isaa.extras import system_knowledge as sk
from toolboxv2.mods.isaa.extras.system_knowledge import search, tools
from toolboxv2.mods.isaa.extras.system_knowledge.commands import switch
from toolboxv2.tests.test_isaa.test_base.test_agent.test_sub_agents_engines import Base, Router, fin, tc

NAMES = {name for _, name, _, _ in tools.get_tools()}


def tokens(text):
    import tiktoken
    try:
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:  # its vocabulary comes from the network
        return len(text) // 3


class Switch(unittest.IsolatedAsyncioTestCase):
    """Default, the user's choice and every place that changes it."""

    def setUp(self):
        self.isaa = toolboxv2.get_app().get_mod("isaa")
        self.name = f"know_{uuid.uuid4().hex[:8]}"
        self.folder = Path(toolboxv2.get_app().data_dir) / "Agents" / self.name

    async def asyncTearDown(self):
        await self.isaa.delete_agent(self.name)

    async def build(self, choice=None):
        builder = self.isaa.get_agent_builder(self.name, add_base_tools=False).with_system_knowledge(choice)
        await self.isaa.register_agent(builder)
        return await self.isaa.get_agent(self.name)

    async def restart(self):
        """What a new process sees: only the agent.json."""
        self.isaa.config.pop(f"agent-instance-{self.name}", None)
        isaa_module.row_agent_builder_sto.pop(self.name, None)
        self.isaa.agent_data[self.name] = json.loads((self.folder / "agent.json").read_text(encoding="utf-8"))
        return await self.isaa.get_agent(self.name)

    def has(self, agent):
        found = {n for n in NAMES if agent.tool_manager.exists(n)}
        self.assertIn(found, (set(), NAMES), "all tools or none")
        self.assertEqual(bool(found), agent.system_knowledge)
        return bool(found)

    def test_only_self_has_it_unless_somebody_chose(self):
        for name in ("self", "tb-admin", "icli", "icli_admin", "tb_admin_coder", "Normal", "x"):
            self.assertEqual(name == "self", sk.effective(name, None), name)
            self.assertEqual((True, False), (sk.effective(name, True), sk.effective(name, False)), name)
        self.assertIsNone(AgentConfig(name="x").system_knowledge)
        for wrong in ("on", 1, 0, "false"):
            with self.assertRaises(ValueError):
                sk.valid(wrong)

    async def test_the_builder_decides_and_the_choice_survives_a_restart(self):
        self.assertFalse(self.has(await self.build()))
        self.assertTrue(self.has(await self.build(True)))
        self.assertTrue(self.has(await self.restart()))
        self.assertFalse(self.has(await self.build(False)))
        self.assertFalse(self.has(await self.restart()))

    async def test_the_agent_itself_changes_it_for_good(self):
        agent = await self.build()
        self.assertTrue(agent.set_system_knowledge(True))
        self.assertTrue(self.has(agent))
        agent = await self.restart()
        self.assertTrue(self.has(agent))
        self.assertFalse(agent.set_system_knowledge(None))
        self.assertFalse(self.has(agent))
        self.assertIsNone(json.loads((self.folder / "agent.json").read_text(encoding="utf-8"))["system_knowledge"])

    async def test_an_agent_that_is_not_built_yet_can_be_switched(self):
        await self.isaa.register_agent(self.isaa.get_agent_builder(self.name, add_base_tools=False))
        self.assertTrue(self.isaa.set_system_knowledge(self.name, True))
        self.assertTrue(self.has(await self.isaa.get_agent(self.name)))
        self.assertTrue(self.has(await self.restart()))

    async def test_a_rebuild_keeps_what_was_switched_at_runtime(self):
        agent = await self.build()
        agent.set_system_knowledge(True)
        self.isaa.config.pop(f"agent-instance-{self.name}")
        self.assertTrue(self.has(await self.isaa.get_agent(self.name)))

    async def test_the_command_of_both_terminals(self):
        agent = await self.build()
        for word, on in (("on", True), ("off", False), ("ON ", True), ("default", False)):
            switch(self.isaa, self.name, word)
            self.assertEqual(on, self.has(agent), word)
        before = switch(self.isaa, self.name)
        self.assertIn(self.name, before)
        self.assertFalse(agent.system_knowledge, "asking changes nothing")
        for name, word in ((self.name, "maybe"), ("no_such_agent", "on")):
            with self.assertRaises(ValueError):
                switch(self.isaa, name, word)

    async def test_the_web_interface(self):
        from toolboxv2.mods.isaa.ui.routes import agents
        from toolboxv2.mods.isaa.ui.tests.test_run_control import App, request
        agent, app = await self.build(), App()
        agents.register(app, {"isaa": self.isaa, "bridge": None})
        get, put = (app.routes[m, "/api/agents/{name}/config"] for m in ("GET", "PUT"))

        self.assertEqual((None, False), ((await get(self.name))["system_knowledge"],
                                         (await get(self.name))["system_knowledge_default"]))
        for choice in (True, False, None):
            answer = await self.call(put, self.name, request({"system_knowledge": choice}))
            self.assertIn("system_knowledge", str(answer))
            self.assertEqual(bool(choice), self.has(agent))
            self.assertIs(choice, (await get(self.name))["system_knowledge"])
        self.assertEqual(400, (await self.call(put, self.name, request({"system_knowledge": "yes"})))[0])
        await self.call(put, self.name, request({"system_knowledge": True}))
        self.assertTrue(self.has(await self.restart()))

    @staticmethod
    async def call(handler, *args):
        result = handler(*args)
        return await result if asyncio.iscoroutine(result) else result

    def test_every_tb_admin_flow_switches_it_on_and_respects_a_choice(self):
        root = Path(toolboxv2.__file__).parent / "flows"
        for file in ("isaa/icli.py", "mini/minicli.py", "mini/toolbox_admin.py"):
            code = (root / file).read_text(encoding="utf-8")
            self.assertRegex(code, r"if builder\.config\.system_knowledge is None:.*\n\s+builder\.with_system_knowledge\(True\)",
                             file)


class Player(Router):
    """A step that is an async function acts during the model call."""

    async def stream(self, *, messages=None, tools=None, **kw):
        self.now = messages
        if self.main and inspect.iscoroutinefunction(self.main[0]):
            self.main[0] = await self.main[0]()
        async for chunk in super().stream(messages=messages, tools=tools, **kw):
            yield chunk


class Runs(Base):
    """What the model gets: the same in both engines."""
    PROMPT = "TOOLBOX: You can look up ToolBoxV2"
    LOOK = []

    def setUp(self):
        super().setUp()
        engines = "toolboxv2.tests.test_isaa.test_base.test_agent.test_sub_agents_engines.Router"
        player = patch(engines, Player)
        player.start()
        self.addCleanup(player.stop)

    def seen(self, who="main"):
        return [(str(messages), json.dumps(defs, default=str)) for w, messages, defs in self.router.seen if w == who]

    async def test_switched_off_nothing_of_it_is_sent(self):
        await self.play([fin("ok")], [], query="bau mir einen neuen mod für die toolbox")
        for messages, defs in self.seen():
            self.assertNotIn(self.PROMPT, messages)
            self.assertNotIn("ToolBox: mod", messages)
            self.assertFalse([n for n in NAMES if n in messages + defs])

    async def test_switched_on_another_task_gets_one_line_only(self):
        self.agent.set_system_knowledge(True)
        await self.play([fin("ok")], [], query="wie wird das wetter")
        messages, defs = self.seen()[0]
        self.assertEqual(1, messages.count(self.PROMPT))
        self.assertNotIn("ToolBox: ", messages)
        self.assertFalse([n for n in NAMES if n + '"' in defs])

    async def test_on_and_off_again_leaves_the_first_prompt(self):
        await self.play([fin("ok")], [], session="a")
        first = self.router.seen[0][1][0]
        self.agent.set_system_knowledge(True)
        await self.play([fin("ok")], [], session="b")
        self.assertNotEqual(first, self.router.seen[0][1][0])
        self.agent.set_system_knowledge(False)
        await self.play([fin("ok")], [], session="c")
        self.assertEqual(first, self.router.seen[0][1][0])

    async def test_a_running_run_keeps_its_tools(self):
        self.agent.set_system_knowledge(True)
        during = []

        async def off():
            self.agent.set_system_knowledge(False)
            during.append(self.agent.tool_manager.exists("tb_guide"))
            return fin("ok")
        await self.play([off], [])
        self.assertEqual([True], during)
        await self.play([fin("ok")], [], session="s2")
        self.assertFalse(self.agent.tool_manager.exists("tb_guide"))
        self.assertNotIn(self.PROMPT, self.seen()[0][0])

    async def test_the_line_names_tools_this_engine_can_call(self):
        self.agent.set_system_knowledge(True)
        results = await self.play([*self.LOOK, fin("ok")], [])
        self.assertIn("create_mod(name, template, description)", str(results))
        for call in re.findall(r"(load_tools|tool)\(", sk.prompt_line(self.agent, page=self.ENGINE == "page")):
            self.assertIn(f'"name": "{call}"', self.seen()[0][1])


class V3(Runs, unittest.IsolatedAsyncioTestCase):
    ENGINE = "v3"
    LOOK = [tc("load_tools", tools=["tb_guide"]), tc("tb_guide", topic="mod")]

    async def test_switched_on_a_task_about_mods_brings_the_guide(self):
        self.agent.set_system_knowledge(True)
        await self.play([fin("ok")], [], query="bau mir einen neuen mod für die toolbox")
        messages, defs = self.seen()[0]
        self.assertEqual(1, messages.count(self.PROMPT))
        self.assertIn("ToolBox: mod", messages)
        self.assertIn('"create_mod"', defs)

    async def test_a_mod_from_the_first_word_to_the_checked_result(self):
        """The whole way of the guide, with the tools the agent really has."""
        self.agent.set_system_knowledge(True)
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"TB_HOME": home}):
            code = re.search(r"```python\n(.+?)```", sk.guide("mod"), re.S)[1].replace("MyMod", "KnowWay")

            async def mount():
                folder = re.search(r"vfs_mount\('(.+?)', '(.+?)'\)", "\n".join(str(m.get("content")) for m in self.router.now))
                self.file = next(Path(home).rglob("KnowWay*.py"))
                return tc("vfs_mount", local_path=folder[1], vfs_path=folder[2])

            async def write():
                return tc("vfs_shell", reason="code", command=f"write /KnowWay/{self.file.name} <<'EOF'\n{code}\nEOF")
            answers = await self.play([tc("create_mod", name="KnowWay", template="basic", description="adds"), mount, write,
                                       tc("check_mod", name="KnowWay", function="add", args='{"a": 1}'), fin("ok")], [],
                                      query="bau mir einen neuen mod für die toolbox, der addiert")
            self.assertIn("return Result.ok(data=a + b)", self.file.read_text(encoding="utf-8"), answers)
        self.assertIn("add returned: 3", str(answers))

    async def test_a_web_app_from_the_first_word_to_the_link(self):
        from toolboxv2.tb_core.localUI import own_apps
        from toolboxv2.tb_web import FastTB
        self.agent.set_system_knowledge(True)
        code = re.search(r"```python\n(.+?)```", sk.guide("app"), re.S)[1]
        said = lambda: "\n".join(str(m.get("content")) for m in self.router.now)      # noqa: E731
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"TB_HOME": home}):
            ui = FastTB("UI")
            with patch.object(own_apps, "_owner", None):
                own_apps.attach(ui)

                async def mount():
                    folder = re.search(r"vfs_mount\('(.+?)', '(.+?)'\)", said())
                    return tc("vfs_mount", local_path=folder[1], vfs_path=folder[2])

                async def write():
                    return tc("vfs_shell", reason="code", command=f"write /know_notes/app.py <<'EOF'\n{code}\nEOF")
                answers = await self.play([tc("create_app", name="know_notes", title="Notes"), mount, write,
                                           tc("publish_app", name="know_notes"), fin("ok")], [],
                                          query="bau mir eine web-app für meine notizen")
                self.assertIn('"create_app"', self.seen()[0][1], "the guide brings its tools")
                self.assertTrue(ui.resolve_route("/apps/know_notes/api/notes/monday", "POST"), answers)
                self.assertIn("/apps/know_notes/", str(answers))
                (own_apps.folder() / "know_notes" / "app.py").write_text("1 / 0", encoding="utf-8")
                self.assertIn("ZeroDivisionError", await tools.publish_app("know_notes"))
                self.assertIn("app:know_notes", await tools.tb_search("notes", "app"))
                self.assertIn("1 / 0", await tools.tb_read("app:know_notes"))
                self.assertIn("files stay", await tools.unpublish_app("know_notes"))
                self.assertIsNone(ui.resolve_route("/apps/know_notes/", "GET"))

    async def test_the_line_is_not_for_sub_agents(self):
        self.agent.set_system_knowledge(True)
        for engine in ("v3", "page"):
            with patch.dict(os.environ, {"ISAA_SUB_AGENT_ENGINE": engine}):
                await self.play([self.spawn(wait=True), fin("ok")], [fin("EINS")], session=engine)
            self.assertTrue(self.seen("sub"))
            for messages, _ in self.seen("sub"):
                self.assertNotIn(self.PROMPT, messages)


class Page(Runs, unittest.IsolatedAsyncioTestCase):
    ENGINE = "page"
    LOOK = [tc("tool", name="tb_guide", args={"topic": "mod"})]

    def setUp(self):
        super().setUp()
        self.agent.amd.engine = "page"

    async def test_the_guide_is_offered_and_can_be_activated(self):
        from toolboxv2.mods.isaa.base.Agent.page import isaa as page
        self.agent.set_system_knowledge(True)
        with patch.object(page, "_latest_query", lambda _s: "bau mir einen neuen mod"):
            self.assertIn("ToolBox: mod", await page._skills_hook(self.agent)(None, None))
            self.agent.set_system_knowledge(False)
            self.assertNotIn("ToolBox: mod", await page._skills_hook(self.agent)(None, None))
        self.assertIsNone(page._skill_loader(self.agent)("ToolBox: mod"))
        self.agent.set_system_knowledge(True)
        found = page._skill_loader(self.agent)("ToolBox: mod")
        self.assertEqual((sk.guide("mod"), True), (found["instruction"], "create_mod" in found["tools"]))


class Tools(unittest.IsolatedAsyncioTestCase):

    async def test_a_sub_agent_looks_up_but_creates_nothing(self):
        funcs = {name: f for f, name, _, _ in tools.get_tools()}
        token = current_sub.set("sub_1")
        try:
            for name, args in (("create_mod", ("SubMod",)), ("check_mod", ("SubMod",)),
                               ("create_flow", ("sub_flow", "Sub", [])), ("edit_flow", ("sub_flow", [])),
                               ("create_app", ("sub_app",)), ("publish_app", ("sub_app",)), ("unpublish_app", ("sub_app",))):
                self.assertIn("sub-agent can only look up", await funcs[name](*args), name)
            self.assertIn("create_mod", funcs["tb_guide"]("mod"))
            self.assertTrue(await funcs["tb_search"]("manifest", "docs"))
        finally:
            current_sub.reset(token)

    async def test_a_tool_of_the_user_with_the_same_name_stays(self):
        agent = FlowAgent(AgentModelData(name="own_tool", fast_llm_model="m", complex_llm_model="m",
                                         enable_docker=False, enable_lsp=False), auto_load_checkpoint=False)
        agent.set_system_knowledge(True)
        agent.add_tool(lambda: "mine", name="tb_guide", description="mine")
        agent.set_system_knowledge(False)
        self.assertEqual(["tb_guide"], [n for n in NAMES if agent.tool_manager.exists(n)])

    async def test_mistakes_come_back_as_text(self):
        self.assertIn("No guide", tools.tb_guide("nope"))
        self.assertIn("kind is", await tools.tb_search("x", "nope"))
        self.assertIn("No hits", await tools.tb_search("qqqzzzxxx"))
        self.assertIn("template is one of", await tools.create_mod("X", "workflow"))
        self.assertIn("no JSON", await tools.check_mod("X", "f", "{"))
        self.assertIn("JSON object", await tools.check_mod("X", "f", "[1]"))
        for ref in ("docs:nope.md", "docs:../setup.py", "docs:../../../../etc/passwd", "guide:../search.py", "pkg:../setup.py",
                    "mod:NoSuch", "flow:nope", "nonsense", ""):
            self.assertTrue((await tools.tb_read(ref)).startswith("Error"), ref)
        self.assertIn("pages", await tools.tb_read("guide:mod", 99))

    async def test_every_page_of_a_long_document_can_be_read(self):
        whole = search.read("docs:runtime/service_manager.md")
        parts, n = [], 1
        while True:
            text = await tools.tb_read("docs:runtime/service_manager.md", n)
            parts.append(text.split("\n\n[page ")[0])
            self.assertLessEqual(len(parts[-1]), search.PAGE)
            if "next: tb_read" not in text:
                break
            n += 1
        self.assertGreater(n, 1)
        self.assertEqual(re.sub(r"\s", "", whole), re.sub(r"\s", "", "".join(parts)))


class NewMods(unittest.IsolatedAsyncioTestCase):
    """create_mod and check_mod in a TB_HOME of their own, with the process they really use."""

    async def asyncSetUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        env = patch.dict(os.environ, {"TB_HOME": home.name})
        env.start()
        self.addCleanup(env.stop)

    async def test_every_template_loads_and_nothing_is_overwritten(self):
        names = {t: f"Know{t.title().replace('_', '')}" for t in tools.TEMPLATES}
        for template, name in names.items():
            self.assertIn(f"Created {self.home}", await tools.create_mod(name, template, "x"))
        results = await asyncio.gather(*(tools.check_mod(n) for n in names.values()))
        self.assertEqual([], [r for r in results if not r.startswith("OK")])
        file = next(self.home.rglob("KnowBasic*.py"))
        file.write_text("mine", encoding="utf-8")
        self.assertIn("Error", await tools.create_mod("KnowBasic", "basic", "x"))
        self.assertEqual("mine", file.read_text(encoding="utf-8"))

    async def test_mods_and_flows_land_where_the_user_loads_theirs(self):
        from toolboxv2.tb_core.localUI import catalog
        from toolboxv2.utils.system.code_paths import home_dirs
        blocks = json.loads(re.search(r"```json\n(.+?)```", sk.guide("flow"), re.S)[1])
        create_flow = next(f for f, n, _, _ in tools.get_tools() if n == "create_flow")
        await tools.create_mod("KnowPlace", "basic", "x")
        await create_flow("know_place", "Place", blocks)
        self.assertEqual((self.home / "mods", self.home / "flows"), home_dirs())
        for kind, name, folder in (("mod", "KnowPlace", "mods"), ("flow", "know_place", "flows")):
            item = catalog.find(catalog.load(), kind, name)
            self.assertEqual("home", item["source"])
            self.assertEqual(self.home / folder, Path(item["path"]).parent)

    async def test_the_check_calls_a_function_and_shows_every_kind_of_mistake(self):
        guide = re.search(r"```python\n(.+?)```", sk.guide("mod"), re.S)[1]
        folder = self.home / "mods"
        folder.mkdir()
        broken = {"KnowRaise": "\n\n@export(mod_name=Name, version=version)\ndef bad():\n    raise ValueError('KAPUTT')\n",
                  "KnowImport": "\nimport no_such_package\n", "KnowSyntax": "\ndef (:\n",
                  "KnowName": "", "KnowExit": "\nimport os\nos._exit(3)\n",
                  "KnowStart": "\n\n@export(mod_name=Name, version=version, initial=True)\ndef start():\n    1 / 0\n"}
        (folder / "KnowAdd.py").write_text(guide.replace("MyMod", "KnowAdd"), encoding="utf-8")
        for name, more in broken.items():
            (folder / f"{name}.py").write_text(guide.replace("MyMod", "Other" if name == "KnowName" else name) + more,
                                               encoding="utf-8")
        wants = [("KnowAdd", "add", '{"a": 1}', "add returned: 3"), ("KnowRaise", "bad", "", "KAPUTT"),
                 ("KnowImport", "", "", "no_such_package"), ("KnowSyntax", "", "", "invalid syntax"),
                 ("KnowName", "", "", "it has to be 'KnowName'"), ("KnowExit", "", "", "exit code 3"),
                 ("KnowStart", "", "", "division by zero"), ("NoSuchMod", "", "", "no mod")]
        results = await asyncio.gather(*(tools.check_mod(n, f, a) for n, f, a, _ in wants))
        for (name, *_, want), result in zip(wants, results):
            self.assertIn(want, result, name)
            self.assertEqual(name == "KnowAdd", result.startswith("OK"), result)


class Search(unittest.IsolatedAsyncioTestCase):
    QUESTIONS = [
        ("Wie erstelle ich einen Mod?", "guide:mod"), ("how do I create a mod", "guide:mod"),
        ("Wie baue ich einen Flow?", "guide:flow"), ("create a flow", "guide:flow"),
        ("TB way OODA", "guide:tb_way"), ("Regeln tb way", "guide:tb_way"),
        ("FastTB websocket", "docs:runtime/fasttb.md"), ("Hintergrundlauf in FastTB", "docs:runtime/fasttb.md"),
        ("background run FastTB", "docs:runtime/fasttb.md"),
        ("Wo liegen die Pfade TB_HOME?", "docs:devdocs/tb_way/tb_manifest/01_aufbau.md"),
        ("log senden openobserve", "docs:devdocs/tb_way/tb_logger/03_verwendung.md"),
        ("Texte übersetzen zwei Sprachen", "pkg:tb_core/lang/README.md"),
        ("translate texts two languages", "pkg:tb_core/lang/README.md"),
        ("tests ausführen tb --test", "guide:tb_way"), ("how to run tests", "guide:tb_way"),
        ("Nachrichten zwischen Prozessen", "pkg:tb_com/README.MD"),
        ("daten speichern blob", "docs:storage/ref_blobdb.md"),
        ("isaa sub agents", "docs:devdocs/tb_way/isaa_sub_agents/specs.md"),
        ("mod manager", "docs:mods/CloudM/mod_manager.md"),
    ]

    def test_german_and_english_questions_find_the_page(self):
        missed = []
        for question, page in self.QUESTIONS:
            refs = [ref for ref, *_ in search.search_docs(question, 3)]
            if page not in {ref.split("#")[0] for ref in refs}:
                missed.append((question, page, refs))
        self.assertEqual([], missed)

    def test_every_hit_can_be_read(self):
        for question, _ in self.QUESTIONS:
            for ref, *_ in search.search_docs(question, 6) + search.search_catalog(question, "", 5):
                self.assertTrue(search.read(ref).strip(), ref)

    async def test_an_answer_stays_short(self):
        for question, _ in self.QUESTIONS:
            self.assertLess(len(await tools.tb_search(question)), 4500, question)  # about 1,500 tokens

    async def test_the_code_is_searched_too(self):
        self.assertIn("fn:", await tools.tb_search("version", "function"))
        self.assertIn("mod:isaa", await tools.tb_search("isaa", "mod"))
        self.assertIn("flow:", await tools.tb_search("icli", "flow"))


class Guides(unittest.TestCase):
    """A guide may name only what exists."""

    def test_size(self):
        self.assertLessEqual(max(tokens(sk.LINE), tokens(sk.PAGE_LINE)), 80)
        for topic in sk.TOPICS:
            self.assertLessEqual(tokens(sk.guide(topic)), 700, topic)

    def test_tools_and_references_exist(self):
        known = NAMES | {"load_tools", "vfs_mount", "vfs_shell"}
        for topic in sk.TOPICS:
            text = sk.guide(topic)
            for ref in re.findall(r"`((?:docs|pkg):[^`]+)`", text):
                self.assertTrue(search.read(ref), f"{topic}: {ref}")
            for name in re.findall(r"`((?:tb_guide|tb_search|tb_read|\w+_(?:mod|flow|flows|functions)))\(", text):
                self.assertIn(name, known, topic)
            self.assertLessEqual(set(sk._TRIGGERS[topic][0]), known)
        self.assertLessEqual(set(re.findall(r"tb_(?:guide|search|read)", sk.LINE)), known)

    def test_commands_exist(self):
        import subprocess
        import sys
        text = subprocess.run([sys.executable, "-m", "toolboxv2", "help"], capture_output=True, text=True, timeout=100,
                              stdin=subprocess.DEVNULL)
        text = text.stdout + text.stderr
        for command in ("local-ui", "status", "logs", "manifest"):
            self.assertIn(command, text)

    def test_the_example_mod_and_the_example_flow_are_valid(self):
        code = re.search(r"```python\n(.+?)```", sk.guide("mod"), re.S)[1]
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.ImportFrom):
                module = __import__(node.module, fromlist=["x"])
                for alias in node.names:
                    self.assertTrue(hasattr(module, alias.name), alias.name)
        from toolboxv2.tb_core.localUI import flow_tools
        blocks = json.loads(re.search(r"```json\n(.+?)```", sk.guide("flow"), re.S)[1])
        name = f"guide_{uuid.uuid4().hex[:6]}"
        create = next(f for f, n, _, _ in flow_tools.get_tools() if n == "create_flow")
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"TB_HOME": home}):
            answer = create(name, "Guide", blocks)
            self.assertNotRegex(str(answer), "(?i)error|fehler", answer)
            self.assertTrue(list(Path(home).rglob(f"{name}*")), answer)

    def test_a_paused_run_gets_its_guide_back(self):
        agent = FlowAgent(AgentModelData(name="self", fast_llm_model="m", complex_llm_model="m",
                                         enable_docker=False, enable_lsp=False), auto_load_checkpoint=False)
        self.assertTrue(agent.system_knowledge)
        for topic in sk.TOPICS:
            self.assertEqual(sk.guide(topic), sk.guide_by_id(agent, sk.guide_id(topic)).instruction)
        self.assertIsNone(sk.guide_by_id(agent, "something_else"))
        agent.amd.system_knowledge = False
        self.assertIsNone(sk.guide_by_id(agent, sk.guide_id("mod")))


if __name__ == "__main__":
    unittest.main()
