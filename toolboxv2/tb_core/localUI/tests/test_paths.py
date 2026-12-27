"""Eigene Mods und Flows im TB_HOME, ueberall gefunden; Vorlagen (specs E6, E7, §9)."""
import unittest

from ._helpers import HELLO_FLOW, OTHER, PROBE, Home


class HomePathsTest(unittest.TestCase):

    def setUp(self):
        self.home = Home()
        self.addCleanup(self.home.close)

    def test_manifest_has_flows_dir(self):
        r = self.home.python("""
            import json
            from toolboxv2.tb_manifest import get_manifest
            out(get_manifest().paths.flows_dir)""")
        self.assertEqual("./flows", r)

    def test_mod_and_flow_from_home_in_the_normal_app(self):
        """F10: bisher lud `get_mod` nur aus dem Paket."""
        r = self.home.python("""
            import asyncio, json
            from toolboxv2 import get_app
            app = get_app("t")
            async def main():
                r = await app.a_run_any(("Probe", "add"), a=1, b=2, get_results=True)
                return [r.get(), await app.run_flows("hello_home", who="X")]
            out(asyncio.run(main()))""")
        self.assertEqual([3, "hallo X"], r)

    def test_flow_on_the_command_line(self):
        p = self.home.tb("-m", "hello_home")
        self.assertIn("hallo Welt", p.stdout, p.stderr[-1500:])

    def test_package_mods_still_load(self):
        self.assertTrue(self.home.python("""
            import json
            from toolboxv2 import get_app
            app = get_app("t")
            out(app.get_mod("CloudM") is not None)"""))

    def test_moved_folders_from_manifest(self):
        """paths.mods_dir und paths.flows_dir gelten, auch absolut."""
        woanders = self.home.root / "woanders"
        (woanders / "m").mkdir(parents=True)
        (woanders / "f").mkdir()
        (woanders / "m" / "Fern.py").write_text(OTHER.replace('"Other', '"Fern').lstrip(), encoding="utf-8")
        (woanders / "f" / "fern.py").write_text(HELLO_FLOW.replace("hello_home", "fern").lstrip(), encoding="utf-8")
        (self.home.path / "tb-manifest.yaml").write_text(
            f"app:\n  profile: local\npaths:\n  mods_dir: {woanders / 'm'}\n  flows_dir: {woanders / 'f'}\n")
        r = self.home.python("""
            import asyncio, json
            from toolboxv2 import get_app
            app = get_app("t")
            async def main():
                return [(await app.a_run_any(("Fern", "hit"), get_results=True)).get(), await app.run_flows("fern")]
            out(asyncio.run(main()))""")
        self.assertEqual(["getroffen", "hallo Welt"], r)

    def test_external_path_still_works_for_mods_and_flows(self):
        ext = self.home.root / "ext"
        ext.mkdir()
        (ext / "Aussen.py").write_text(PROBE.replace('"Probe', '"Aussen').lstrip(), encoding="utf-8")
        (ext / "aussenflow.py").write_text(HELLO_FLOW.replace("hello_home", "aussenflow").lstrip(), encoding="utf-8")
        r = self.home.python("""
            import asyncio, json
            from toolboxv2 import get_app
            app = get_app("t")
            async def main():
                return [(await app.a_run_any(("Aussen", "add"), a=1, get_results=True)).get(),
                        await app.run_flows("aussenflow")]
            out(asyncio.run(main()))""", EXTERNAL_PATH_RUNNABLE=str(ext))
        self.assertEqual([3, "hallo Welt"], r)


class TemplatesTest(unittest.TestCase):

    def test_all_seven_templates_create_working_code(self):
        """F1: bisher brach jede Vorlage mit KeyError ab. Erzeugen, uebersetzen, Namen pruefen."""
        home = Home(samples=False)
        self.addCleanup(home.close)
        r = home.python("""
            import ast, asyncio, json, os
            from pathlib import Path
            from toolboxv2 import get_app
            from toolboxv2.mods.CloudM import ModManager as M
            app = get_app("t")
            mods = Path(os.environ["TB_HOME"]) / "mods"
            res = {}
            async def main():
                for t in M.MODULE_TEMPLATES:
                    name = "V" + t
                    r = await app.a_run_any(("CloudM", "create_module"), module_name=name, module_type=t,
                                            description="D {x}", location=str(mods), create_config=False, get_results=True)
                    f = next((p for p in (mods / f"{name}.py", mods / name / "__init__.py") if p.exists()), None)
                    text = f.read_text(encoding="utf-8") if f else ""
                    names = [ast.literal_eval(n.value) for n in ast.walk(ast.parse(text))
                             if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                             and getattr(n.targets[0], "id", "") in ("Name", "NAME")]
                    res[t] = [not r.is_error(), names, "{{" in text or "{MODULE" in text]
            asyncio.run(main())
            out(res)""")
        self.assertEqual(7, len(r))
        for t, (ok, names, rest) in r.items():
            with self.subTest(t):
                self.assertTrue(ok)
                self.assertIn(f"V{t}", names)
                self.assertFalse(rest, "Klammern der Vorlage sind uebrig")


if __name__ == "__main__":
    unittest.main()
