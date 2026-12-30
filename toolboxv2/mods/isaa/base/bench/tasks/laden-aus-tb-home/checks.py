import asyncio
import importlib
import logging
import os
import tempfile
from pathlib import Path

from bench_grade import check, equal, red, tests_green

HOME = Path(os.environ["TB_HOME"])
MOD = """from toolboxv2 import get_app
Name = "{name}"
version = "1.0.0"
export = get_app("{name}.Export").tb

@export(mod_name=Name, version=version, test=False)
def ort():
    return "{place}"
"""
FLOW = """NAME = "{name}"

async def run(app, args, **kwargs):
    return "{place}"
"""


def put(folder, name, place, text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(text.format(name=name, place=place), encoding="utf-8")


def extern(*folders):
    os.environ["EXTERNAL_PATH_RUNNABLE"] = ",".join(map(str, folders))


def app():
    from toolboxv2 import get_app
    return get_app("main")


def mod(name):
    """Welcher Ort antwortet?"""
    a = app()
    a.get_mod(name)
    return a.run_any((name, "ort"), get_results=True).get()


def flow(name):
    from toolboxv2.flows import flows_dict
    app()
    found = flows_dict(name)
    return asyncio.run(found[name](None, None)) if name in found else None


@check("mod")
def mod_from_home():
    put(HOME / "mods", "Haushalt", "home", MOD)
    put(HOME / "mods", "Kalenderblatt", "home", MOD)
    equal("home", mod("Haushalt"))
    equal("home", importlib.import_module("toolboxv2.mods.Haushalt").ort())
    asyncio.run(app().load_external_mods())
    equal(True, "Kalenderblatt" in app().functions)


@check("flow")
def flow_from_home():
    put(HOME / "flows", "haushalt_start", "home", FLOW)
    equal("home", flow("haushalt_start"))


@check("reihenfolge")
def order():
    ext = Path(tempfile.mkdtemp())
    extern(ext)
    for folder, place in ((HOME / "mods", "home"), (ext, "extern")):
        put(folder, "Einkauf", place, MOD)
        put(folder, "welcome", place, MOD)
    for folder, place in ((HOME / "flows", "home"), (ext, "extern")):
        put(folder, "einkauf_start", place, FLOW)
        put(folder, "idle", place, FLOW)
    put(ext, "Vereinskasse", "extern", MOD)
    put(ext, "vereinskasse_start", "extern", FLOW)
    from toolboxv2.flows import flows_dict
    package = Path(importlib.import_module("toolboxv2").__file__).parent
    app().get_mod("welcome")
    equal(str(package / "mods" / "welcome.py"), importlib.import_module("toolboxv2.mods.welcome").__file__)
    equal(str(package / "flows"), flows_dict("idle")["idle"].__code__.co_filename[:len(str(package / "flows"))])
    equal({"mod": "home", "flow": "home"}, {"mod": mod("Einkauf"), "flow": flow("einkauf_start")})
    equal({"mod": "extern", "flow": "extern"}, {"mod": mod("Vereinskasse"), "flow": flow("vereinskasse_start")})


@check("warnung")
def warning():
    seen = []

    class Keep(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                seen.append(record.getMessage())
    ext = Path(tempfile.mkdtemp())
    extern(ext)
    for folder, place in ((HOME, "home"), (ext, "extern")):
        put(folder / "mods" if folder == HOME else folder, "Einkauf", place, MOD)
        put(folder / "flows" if folder == HOME else folder, "einkauf_start", place, FLOW)
    app()
    from toolboxv2.tb_logger import get_logger
    get_logger().addHandler(Keep())
    equal({"mod": "home", "flow": "home"}, {"mod": mod("Einkauf"), "flow": flow("einkauf_start")})
    for name in ("Einkauf", "einkauf_start"):
        if not any(name in m for m in seen):
            red(f"warning with {name}", seen[-5:])


@check("manifest")
def manifest():
    other = Path(tempfile.mkdtemp())
    (HOME / "tb-manifest.yaml").write_text(
        f"paths:\n  mods_dir: {other / 'meine_mods'}\n  flows_dir: ./meine_flows\n", encoding="utf-8")
    put(other / "meine_mods", "Haushalt", "manifest", MOD)
    put(HOME / "meine_flows", "haushalt_start", "manifest", FLOW)
    equal({"mod": "manifest", "flow": "manifest"}, {"mod": mod("Haushalt"), "flow": flow("haushalt_start")})


@check("kaputt")
def broken():
    ext = Path(tempfile.mkdtemp())
    (ext / "datei").write_text("x")
    extern(ext / "fehlt", ext / "datei", ext / "gut")
    put(ext / "gut", "Vereinskasse", "extern", MOD)
    put(ext / "gut", "vereinskasse_start", "extern", FLOW)
    put(HOME / "mods", "Gartenplan", "home", "def (")
    put(HOME / "mods", "Haushalt", "home", MOD)              # TB_HOME/flows fehlt
    asyncio.run(app().load_external_mods())
    equal({"home": "home", "extern": "extern", "flow": "extern"},
          {"home": mod("Haushalt"), "extern": mod("Vereinskasse"), "flow": flow("vereinskasse_start")})


@check("tests", timeout=600)
def tests():
    d = "toolboxv2/tests/"
    for f in ("test_mini/test_toolboxv2.py", "test_mini/test_manifest", "test_core/test_data_root.py",
              "test_core/test_user_apps.py", "test_core/test_tb_home_layout_clean.py"):     # zusammen kippt test_data_root
        tests_green(d + f, timeout=100)
