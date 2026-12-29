"""TB-Weg Regel 16: Die Bausteine `tb_*` stehen unten. Sie importieren nichts aus dem Altbestand
(utils, toolbox, mods, flows, `from toolboxv2 import get_app` …), auch nicht lazy in Funktionen.

`tb_core` nimmt den Altbestand gerade auf: Was es heute noch braucht, steht in CORE_DEBT. Die Liste
darf nur kürzer werden.
"""
import ast
import tempfile
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]            # .../toolboxv2
ALLOWED = {                                          # Baustein -> darf außer sich selbst laden
    "tb_manifest": set(),
    "tb_logger": {"tb_manifest"},
    "tb_data": {"tb_manifest", "tb_logger"},
    "tb_com": {"tb_manifest", "tb_logger", "tb_data"},          # tb_data nur in share.py (lazy)
}
ALLOWED["tb_web"] = set(ALLOWED)                                # unter tb_core (tb_web/specs.md §3)
ALLOWED["tb_tauri"] = {*ALLOWED, "tb_core"}                     # noch leer
CORE_DEBT = {
    "__main__", "__version__", "flows", "get_app", "init_onboarding", "mods", "tb_root_dir",
    "mods.CloudM.LiveSync.share_store", "mods.CloudM.LogInSystem", "mods.CloudM.ModManager",
    "mods.CloudM.auth.config", "mods.CloudM.auth.db_helpers", "mods.CloudM.auth.jwt_tokens",
    "mods.CloudM.auth.local_admin", "utils.clis.cli_input", "utils.clis.cli_oauth",
    "utils.clis.cli_printing", "utils.clis.config_wizard", "utils.clis.manifest_cli",
    "utils.clis.service_manager", "utils.extras.fallback_tray", "utils.system.code_paths",
    "utils.system.feature_manager", "utils.system.getting_and_closing_app", "utils.system.profile",
    "utils.system.terminal", "utils.system.types", "utils.system.user_apps",
    # 2026-12-29 mit account_sync, tray_api und wizard_api aus utils/workers gekommen:
    "mods.CloudM.LiveSync.data_api_sync", "mods.CloudM.auth.device_account", "utils.system.legacy_value",
}


def imports(root: Path, package: str) -> dict:
    """What `package` loads from toolboxv2: name without "toolboxv2." -> ["file:line", …]."""
    out = {}
    for f in sorted((root / package).rglob("*.py")):
        rel = f.relative_to(root)
        if "tests" in rel.parts:
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    up = ("toolboxv2", *rel.parts[:-1])
                    base = ".".join((*up[:len(up) - n.level + 1], *filter(None, [n.module])))
                names = [f"toolboxv2.{a.name}" for a in n.names] if base == "toolboxv2" else [base]
            for name in names:
                if name.startswith("toolboxv2."):
                    out.setdefault(name[len("toolboxv2."):], []).append(f"{rel.as_posix()}:{n.lineno}")
    return out


def foreign(root: Path, package: str, allowed: set) -> dict:
    return {k: v for k, v in imports(root, package).items() if k.split(".")[0] not in allowed | {package}}


class ImportRuleTest(unittest.TestCase):

    def test_blocks_do_not_import_the_old_code(self):
        for package, allowed in ALLOWED.items():
            with self.subTest(package):
                self.assertEqual(foreign(PKG, package, allowed), {})

    def test_every_block_is_listed(self):
        """Ein neuer Baustein muss hier eine Zeile bekommen."""
        found = {p.name for p in PKG.glob("tb_*") if (p / "__init__.py").is_file()}
        self.assertEqual(found, set(ALLOWED) | {"tb_core"})

    def test_tb_core_gets_no_new_debt(self):
        now = foreign(PKG, "tb_core", {"tb_manifest", "tb_logger", "tb_data", "tb_com", "tb_web"})
        self.assertEqual({k: v for k, v in now.items() if k not in CORE_DEBT}, {}, "neue Altlast")
        self.assertEqual(CORE_DEBT - set(now), set(), "erledigt: Zeile aus CORE_DEBT streichen")

    def test_each_form_is_found(self):
        """Gegenprobe: jede verbotene Schreibweise."""
        forms = {"import toolboxv2.utils.toolbox": "utils.toolbox",
                 "from toolboxv2.utils.system import types": "utils.system",
                 "from toolboxv2 import get_app": "get_app",
                 "from ..utils.toolbox import App": "utils.toolbox",
                 "from .. import mods": "mods",
                 "def f():\n    from toolboxv2.tb_com import open": "tb_com"}
        for src, name in forms.items():
            with self.subTest(src), tempfile.TemporaryDirectory() as d:
                (Path(d) / "tb_x").mkdir()
                (Path(d) / "tb_x" / "a.py").write_text(
                    "from . import b\nfrom .b import c\nfrom toolboxv2.tb_manifest import home\n" + src)
                self.assertEqual(list(foreign(Path(d), "tb_x", {"tb_manifest"})), [name])


if __name__ == "__main__":
    unittest.main()
