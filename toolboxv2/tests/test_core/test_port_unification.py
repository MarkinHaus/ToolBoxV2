"""Kanonische Ports ueber alle Config-Quellen (Port-Guide): UI 8467, Manager 9010.

HTTP und WS teilen sich einen Port (tb_web); einen eigenen WS-Port (8468) gibt es nicht mehr.
"""
from pathlib import Path

CANON_LIVE_UI = 8467
CANON_MANAGER = 9010
ROOT = Path(__file__).resolve().parents[2]


def test_manifest_live_ui_and_manager_ports():
    from toolboxv2.tb_manifest.schema import ManagerConfig as ManifestManager
    assert ManifestManager().live_ui_port == CANON_LIVE_UI
    assert ManifestManager().web_ui_port == CANON_MANAGER


def test_worker_settings_manager_ports():
    from toolboxv2.tb_web.settings import load
    manager = load().manager
    assert (manager.live_ui_port, manager.web_ui_port) == (CANON_LIVE_UI, CANON_MANAGER)


def test_endpoint_default_matches_canon():
    from toolboxv2.tb_web.endpoint import DEFAULT_LOCAL_UI_PORT
    assert DEFAULT_LOCAL_UI_PORT == CANON_LIVE_UI


def test_shell_uses_the_same_port():
    rust = (ROOT / "simple-core/src-tauri/src/worker_manager.rs").read_text(encoding="utf-8")
    assert f"DEFAULT_HTTP_PORT: u16 = {CANON_LIVE_UI};" in rust


def test_no_client_expects_a_port_of_its_own_for_ws():
    places = [ROOT / "tb_web", ROOT / "tb_core", ROOT / "mods", ROOT / "exotic/tb_browser/src",
              ROOT / "simple-core/src-tauri/src", ROOT / "web/scripts"]
    bad = [str(f.relative_to(ROOT)) for d in places for f in d.rglob("*")
           if f.suffix in (".py", ".js", ".rs") and not {"node_modules", "tests"} & set(f.parts)
           and any(x in f.read_text(encoding="utf-8", errors="replace") for x in ("8468", "'8100'", "__TB_WS_PORT__"))]
    assert bad == []
