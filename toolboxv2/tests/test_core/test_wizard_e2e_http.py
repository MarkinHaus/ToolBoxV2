"""
E2E: localUI (onboarding routes, wizard_api, /live) over a real HTTP stack.

Startet den localUI-Server in einem Thread, spreicht die Endpunkte
ueber echtes HTTP an und prueft JSON-Contracts. Danach sauberer Shutdown.
"""
import json
import socket
import threading
import time
import urllib.request


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Server:
    def __init__(self):
        from toolboxv2 import get_app
        from toolboxv2.tb_core.localUI.app import build
        self.app, self.svc = build(tb_app=get_app("e2e.local_ui"))
        self.port = _free_port()
        self.thread = threading.Thread(
            target=self.app.serve, kwargs={"host": "127.0.0.1", "port": self.port},
            daemon=True,
        )
        self.started = False

    def __enter__(self):
        self.thread.start()
        self.started = True
        for _ in range(50):
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/api/local/ping", timeout=1)
                break
            except Exception:
                time.sleep(0.2)
        return self

    def __exit__(self, *exc):
        # Stop the server: otherwise every test leaves its threads running.
        if self.started:
            self.app.close()
            self.svc.close()
            self.thread.join(timeout=5)
        return False

    def get(self, path):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}{path}", timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def post(self, path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))


class _LinkedDeviceAccount:
    """Echtes Geraetekonto (device_owner.json im Datenordner der App) fuer die
    Dauer des Tests: die lokale UI verlangt es (Kontopflicht, Profil local/developer)."""

    def __enter__(self):
        import time
        from toolboxv2 import get_app
        from toolboxv2.mods.CloudM.auth.device_account import device_owner_file
        self.f = device_owner_file(get_app("e2e.account"))
        self.f.parent.mkdir(parents=True, exist_ok=True)
        self.f.write_text(json.dumps({
            "user_id": "u-e2e", "username": "e2e",
            "base_url": "https://simplecore.app", "linked_at": time.time()}),
            encoding="utf-8")
        return self

    def __exit__(self, *exc):
        self.f.unlink()
        return False


def test_e2e_wizard_state_over_http():
    with _Server() as srv:
        status, data = srv.get("/api/wizard/state")
        assert status == 200
        assert data["first_run"] in (True, False)
        assert data["installed"] is True


def test_e2e_wizard_profile_over_http():
    with _LinkedDeviceAccount(), _Server() as srv:
        status, data = srv.post("/api/wizard/profile", {"profile": "developer"})
        assert status == 200 and data == {"ok": True, "profile": "developer"}


def test_browser_onboarding_flow_over_http():
    """installer.html browser path: first_run -> profile -> save -> onboarded."""
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import toolboxv2.tb_core.localUI.wizard_api as wa

    tmp = Path(tempfile.mkdtemp(prefix="tb_onb_"))
    session = {}
    import os
    with patch.dict(os.environ, {"TB_HOME": str(tmp)}), \
         patch.object(wa, "_load_session", lambda: dict(session)), \
         patch.object(wa, "_save_session", lambda s: (session.clear(), session.update(s))), \
         _Server() as srv:
        assert srv.get("/api/wizard/state")[1]["first_run"] is True
        # legacy name from old installer builds is normalized, not rejected
        assert srv.post("/api/wizard/profile", {"profile": "consumer"})[1]["profile"] == "local"
        status, res = srv.post("/api/wizard/save", {"apply": False})
        assert status == 200 and res["ok"] is True
        state = srv.get("/api/wizard/state")[1]
    assert state["first_run"] is False and state["profile"] == "local"


def test_removed_endpoints_are_gone():
    """Dead wizard endpoints (incl. GET /api/wizard/llm, which leaked keys)."""
    import toolboxv2.tb_core.localUI.wizard_api as wa
    import inspect
    src = inspect.getsource(wa)
    for gone in ("/api/wizard/llm", "/api/wizard/step", "/api/wizard/features",
                 "/api/wizard/gui", "/api/wizard/dist", "/api/wizard/profiles"):
        assert gone not in src, gone


def test_e2e_live_dashboard_only_from_this_machine():
    """/live comes from the UI worker itself (tb_web), no proxy to another one; localhost may read it."""
    with _Server() as srv:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/live", timeout=10) as r:
            assert r.status == 200 and "text/html" in r.headers["Content-Type"]
        assert isinstance(srv.get("/live/snapshot")[1], dict)


def test_e2e_foreign_host_header_is_refused():
    """DNS rebinding: the peer is this machine, the page is not."""
    with _Server() as srv:
        for path in ("/live", "/api/wizard/state", "/account"):
            req = urllib.request.Request(f"http://127.0.0.1:{srv.port}{path}",
                                         headers={"Host": "evil.example.com:1234", "X-Forwarded-For": "127.0.0.1"})
            try:
                urllib.request.urlopen(req, timeout=10)
                raise AssertionError(f"{path} answered a foreign host")
            except urllib.error.HTTPError as e:
                assert e.code in (401, 403), (path, e.code)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """302 nicht folgen - wir wollen den Location-Header sehen."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _get_html(srv, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}{path}", timeout=10) as r:
        return r.status, r.read().decode("utf-8")


def _root(first_run):
    import tempfile
    from pathlib import Path
    import os
    from unittest.mock import patch
    home = Path(tempfile.mkdtemp(prefix="tb_root_"))
    if not first_run:
        (home / "tb-manifest.yaml").write_text("app:\n  profile: local\n", encoding="utf-8")
    with patch.dict(os.environ, {"TB_HOME": str(home)}), _Server() as srv:
        return _get_html(srv, "/")


def test_root_serves_onboarding_on_first_run():
    """first_run (no manifest profile) -> '/' is the one onboarding UI."""
    status, html = _root(first_run=True)
    assert status == 200
    assert "ToolBoxV2 Installer" in html
    assert "/api/wizard/state" in html


def test_setup_always_serves_onboarding():
    """/setup re-opens onboarding on an installed TB (replaces /install hub)."""
    status, html = 0, ""
    with _Server() as srv:
        status, html = _get_html(srv, "/setup")
    assert status == 200
    assert "ToolBoxV2 Installer" in html


def test_root_serves_the_ui_without_an_account():
    """localUI E4: locally no sign-in; linking the device is offered in the settings (/account)."""
    status, html = _root(first_run=False)
    assert status == 200
    assert "ToolBoxV2 Installer" not in html and 'data-page="account"' not in html
    assert "/localui/" in html
