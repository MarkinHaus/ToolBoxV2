"""Eingehaengte Apps: Dateien laden, und isaa antwortet im Chat (WebSocket). Stufe online."""
import json

from toolboxv2.tb_core.localUI.tests import test_isaa as base
from toolboxv2.tb_core.localUI.tests._helpers import free_port, wait_for
from toolboxv2.tests.test_localui.test_ui_more import Browser

ANTWORT = "Hallo aus dem Chat 4711"


class Mounted(Browser):

    @classmethod
    def prepare(cls):
        cls.llm = base.FakeAnbieter()
        cls.addClassCleanup(cls.llm.stop)

        def model(prompt, body):
            names = [t["function"]["name"] for t in body.get("tools") or []]
            return ("CALL", "final_answer", {"answer": ANTWORT}) if "final_answer" in names else "ok"
        for m in ("fast", "speed", "complex"):
            cls.llm.models[m] = model
        cls.ws = free_port()
        # Eigene ZMQ-Ports: ein laufendes `tb workers` auf dem Rechner bleibt unberuehrt.
        pub, sub, req, http = (f"tcp://127.0.0.1:{free_port()}" for _ in range(4))
        (cls.home.path / "config.yaml").write_text(json.dumps({"zmq": {
            "pub_endpoint": pub, "sub_endpoint": sub, "req_endpoint": req, "rep_endpoint": req,
            "http_to_ws_endpoint": http}}), encoding="utf-8")
        cls.home.extra.update(OPENAI_API_BASE=cls.llm.base, OPENAI_API_KEY="x", FASTMODEL="openai/fast",
                              BLITZMODEL="openai/speed", COMPLEXMODEL="openai/complex", SUMMARYMODEL="openai/fast",
                              ISAA_AUTO_PACK="0", ISAA_LLM_RETRIES="1", ISAA_LLM_PATIENCE="0", TB_WS_PORT=str(cls.ws))

    def app_page(self, name):
        """Seite der App; sammelt eigene Dateien, die nicht laden."""
        url = self.ui.post("run", kind="app", name=name)["url"]
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.add_init_script(f"window.__TB_WS_PORT__='{self.ws}'")
        bad, here = [], f"http://127.0.0.1:{self.ui.port}/"
        page.on("response", lambda r: bad.append(f"{r.status} {r.url}")
                if r.status >= 400 and r.url.startswith(here) and "favicon" not in r.url else None)
        page.goto(here.rstrip("/") + url)
        page.wait_for_load_state("load")
        return page, bad


class FilesTest(Mounted):

    def test_every_app_finds_its_own_files(self):
        for name in ("Kurse", "isaa"):  # beide liefern unter /static
            with self.subTest(name):
                page, bad = self.app_page(name)
                page.wait_for_timeout(500)
                self.assertEqual([], bad)


class ChatTest(Mounted):
    """Eigener Server: haengt vorher eine andere App ein, laeuft der WebSocket-Server schon."""

    def test_isaa_answers_in_chat(self):
        page, _ = self.app_page("isaa")
        box = page.locator("textarea").first
        box.fill("Hallo isaa")
        box.press("Enter")
        wait_for(lambda: ANTWORT in page.inner_text("body"), 60, "Antwort im Chat")
