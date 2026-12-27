"""isaa UI in the control shell: several chats at once, handed over text, vault folder, voice.

Doubles only at the process boundary: the language model and the speech synthesis (HTTP servers).
"""
import base64
import io
import json
import math
import os
import struct
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from toolboxv2.tb_core.localUI.tests._helpers import wait_for
from toolboxv2.tests.test_localui.test_mounted_apps import Mounted

SPOKEN = "Ich gebe das weiter."


def tone(seconds, rate, pause=0.0):
    """A WAV with a loud tone, then silence."""
    n, quiet = int(seconds * rate), int(pause * rate)
    pcm = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 300 * i / rate))) for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm + b"\0\0" * quiet)
    return buf.getvalue()


class Speech:
    """OpenAI compatible /audio/speech."""

    def __init__(self):
        self.said = said = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                said.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"])
                data = tone(0.4, 24000)
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


class IsaaUI(Mounted):

    @classmethod
    def prepare(cls):
        super().prepare()
        cls.steps = {}      # word in the task -> steps of the agent
        cls.done = {}
        cls.gate = threading.Event()
        cls.gate.set()

        def model(prompt, body):
            if "final_answer" not in [t["function"]["name"] for t in body.get("tools") or []]:
                return "ok"
            text = json.dumps(body["messages"], ensure_ascii=False)
            word = next((w for w in cls.steps if w in text), None)
            if word is None:
                return "CALL", "final_answer", {"answer": "fertig"}
            cls.gate.wait(60)
            n = cls.done[word] = cls.done.get(word, 0) + 1
            return ("CALL", *cls.steps[word][min(n, len(cls.steps[word])) - 1])
        for m in ("fast", "speed", "complex"):
            cls.llm.models[m] = model

    def setUp(self):
        self.base = self.ui.post("run", kind="app", name="isaa")["url"].rstrip("/")

    def api(self, method, path, data=None):
        status, body = self.ui.http(method, path, data, {"Referer": f"http://127.0.0.1:{self.ui.port}{self.base}/"})
        self.assertEqual(200, status, (path, body))
        return body

    def frames(self, chat, kind):
        return [f for f in self.api("GET", "/api/chats/" + chat)["messages"] if f["type"] == kind]

    def ask(self, page, text):
        page.locator("#prompt").fill(text)
        page.locator("#prompt").press("Enter")


class ParallelTest(IsaaUI):

    def new_page(self):
        page, _ = self.app_page("isaa")
        page.set_default_timeout(20000)
        page.wait_for_function("window.ISAA && ISAA.Store.agents !== undefined && document.querySelector('.welcome,.chat-container')")
        return page

    def chat_of(self, page):
        return wait_for(lambda: page.evaluate("ISAA.Store.activeChatId"), 10, "chat")

    def test_two_chats_of_one_agent_keep_their_widgets(self):
        for word in ("ALPHA", "BRAVO"):
            self.steps[word] = [("load_tools", {"tools": ["create_widget"]}),
                                ("create_widget", {"template_id": "markdown", "props": {"md": word}}),
                                ("final_answer", {"answer": f"{word} fertig"})]
        self.gate.clear()
        self.addCleanup(self.gate.set)
        pages = {w: self.new_page() for w in ("ALPHA", "BRAVO")}
        for word, page in pages.items():
            page.evaluate("ISAA.Store.setActiveChat(null)")
            self.ask(page, f"Zeige {word}")
        chats = {w: self.chat_of(p) for w, p in pages.items()}
        self.assertNotEqual(chats["ALPHA"], chats["BRAVO"])

        def both():
            rows = self.api("GET", "/api/running")
            return rows if {r.get("chat_id") for r in rows} >= set(chats.values()) else None
        rows = wait_for(both, 40, "both run")
        for r in rows:
            self.assertLess(abs(time.time() - r["started_at"]), 120, "wall clock")
        self.assertIn(True, [a["is_running"] for a in self.api("GET", "/api/agents")])
        wait_for(lambda: "BRAVO" in pages["ALPHA"].locator("#running-footer").inner_text(), 10, "the other one is in the footer")
        self.gate.set()
        for word, chat in chats.items():
            wait_for(lambda c=chat: self.frames(c, "done"), 60, "end")
            self.assertEqual([word], [f["props"]["md"] for f in self.frames(chat, "widget_create")], word)

    def test_changing_chats_keeps_one_connection(self):
        page = self.new_page()
        sockets = []
        page.on("websocket", lambda w: sockets.append(w))
        page.evaluate("async () => { await ISAA.App.newChat(); await ISAA.App.newChat(); await ISAA.App.newChat(); }")
        page.wait_for_timeout(2500)
        self.assertEqual(3, len(sockets), "a late close of an old socket must not reconnect")
        self.assertTrue(page.evaluate("ISAA.WS.connected"))

    def test_stop_and_delete_a_hanging_run(self):
        self.steps["CHARLIE"] = [("final_answer", {"answer": "zu spaet"})]
        self.gate.clear()
        self.addCleanup(self.gate.set)
        page = self.new_page()
        page.evaluate("ISAA.Store.setActiveChat(null)")
        self.ask(page, "Warte auf CHARLIE")
        chat = self.chat_of(page)
        running = lambda: chat in [r.get("chat_id") for r in self.api("GET", "/api/running")]
        wait_for(running, 30, "runs")
        page.locator("#btn-cancel").click()
        wait_for(lambda: not running(), 15, "stopped")
        page.locator("#btn-send").wait_for()
        self.ask(page, "Nochmal CHARLIE")
        wait_for(running, 30, "runs again")
        self.assertTrue(self.api("DELETE", "/api/chats/" + chat)["ok"])
        self.gate.set()
        time.sleep(2)
        self.assertEqual([], [str(p) for p in self.home.path.rglob(chat + "*") if "isaa_ui" in str(p)],
                         "the run must not write the chat back")

    def test_an_error_is_shown_and_ends_the_run(self):
        self.llm.models["fast"], before = (lambda p, b: (400, "kaputt 0815")), self.llm.models["fast"]
        self.addCleanup(self.llm.models.__setitem__, "fast", before)
        page = self.new_page()
        page.evaluate("ISAA.Store.setActiveChat(null)")
        self.ask(page, "Hallo")
        self.chat_of(page)
        wait_for(lambda: not page.evaluate("ISAA.Store.isRunning"), 60, "ended")
        page.locator("#btn-send").wait_for()

    def test_handed_over_text_waits_in_a_new_chat(self):
        page = self.new_page()
        text = "Idee: 100% & mehr\nzweite Zeile"
        page.evaluate("t => { location.hash = 'draft=' + encodeURIComponent(t) }", text)
        wait_for(lambda: page.locator("#prompt").input_value() == text, 10, "text")
        self.assertIsNone(page.evaluate("ISAA.Store.activeChatId"))
        self.assertEqual("", page.evaluate("location.hash"))

    def test_vault_of_the_settings_is_there_for_the_agent(self):
        root = self.home.root / "notizen"
        (root / "Projekte").mkdir(parents=True, exist_ok=True)
        (root / "Projekte" / "Haus.md").write_text("Codewort Zitrone", encoding="utf-8")
        self.ui.post("vault", folder=str(root))
        self.steps["DELTA"] = [("vfs_shell", {"command": "cat /vault/Projekte/Haus.md", "reason": "lesen"}),
                               ("vfs_shell", {"command": "write /vault/Antwort.md gelesen", "reason": "antworten"}),
                               ("final_answer", {"answer": "gelesen"})]
        page = self.new_page()
        page.evaluate("ISAA.Store.setActiveChat(null)")
        self.ask(page, "Lies DELTA")
        chat = self.chat_of(page)
        wait_for(lambda: self.frames(chat, "done"), 60, "end")
        self.assertIn("Zitrone", json.dumps(self.frames(chat, "tool_result"), ensure_ascii=False))
        self.assertEqual("gelesen", (root / "Antwort.md").read_text(encoding="utf-8").strip())


class VoiceTest(IsaaUI):
    """Microphone (a sound file in Chromium) → server → model, and back into the loudspeaker."""

    @classmethod
    def prepare(cls):
        super().prepare()
        cls.speech = Speech()
        cls.addClassCleanup(cls.speech.stop)
        cls.heard = []

        def omni(prompt, body):
            last = body["messages"][-1]
            cls.heard.append(last)
            if last["role"] == "tool":
                return SPOKEN
            if "input_audio" in json.dumps(last) and not any(m["role"] == "tool" for m in body["messages"]):
                return "CALL", "delegate", {"brief": "GOAL: Zaehle ECHO"}
            return "Der Auftrag ist fertig."
        cls.llm.models["omni"] = omni
        cls.steps["ECHO"] = [("final_answer", {"answer": "ECHO ist gezaehlt"})]
        cfg = cls.home.root / "xdg" / "c" / "ToolBoxV2" / "icli2"
        cfg.mkdir(parents=True)
        (cfg / "settings.json").write_text(json.dumps({
            "omni_mode": "local", "omni_local_url": cls.llm.base, "omni_local_model": "omni",
            "omni_tts_url": cls.speech.base, "omni_vad": "rms"}), encoding="utf-8")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        sound = cls.home.root / "mic.wav"
        sound.write_bytes(tone(1.5, 48000, pause=6))
        cls.browser.close()
        cls.browser = cls.browser.browser_type.launch(
            executable_path=os.getenv("PW_CHROMIUM") or None,
            args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                  f"--use-file-for-fake-audio-capture={sound}", "--autoplay-policy=no-user-gesture-required"])
        cls.addClassCleanup(cls.browser.close)

    def test_speak_delegate_hear(self):
        page, bad = self.app_page("isaa")
        page.set_default_timeout(30000)
        page.evaluate("""() => { window.played = 0; const s = AudioBufferSourceNode.prototype.start;
            AudioBufferSourceNode.prototype.start = function (...a) { window.played += this.buffer.duration; return s.apply(this, a); } }""")
        page.locator("#btn-omni").click()
        wait_for(lambda: page.locator("#btn-omni").get_attribute("aria-pressed") == "true"
                 and page.locator("#omni-interrupt").is_visible(), 40, "voice is on")
        chat = page.evaluate("ISAA.Store.activeChatId")
        wait_for(lambda: [f for f in self.frames(chat, "user_msg") if f.get("source") == "omni"], 40, "job in the chat")
        wait_for(lambda: "ECHO ist gezaehlt" in page.locator("#view").inner_text(), 40, "answer of the agent")
        wait_for(lambda: page.evaluate("window.played") >= 0.35, 40, "sound in the browser")
        self.assertIn(SPOKEN, " ".join(self.speech.said))
        wait_for(lambda: "[EVENT]" in json.dumps(self.heard), 60, "the voice hears that the job is done")
        wait_for(lambda: SPOKEN in page.locator(".msg-voice").all_inner_texts(), 20, "spoken words in the chat")
        audio = next(p for m in self.heard if m["role"] == "user" for p in m["content"] if p["type"] == "input_audio")
        with wave.open(io.BytesIO(base64.b64decode(audio["input_audio"]["data"])), "rb") as w:
            self.assertEqual((1, 2, 16000), (w.getnchannels(), w.getsampwidth(), w.getframerate()))
            self.assertGreater(w.getnframes() / w.getframerate(), 1.0, "nothing is lost on the way")
        page.locator("#omni-go").click()
        wait_for(lambda: page.locator("#btn-omni").get_attribute("aria-pressed") == "false", 30, "voice is off")
        self.assertTrue(page.locator("#omni-bar").is_hidden())
        self.assertEqual([], bad)

    def test_missing_key_is_named_before_the_microphone_opens(self):
        page, _ = self.app_page("isaa")
        page.set_default_timeout(20000)
        self.assertEqual("GEMINI_API_KEY fehlt",
                         {m["id"]: m["missing"] for m in self.api("GET", "/api/omni")["modes"]}["cloud"])
        page.locator("#omni-mode").evaluate(
            "s => { s.replaceChildren(new Option('Gemini Live', 'cloud', true, true)); }")
        page.locator("#btn-omni").click()
        page.get_by_text("GEMINI_API_KEY fehlt – wähle").wait_for()
        self.assertEqual("false", page.locator("#btn-omni").get_attribute("aria-pressed"))
