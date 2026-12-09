# -*- coding: utf-8 -*-
"""T8 Omni-Adapter-Integration: /voice omni nutzt die bestehenden omni.py-Klassen
(OmniSession/VoiceModeConfig) mit den persistierten Geraete-Settings aus T1.

Alle Audio-/Netz-Kollaborateure werden per sys.modules-Fake ersetzt (lazy Imports
in voice.py machen das moeglich) – kein sounddevice, kein Netz, kein Modell.
"""
import asyncio
import sys
import types

import pytest

# vor den sys.modules-Fakes laden: builder zieht flow_agent -> echtes audioIo
import toolboxv2.mods.isaa.base.Agent.builder  # noqa: E402,F401


# --------------------------- Fakes -----------------------------------------

class FakeOmniSession:
    """Capture-Stub: merkt Konstruktor-Argumente, zaehlt start/stop."""
    instances = []

    def __init__(self, backend, recorder=None, player=None, tools=None, **kw):
        self.backend, self.recorder, self.player, self.tools = backend, recorder, player, tools
        self.kw = kw
        self.jobs = kw.get("jobs")
        self.notes = []                                  # notify(text, priority, key)
        self.is_active = False
        self.started = None
        self.stopped = False
        FakeOmniSession.instances.append(self)

    async def start(self, tool_specs=None):
        self.started = tool_specs

    async def stop(self):
        self.stopped = True

    def notify(self, text, *, priority=0, key=None):
        self.notes.append((priority, key, text))


class FakeBackend:
    backend_name = "StubOmniBackend"

    def __init__(self):
        self.system_instruction = None

    async def start(self):
        pass

    async def stop(self):
        pass

    async def send_audio(self, chunk):
        pass

    async def send_tool_result(self, call_id, result):
        pass

    def events(self):
        import asyncio as _a
        q = _a.Queue()
        return q


class FakeRecorder:
    instances = []

    def __init__(self, device=None):
        self.device = device
        self.started = False
        FakeRecorder.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def frames(self):
        return iter(())


class FakePlayer:
    instances = []

    def __init__(self, device=None, sample_rate=None, **kw):
        self.device = device
        self.sample_rate = sample_rate
        self.started = False
        FakePlayer.instances.append(self)

    async def start(self):
        self.started = True

    async def stop(self):
        self.started = False

    async def queue_audio(self, chunk):
        pass


def _install_omni_fakes(monkeypatch, backend=None):
    """Ersetzt die 3 lazy-importierten Module in sys.modules durch Fakes."""
    import toolboxv2.mods.isaa.base.audio_io.omni as real   # reiner Kern (stdlib), ohne Audio/Netz
    omni = types.ModuleType("toolboxv2.mods.isaa.base.audio_io.omni")
    omni.OMNI_SYSTEM_INSTRUCTION = real.OMNI_SYSTEM_INSTRUCTION
    for name in ("JobManager", "make_agent_tools", "make_vfs_peek_tools", "make_chat_view_tools",
                 "_slice_read_only"):
        setattr(omni, name, getattr(real, name))
    omni.OmniSession = FakeOmniSession
    omni.OmniBackend = object
    omni.OmniEvent = object
    omni.OmniEventType = object

    class FakeVoiceModeConfig:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def build_backend(self):
            return backend if backend is not None else FakeBackend()

    omni.VoiceModeConfig = FakeVoiceModeConfig
    rec = types.ModuleType("toolboxv2.mods.isaa.base.audio_io.audio_recorder")
    rec.LocalMicRecorder = FakeRecorder
    io = types.ModuleType("toolboxv2.mods.isaa.base.audio_io.audioIo")
    io.LocalPlayer = FakePlayer
    io.StreamingLocalPlayer = FakePlayer
    for name, mod in (("toolboxv2.mods.isaa.base.audio_io.omni", omni),
                      ("toolboxv2.mods.isaa.base.audio_io.audio_recorder", rec),
                      ("toolboxv2.mods.isaa.base.audio_io.audioIo", io)):
        monkeypatch.setitem(sys.modules, name, mod)
    return omni


class FakeVFS:
    """Dict-VFS: write/read/mkdir wie VirtualFileSystemV2 (Ergebnis-Dicts)."""

    def __init__(self):
        self.files = {}

    def mkdir(self, path, parents=False):
        return {"success": True}

    def write(self, path, content):
        self.files[path] = content
        return {"success": True}

    def read(self, path):
        if path not in self.files:
            return {"success": False, "error": "not found"}
        return {"success": True, "content": self.files[path]}


class FakeSession:
    def __init__(self, sid):
        self.session_id, self.vfs, self.history, self.shared_from = sid, FakeVFS(), [], None

    def share_vfs_from(self, parent):
        self.vfs, self.shared_from = parent.vfs, parent.session_id

    def get_history(self, last_n=None):
        return list(self.history)

    def get_history_for_llm(self, n=10):
        return self.history[-n:]

    async def add_message(self, message, **kw):
        self.history.append(dict(message, **kw))


class FakeSessionManager:
    def __init__(self):
        self.sessions = {}

    async def get_or_create(self, sid):
        return self.sessions.setdefault(sid, FakeSession(sid))

    def get(self, sid):
        return self.sessions.get(sid)


class FakeAgent:
    """Minimal-Agent: add_tools + amd.name + Sessions; Weltmodell landet in tmp/agent.json (nie in echten
    Daten); a_run_llm_completion liefert eine feste Zusammenfassung (Uebergabe)."""
    tool_manager = None

    def __init__(self, path=None):
        self.amd = type("AMD", (), {"name": "self", "system_message": ""})()
        self.tools = []
        self.session_manager = FakeSessionManager()
        self.llm_calls = []
        if path:
            self._world_model_path = str(path)

    async def a_run_llm_completion(self, messages, **kw):
        self.llm_calls.append(messages)
        return "SUMMARY"

    def add_tools(self, specs):
        self.tools.extend(specs)


# --------------------------- Backend-Stub (Vorlage: test_icli2_settings) ----

def _make_backend(tmp):
    from toolboxv2.mods.isaa.extras.icli2.backend import IsaaBackend

    class _App:
        data_dir = str(tmp / "data")
        appdata = str(tmp / "appdata")

        class logger:
            @staticmethod
            def warning(*a, **k):
                pass

    class _B(IsaaBackend):
        def __init__(self):
            self.app = _App()
            self.agent = "self"
            self.session = "default"
            self.max_iterations = 5
            self.fake_agent = FakeAgent(tmp / "agent.json")

        async def _agent(self):
            return self.fake_agent

    return _B()


@pytest.fixture()
def backend(tmp_path, monkeypatch):
    FakeOmniSession.instances.clear()
    FakeRecorder.instances.clear()
    FakePlayer.instances.clear()
    _install_omni_fakes(monkeypatch)
    b = _make_backend(tmp_path)
    b.save_setting("omni_vad", "off")                   # kein Silero/torch im Test
    b._load_settings()
    return b


def asyncio_run(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


# --------------------------- Tests -----------------------------------------

def test_voice_module_binds_omni_classes():
    """(a) voice.py importiert OmniSession+VoiceModeConfig aus dem bestehenden omni.py-Adapter."""
    import toolboxv2.mods.isaa.extras.icli2.voice as voice_mod
    src = open(voice_mod.__file__, encoding="utf-8").read()
    assert "from toolboxv2.mods.isaa.base.audio_io.omni import" in src
    assert "OmniSession" in src and "VoiceModeConfig" in src


def test_omni_toggle_starts_session_with_persisted_devices(backend):
    """(b+d) Start: OmniSession (omni.py) bekommt Recorder/Player mit den
    persistierten Geraete-Indizes; Session ist aktiv und gemerkt."""
    backend.save_setting("voice_input_device", 7)
    backend.save_setting("voice_output_device", 2)
    backend._load_settings()
    backend._voice_init()
    res = asyncio_run(backend._do_voice("omni"))
    assert res["text"]
    assert backend._v_omni is not None
    sess = FakeOmniSession.instances[-1]
    assert sess.is_active is True
    # Omni bekommt nur sein eigenes Toolset (delegieren + sichten), nicht die Agent-Tools
    from toolboxv2.mods.isaa.extras.icli2.voice import OMNI_TOOLS
    assert sorted(t["function"]["name"] for t in sess.started) == sorted(OMNI_TOOLS)
    assert sess.kw["on_phase"] == backend._omni_on_phase   # kein PhaseCallback (Spinner ins Terminal)
    assert sess.kw["on_text"] == backend._omni_on_text
    assert FakeRecorder.instances[-1].device == 7
    assert FakePlayer.instances[-1].device == 2


def test_omni_toggle_stop_closes_session(backend):
    """Zweiter Toggle beendet: is_active False, stop() gefahren, Referenz frei."""
    asyncio_run(backend._do_voice("omni"))
    sess = backend._v_omni
    res = asyncio_run(backend._do_voice("omni"))
    assert res["text"]
    assert sess.is_active is False
    assert sess.stopped is True
    assert backend._v_omni is None


def test_omni_toggle_rejects_while_recording(backend):
    """Micro-Aufnahme (F4-Pfad) hat Vorrang: Omni-Start wird abgewiesen."""
    backend._voice_init()
    backend._v_recording = True
    with pytest.raises(RuntimeError):
        asyncio_run(backend._do_voice("omni"))
    assert backend._v_omni is None
    assert FakeOmniSession.instances == []


def test_omni_guard_without_backend(backend, monkeypatch):
    """build_backend()->None (z.B. 'pipeline' ohne Agent) -> klare Fehlermeldung."""
    omni = _install_omni_fakes(monkeypatch)
    monkeypatch.setattr(omni.VoiceModeConfig, "build_backend",
                        lambda self: None, raising=False)
    backend._voice_init()
    with pytest.raises(RuntimeError):
        asyncio_run(backend._do_voice("omni"))
    assert backend._v_omni is None


def test_voice_close_stops_omni_session(backend):
    """_voice_close raeumt auch die Omni-Session ab (stop + None)."""
    asyncio_run(backend._do_voice("omni"))
    sess = backend._v_omni
    asyncio_run(backend._voice_close())
    assert sess.stopped is True
    assert backend._v_omni is None


# --------------------------- OODA 0: Live-Feedback + Rolle --------------------

def test_omni_prompt_matches_tools(backend):
    """Neuer englischer Prompt: Rolle, Ablauf, keine Annahmen, Brief-Leitfaden, Sprache; nur vorhandene Tools."""
    import re
    from toolboxv2.mods.isaa.extras.icli2.voice import OMNI_TOOLS
    asyncio_run(backend._do_voice("omni"))
    si = FakeOmniSession.instances[-1].backend.system_instruction
    for part in ("'self'", "'default'", "'default__omni'", "NO ASSUMPTIONS", "Do not assume and do not fill gaps",
                 "BRIEF", "GOAL:", "DONE WHEN:", "[EVENT]", "language of the user's last utterance",
                 "/omni/jobs/<job_id>.md", "[HANDOVER IN"):
        assert part in si, part
    named = set(re.findall(r"\b([a-z_]+)\(", si))
    assert named & {"compress_session", "vfs_peek", "vfs_tree_peek"} == set()
    assert named <= set(OMNI_TOOLS)                       # jeder Aufruf im Prompt ist ein echtes Omni-Tool
    assert all(t in si for t in ("delegate(brief)", "reply(target, text)", "file_peek", "world_model_edit"))


def test_omni_language_setting(backend):
    backend.save_setting("omni_language", "de")
    backend._load_settings()
    asyncio_run(backend._do_voice("omni"))
    assert "Always answer in de" in FakeOmniSession.instances[-1].backend.system_instruction


def test_omni_uses_agent_world_model(backend, tmp_path):
    """Kein eigenes Omni-Weltmodell: Agent ohne Modell bekommt {"user": {}} (in agent.json), Omni dessen
    world_model_get/edit, der Block steht am Ende des Omni-Prompts und Edits landen im Agenten."""
    import json as _json
    asyncio_run(backend._do_voice("omni"))
    sess = FakeOmniSession.instances[-1]
    agent = backend.fake_agent
    assert agent.world_model == {"user": {}}
    assert _json.loads((tmp_path / "agent.json").read_text())["world_model"] == {"user": {}}
    names = {s["function"]["name"] for s in sess.started}
    assert {"world_model_get", "world_model_edit"} <= names
    si = sess.backend.system_instruction
    assert si.index("WORKFLOW") < si.index("[HANDOVER IN") < si.rindex("[ALWAYS-ON WORLD MODEL") and si.rstrip().endswith("{\"user\": {}}")
    edit = sess.tools.get_function("world_model_edit")
    asyncio_run(edit(selector="user.name", value="Markin"))
    assert agent.world_model["user"]["name"] == "Markin"
    assert _json.loads((tmp_path / "agent.json").read_text())["world_model"]["user"]["name"] == "Markin"
    assert "Markin" in sess.kw["context_provider"]()


def test_omni_live_events(backend):
    """Phasen + Transkript gehen als P.OMNI-Daten an die UI; fertige Saetze als said/answered."""
    events = []
    backend.attach_omni_events(lambda **d: events.append(d))
    asyncio_run(backend._do_voice("omni"))
    events.clear()
    b = backend
    b._omni_on_phase("speech_detected", {})
    b._omni_on_text("Lies bitte ")
    b._omni_on_text("main.rs")
    assert events[-1]["phase"] == "spricht" and events[-1]["text"] == "Lies bitte main.rs"
    b._omni_on_phase("speech_end", {})
    assert any(e.get("said") == "Lies bitte main.rs" for e in events)
    b._omni_on_phase("tool_start", {"name": "delegate"})
    assert events[-1]["phase"] == "tool" and events[-1]["tool"] == "delegate"
    b._omni_on_phase("audio_playing", {})
    b._omni_on_text("Ich bin dran.")
    assert events[-1]["phase"] == "antwortet" and events[-1]["text"] == "Ich bin dran."
    b._omni_on_phase("waiting", {})
    assert any(e.get("answered") == "Ich bin dran." for e in events)
    assert events[-1]["phase"] == "hoert" and events[-1]["active"] is True
    asyncio_run(backend._do_voice("omni"))                # Stop
    assert events[-1]["active"] is False


def test_omni_delegate_runs_in_child_session_and_hands_over(backend):
    """delegate startet ueber Engine.spawn einen Lauf in '<session>__omni' (VFS der Chat-Session), Bericht in
    /omni/jobs/<job>.md, Ende -> [EVENT] in die Warteschlange; Stop -> rev-0001.md + Uebergabe-Nachricht."""
    import json as _json
    calls = []

    async def spawn(agent, session, query, kind="job", stream=None, on_start=None):
        calls.append((agent, session, query, kind))
        if on_start:
            on_start("r9")
        return "fertig: /x.md"

    backend._spawn = spawn
    agent = backend.fake_agent

    async def go():
        parent = await agent.session_manager.get_or_create("default")
        parent.history += [{"role": "user", "content": "baue x"},
                           {"role": "assistant", "content": "RUN SUMMARY [a1]: GOAL: x DONE: ok"}]
        await backend._do_voice("omni")
        sess = FakeOmniSession.instances[-1]
        out = _json.loads(await sess.tools.execute("delegate", brief="GOAL: Baue X\nDONE WHEN: /x.md da"))
        await asyncio.sleep(0.05)
        st = next(j for j in sess.jobs.live_state() if j["job_id"] == out["job_id"])
        await backend._omni_job_done({**st, "result": sess.jobs.result(out["job_id"])})
        backend._omni_on_phase("speech_detected", {})
        backend._omni_on_text("Bau X")
        backend._omni_on_phase("speech_end", {})
        child = agent.session_manager.get("default__omni")
        res = await backend._do_voice("omni")                 # Stop -> Uebergabe
        return out, sess, parent, child, res

    out, sess, parent, child, res = asyncio_run(go())
    assert out["status"] == "started" and out["session"] == "default__omni"
    assert calls == [("self", "default__omni", "GOAL: Baue X\nDONE WHEN: /x.md da", "omni")]
    assert child.shared_from == "default" and child.vfs is parent.vfs            # gemeinsames VFS
    report = parent.vfs.read(f"/omni/jobs/{out['job_id']}.md")["content"]
    assert "GOAL: Baue X" in report and "fertig: /x.md" in report
    assert sess.notes and sess.notes[-1][1] == f"job:{out['job_id']}" and "[EVENT]" in sess.notes[-1][2]
    rev = parent.vfs.read("/global/.memory/omni/self/default/rev-0001.md")["content"]
    assert "Bau X" in rev and out["job_id"] in rev and "SUMMARY" in rev
    assert parent.history[-1]["content"].startswith("OMNI HANDOVER [rev-0001]: SUMMARY")
    assert "/global/.memory/omni/self/default/rev-0001.md" in parent.history[-1]["content"]
    assert "rev-0001.md" in res["text"]


def test_omni_run_end_events(backend):
    """on_run_end: Rueckfrage/Pause/Fehler von Laeufen dieser Session -> [EVENT] mit Prioritaet 2;
    fremde Sessions und normale Enden nicht; reply beantwortet ueber die Lauf-Session."""
    import json as _json
    calls = []

    async def spawn(agent, session, query, kind="job", stream=None, on_start=None):
        calls.append((session, query))
        return "ok"
    backend._spawn = spawn
    asyncio_run(backend._do_voice("omni"))
    sess = FakeOmniSession.instances[-1]
    backend.on_run_end({"run": "r1", "agent": "self", "session": "default", "status": "done",
                        "answer": "Welche Datei meinst du?", "error": ""})
    backend.on_run_end({"run": "r2", "agent": "self", "session": "other", "status": "failed", "answer": ""})
    backend.on_run_end({"run": "r3", "agent": "self", "session": "default", "status": "done", "answer": "fertig."})
    backend.on_run_end({"run": "r4", "agent": "self", "session": "default__omni", "status": "failed",
                        "answer": "", "error": "boom"})
    assert [(p, k) for p, k, _ in sess.notes] == [(2, "run:r1"), (2, "run:r4")]
    assert "asks: Welche Datei" in sess.notes[0][2] and "boom" in sess.notes[1][2]
    out = _json.loads(asyncio_run(sess.tools.execute("reply", target="r1", text="die main.rs")))
    asyncio_run(asyncio.sleep(0))
    assert out["session"] == "default"
    backend.save_setting("omni_proactive", False)
    backend._load_settings()
    backend.on_run_end({"run": "r5", "agent": "self", "session": "default", "status": "paused", "answer": ""})
    assert len(sess.notes) == 2


def test_omni_settings_cycle(backend):
    res = asyncio_run(backend._do_voice("set:omni_mode"))
    assert "local" in res["text"] and backend._settings["omni_mode"] == "local"
    asyncio_run(backend._do_voice("set:omni_mode"))
    asyncio_run(backend._do_voice("set:omni_mode"))
    assert backend._settings["omni_mode"] == "cloud"


def test_omni_line_render():
    """Fusszeile: hoert zu / denkt / Tool-Text / spricht / fasst zusammen; leer ohne Session."""
    from toolboxv2.mods.isaa.extras.icli2.app import omni_line
    assert omni_line({}, "x") == ""
    assert "hört zu" in omni_line({"active": True, "phase": "hoert"}, "x")
    assert "‹hallo›" in omni_line({"active": True, "phase": "spricht", "text": "hallo"}, "x")
    assert "denkt nach" in omni_line({"active": True, "phase": "denkt"}, "x")
    assert "delegiert" in omni_line({"active": True, "phase": "tool", "tool": "delegate"}, "x")
    assert "fasst zusammen" in omni_line({"active": True, "phase": "fasst", "tool": "baue-x-1"}, "x")
    line = omni_line({"active": True, "phase": "antwortet", "text": "[b]kein markup[/b]", "jobs": 2}, "x")
    assert "spricht" in line and "2 Aufträge" in line and "\\[b]" in line
    assert "übernimmt Kontext" in omni_line({"active": True, "phase": "kontext"}, "x")
    assert "3 Ereignisse warten" in omni_line({"active": True, "phase": "hoert", "events": 3}, "x")
    assert "Verbindung verloren" in omni_line({"active": True, "phase": "fehler", "tool": "x"}, "x")
