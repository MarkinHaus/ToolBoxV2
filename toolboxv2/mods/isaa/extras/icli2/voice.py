"""Sprache fuer icli2: Aufnahme -> Text (F4), Sprachausgabe pro Anfrage (#audio), Geraete, Omni.
Es gibt bewusst keinen Dauer-Schalter fuers Vorlesen: gesprochen wird nur, wenn die Nachricht
auf "#audio" endet (wie in der alten icli) - oder in einer Omni-Session.
Alle Audio-/toolboxv2-Importe sind lazy: ohne Sprachnutzung wird kein Audio-Code geladen.
Wiederverwendet: audio_recorder.LocalMicRecorder, Stt.transcribe, audioIo.AudioStreamPlayer/LocalPlayer,
omni.OmniSession (wie flows/isaa/icli.py)."""
from __future__ import annotations

import asyncio
import json

_MIN_LEN = 30                       # Mindestlaenge eines Satzes (wie icli _drain_agent_stream)
_ENDS = (".", "!", "?", ":", "\n\n")


def split_speakable(buffer: str, chunk: str, in_code: bool) -> tuple[list[str], str, bool]:
    """Satz-Pufferung: (sprechbare Saetze, Rest-Puffer, neuer in_code-Zustand). Rein, ohne Audio."""
    out: list[str] = []
    if "```" in chunk:                                   # Codeblock-Grenze: Chunk verwerfen
        in_code = not in_code
        if in_code and buffer.strip():
            out.append(buffer)
            buffer = ""
        return out, buffer, in_code
    if in_code:
        return out, buffer, in_code
    buffer += chunk
    if buffer.rstrip().endswith(_ENDS) and len(buffer.strip()) >= _MIN_LEN:
        out.append(buffer)
        buffer = ""
    return out, buffer, in_code


# Omni-Phase (omni.OmniPhase.value) -> Live-Zustand fuer die Fusszeile der icli2
OMNI_PHASE = {"waiting": "hoert", "speech_detected": "spricht", "speaking": "spricht",
              "speech_end": "denkt", "thinking": "denkt", "audio_processing": "denkt",
              "tool_start": "tool", "tool_end": "denkt", "audio_playing": "antwortet"}
OMNI_TAIL = 300                     # so viele Zeichen Live-Transkript werden gehalten

# Omni ist in der icli2 nur die Sprach-Schnittstelle: diese Tools bekommt das Omni-Modell - und nur diese.
# Die Arbeit macht der Agent in der Kind-Session '<session>__omni' (gleiches VFS) ueber delegate/reply;
# sichten (Verlauf, Dateien, Weltmodell) darf Omni selbst, nur lesend - ausser dem Weltmodell.
OMNI_TOOLS = ("delegate", "reply", "agent_status", "agent_result", "agent_stop", "file_peek", "file_tree",
              "chat_history", "chat_executions", "world_model_get", "world_model_edit")
# Einstellungen (settings.json) mit Standardwerten
OMNI_DEFAULTS = {"omni_mode": "cloud", "omni_language": "auto", "omni_voice": "Algenib", "omni_vad": "silero",
                 "omni_proactive": True, "omni_local_url": "http://localhost:8080/v1", "omni_local_model": "",
                 "omni_tts_url": "", "omni_watchdog_s": 300}
OMNI_CHOICES = {"omni_mode": ["cloud", "local", "pipeline"], "omni_language": ["auto", "de", "en"],
                "omni_vad": ["silero", "rms", "off"], "omni_proactive": [True, False]}
OMNI_SETTING_ROWS = [("omni_mode", "Modus"), ("omni_language", "Sprache"), ("omni_vad", "VAD"),
                     ("omni_proactive", "proaktiv")]


class VoiceMixin:
    def _voice_init(self) -> None:
        """Zustand anlegen (idempotent)."""
        if getattr(self, "_v_ready", False):
            return
        self._v_ready = True
        self._v_recording = False
        self._v_buffer = ""
        self._v_in_code = False
        self._v_player = None
        self._v_recorder = None
        self._v_omni = None
        self._v_track = None                             # OmniTrack der laufenden Omni-Session
        self._v_events = 0                               # wartende [EVENT]s (Fusszeile)
        self._v_runs: dict = {}                          # run_id -> job_id
        self._v_run_session: dict = {}                   # run_id -> session (reply)
        self._v_frames: list[bytes] = []
        self._v_rec_task = None
        self._v_dev_in = None
        self._v_dev_out = None
        try:                                          # gespeicherte Geraetewahl
            saved_in, saved_out = self.get_voice_devices()
            if saved_in is not None:
                self._v_dev_in = int(saved_in)
            if saved_out is not None:
                self._v_dev_out = int(saved_out)
        except Exception:
            pass                                      # Standalone/ohne Backend-Settings
        self._v_tasks: set = set()

    # ---------- Aufnahme (F4) ----------
    async def _do_voice_toggle(self) -> dict:
        self._voice_init()
        if not self._v_recording:
            if self._v_omni:                             # beide wuerden das Mikrofon belegen
                raise RuntimeError("Omni-Session läuft – erst über /voice beenden")
            from toolboxv2.mods.isaa.base.audio_io.audio_recorder import LocalMicRecorder
            rec = LocalMicRecorder(device=self._v_dev_in)
            await rec.start()
            self._v_recorder, self._v_frames, self._v_recording = rec, [], True

            async def _collect():
                async for f in rec.frames():
                    self._v_frames.append(f)
            self._v_rec_task = asyncio.create_task(_collect())
            return {"text": "● Aufnahme läuft – F4 beendet"}
        self._v_recording = False
        rec, task = self._v_recorder, self._v_rec_task
        self._v_recorder = self._v_rec_task = None
        try:
            await rec.stop()
        finally:
            if task:
                task.cancel()
        audio = b"".join(self._v_frames)
        self._v_frames = []
        if not audio:
            return {"text": "Nichts verstanden", "level": "warn"}
        from toolboxv2.mods.isaa.base.audio_io.Stt import STTConfig, transcribe
        result = await asyncio.to_thread(transcribe, audio, STTConfig(language="de"))
        text = (getattr(result, "text", "") or "").strip()
        return {"draft": text} if text else {"text": "Nichts verstanden", "level": "warn"}

    # ---------- Einstellungen / Geraete ----------
    async def _devices(self) -> list[tuple[int, dict]]:
        import sounddevice as sd
        devs = await asyncio.to_thread(sd.query_devices)
        return [(i, d) for i, d in enumerate(devs)]

    async def _rows_voice(self) -> tuple[str, list[dict]]:
        self._voice_init()
        rows = [
            {"value": "omni", "label": "Omni-Session", "hint": "läuft" if self._v_omni else "aus"},
        ]
        for key, label in OMNI_SETTING_ROWS:
            val = self._omni_cfg(key)
            shown = ("an" if val else "aus") if isinstance(val, bool) else str(val)
            rows.append({"value": f"set:{key}", "label": f"Omni {label}: {shown}",
                         "hint": "wechseln · wirkt beim nächsten Start"})
        try:
            for i, d in await self._devices():
                if d["max_input_channels"] > 0:
                    rows.append({"value": f"in:{i}", "label": f"Eingabe: {d['name']}",
                                 "hint": "aktiv" if self._v_dev_in == i else ""})
                if d["max_output_channels"] > 0:
                    rows.append({"value": f"out:{i}", "label": f"Ausgabe: {d['name']}",
                                 "hint": "aktiv" if self._v_dev_out == i else ""})
        except Exception as e:
            rows.append({"value": "", "label": "Geräte nicht lesbar", "hint": str(e)[:60]})
        return "Sprache", rows

    async def _ensure_player(self):
        if self._v_player is None:
            from toolboxv2.mods.isaa.base.audio_io.Tts import TTSBackend, TTSConfig
            from toolboxv2.mods.isaa.base.audio_io.audioIo import AudioStreamPlayer, LocalPlayer
            tts_provider, tts_voice = self.get_tts_config()
            cfg = TTSConfig(backend=TTSBackend(tts_provider), voice=tts_voice, language="de")
            self._v_player = AudioStreamPlayer(
                player_backend=LocalPlayer(device=self._v_dev_out or 0), tts_config=cfg,
                session_id=getattr(self, "session", "default"))
        await self._v_player.start()

    async def _reset_player(self) -> None:
        if self._v_player is not None:
            try:
                await self._v_player.stop()
            except Exception as e:
                self.app.logger.warning(f"voice player stop: {e}")
            self._v_player = None                        # wird bei der naechsten #audio-Anfrage neu gebaut

    async def _do_voice(self, op: str) -> dict:
        self._voice_init()
        if op == "omni":
            return await self._omni_toggle()
        if op.startswith("set:"):
            return await self._omni_cycle(op[4:])
        kind, _, num = op.partition(":")
        if kind not in ("in", "out") or not num.lstrip("-").isdigit():
            raise ValueError(f"Unbekannte Sprach-Option: {op}")
        idx = int(num)
        if kind == "in":
            self._v_dev_in = idx
            await asyncio.to_thread(self.save_setting, "voice_input_device", idx)
        else:
            self._v_dev_out = idx
            await asyncio.to_thread(self.save_setting, "voice_output_device", idx)
            await self._reset_player()
        return {"text": f"{'Eingabe' if kind == 'in' else 'Ausgabe'}-Gerät: {idx}"}

    async def _omni_cycle(self, key: str) -> dict:
        """Omni-Einstellung auf den naechsten Wert schalten (URLs/Modelle: settings.json)."""
        choices = OMNI_CHOICES.get(key)
        if choices is None:
            raise ValueError(f"Unbekannte Omni-Einstellung: {key}")
        cur = self._omni_cfg(key)
        nxt = choices[(choices.index(cur) + 1) % len(choices)] if cur in choices else choices[0]
        await asyncio.to_thread(self.save_setting, key, nxt)
        return {"text": f"Omni {key[5:]}: {nxt} (wirkt beim nächsten Omni-Start)"}

    def _omni_cfg(self, key: str):
        cfg = getattr(self, "_settings", None) or {}
        return cfg.get(key, OMNI_DEFAULTS[key])

    async def _omni_toggle(self) -> dict:
        """Omni an/aus. An: Kontext der Chat-Session uebernehmen (Fusszeile 'übernimmt Kontext'),
        Kind-Session '<session>__omni' mit gemeinsamem VFS, Omni bekommt nur OMNI_TOOLS.
        Aus: Revisionsdatei + Uebergabe-Nachricht in die Chat-Session. Laufende Auftraege laufen weiter."""
        if self._v_recording:
            raise RuntimeError("Aufnahme läuft – erst mit F4 beenden")
        if self._v_omni:
            return await self._omni_stop()
        from toolboxv2.mods.isaa.base.Agent.builder import world_model_block
        from toolboxv2.mods.isaa.base.audio_io.omni import JobManager, OmniSession
        from .omni_track import OmniTrack, omni_prompt
        agent = await self._agent()
        self._v_live = {"phase": "kontext", "in": "", "out": "", "tool": ""}
        self._v_events = 0
        self._omni_emit(active=True, phase="kontext")
        track = OmniTrack(agent, self.agent, self.session)
        try:
            context = await track.open()
            jobs = JobManager()
            tools, specs = self._omni_tools(agent, jobs, track)
            mode = str(self._omni_cfg("omni_mode"))

            def instruction() -> str:                    # statisch zuerst, Weltmodell am Ende
                return "\n\n".join(p for p in (omni_prompt(self.agent, self.session,
                                                             str(self._omni_cfg("omni_language"))),
                                                 context, world_model_block(agent)) if p)
            make_backend = self._omni_backend_factory(mode, agent, instruction)
            backend = make_backend()
            if backend is None:
                raise RuntimeError(f"Kein Omni-Backend für Modus '{mode}'")
            stream = backend.backend_name == "GeminiLiveBackend"
            player = self._omni_player(stream)
            # on_phase/on_text ersetzen omni.PhaseCallback: der druckt Spinner ins Terminal (zerstoert die TUI)
            sess = OmniSession(
                backend, backend_factory=make_backend, recorder=self._omni_recorder(),
                player=player, tools=tools, jobs=jobs,
                output_sample_rate=24000 if stream else None, buffer_audio=not stream,
                vad=self._omni_vad(mode), summarizer_agent=agent,
                context_provider=lambda: world_model_block(agent),
                on_phase=self._omni_on_phase, on_text=self._omni_on_text, on_job_done=self._omni_job_done,
                quiet_gate=True, on_events=self._omni_on_events, async_tools=True,
                cancel_jobs_on_stop=False, idle_reconnect_s=float(self._omni_cfg("omni_watchdog_s") or 0))
        except Exception:
            self._omni_emit(active=False, phase="aus")
            raise
        sess.is_active = True
        self._v_omni, self._v_track = sess, track
        try:
            await sess.start(tool_specs=specs)
        except Exception:
            sess.is_active = False
            self._v_omni = self._v_track = None
            self._omni_emit(active=False, phase="aus")
            raise
        self._v_live["phase"] = "hoert"
        self._omni_emit(phase="hoert")
        return {"text": f"Omni-Session aktiv ({mode}) – einfach sprechen · Aufträge laufen in "
                        f"{track.child} · Kontext von {self.session} übernommen"}

    async def _omni_stop(self) -> dict:
        sess, self._v_omni = self._v_omni, None
        track, self._v_track = getattr(self, "_v_track", None), None
        sess.is_active = False
        path = ""
        try:
            await sess.stop()
        finally:
            if track is not None:
                self._omni_emit(active=True, phase="fasst", tool="Übergabe")
                track.open_events = [e[3] for e in getattr(sess, "_events", [])]   # nicht mehr besprochen
                for jid, st in ((j["job_id"], j) for j in sess.jobs.live_state()):
                    if st["status"] == "running" and jid in track.jobs:
                        track.jobs[jid]["status"] = "running (continues in the chat)"
                try:
                    path = await track.close()
                except Exception as e:
                    self.app.logger.warning(f"omni handover: {e}")
            self._omni_emit(active=False, phase="aus")
        return {"text": "Omni-Session beendet" + (f" · Übergabe: {path}" if path else "")}

    def _omni_recorder(self):
        from toolboxv2.mods.isaa.base.audio_io.audio_recorder import LocalMicRecorder
        return LocalMicRecorder(device=self._v_dev_in)

    def _omni_player(self, stream: bool):
        from toolboxv2.mods.isaa.base.audio_io.audioIo import LocalPlayer, StreamingLocalPlayer
        return (StreamingLocalPlayer(device=self._v_dev_out, sample_rate=24000) if stream
                else LocalPlayer(device=self._v_dev_out or 0))

    def _omni_vad(self, mode: str = "cloud"):
        """omni_vad: silero (Standard, faellt auf rms zurueck) | rms | off. local/pipeline brauchen eine VAD
        (ihr Zug endet an der Sprech-Ende-Flanke) - dort wird 'off' zu rms."""
        kind = str(self._omni_cfg("omni_vad") or "off").lower()
        if kind == "off" and mode in ("local", "pipeline"):
            kind = "rms"
        if kind == "silero":
            try:
                from toolboxv2.mods.isaa.base.audio_io.audio_live import SileroVAD
                return SileroVAD(threshold=0.5)
            except Exception as e:
                self.app.logger.warning(f"omni: Silero-VAD nicht verfügbar ({e}) – nutze RMS")
                kind = "rms"
        if kind == "rms":
            from .omni_local import RmsVAD
            return RmsVAD()
        return None

    def _omni_backend_factory(self, mode: str, agent, instruction):
        """Factory fuer OmniSession(backend_factory=...): jeder Aufruf baut ein frisches Backend mit dem
        aktuellen Prompt (Reconnect/Restart). cloud = Gemini Live, local = OpenAI-kompatibler Server,
        pipeline = schlanker Sprachagent (STT -> Blitz/Fast mit Omni-Tools -> TTS)."""
        if mode == "local":
            from .omni_local import make_local_backend
            return lambda: make_local_backend(self._settings_view(), instruction())
        if mode == "pipeline":
            from .omni_local import make_pipeline_backend
            return lambda: make_pipeline_backend(agent, self._settings_view(), instruction(),
                                                 tts_config=self.get_tts_config())
        from toolboxv2.mods.isaa.base.audio_io.omni import VoiceModeConfig
        cfg = VoiceModeConfig(mode="omni_cloud", device="cuda", agent=agent,
                              kwargs={"voice": str(self._omni_cfg("omni_voice")), "input_transcription": True,
                                      "output_transcription": True, "thinking_level": None})

        def make():
            b = cfg.build_backend()
            if b is not None and hasattr(b, "system_instruction"):
                b.system_instruction = instruction()
            return b
        return make

    def _settings_view(self) -> dict:
        return {k: self._omni_cfg(k) for k in OMNI_DEFAULTS}

    def _omni_tools(self, agent, jobs, track) -> tuple:
        """Eigener ToolManager nur fuer Omni (die Agent-Tools bleiben unberuehrt).
        delegate/reply starten ueber Engine.spawn normale Laeufe in der Kind-Session (sichtbar im Chat)."""
        from toolboxv2.mods.isaa.base.Agent.builder import omni_world_model
        from toolboxv2.mods.isaa.base.Agent.tool_manager import ToolManager
        from toolboxv2.mods.isaa.base.audio_io.omni import (
            _slice_read_only, make_agent_tools, make_chat_view_tools)
        backend = self
        self._v_runs = {}                                # run_id -> job_id (fuer on_run_end)
        self._v_run_session = {}                         # run_id -> session (fuer reply)

        def start(session: str, text: str, label: str) -> str:
            """Lauf in `session` als Omni-Auftrag starten; die Lauf-ID kommt ueber on_start (on_run_end)."""
            if backend._spawn is None:
                return ""
            ref = {"job": ""}

            def on_start(run_id: str) -> None:           # laeuft erst im Job-Task, ref ist dann gesetzt
                backend._v_runs[run_id] = ref["job"]
                backend._v_run_session[run_id] = session

            ref["job"] = jobs.spawn("agent", label, lambda: backend._spawn(
                backend.agent, session, text, kind="omni", on_start=on_start), session_id=session)
            track.job_started(ref["job"], text)
            backend._omni_emit()                         # Zahl laufender Auftraege in der Fusszeile
            return ref["job"]

        async def delegate(brief: str) -> str:
            """Hand ONE complete brief (GOAL/CONTEXT/WHERE/CONSTRAINTS/DONE WHEN/REPORT) to the agent.
            It runs in the background in the voice track session (shared files) and shows up in the chat.
            Returns a job_id at once; you get an [EVENT] when it finishes."""
            job = start(track.child, brief, brief.splitlines()[0][:80] if brief.strip() else "job")
            if not job:
                return "Error: no engine to run the task"
            return json.dumps({"job_id": job, "status": "started", "session": track.child,
                               "report": f"/omni/jobs/{job}.md"})

        async def reply(target: str, text: str) -> str:
            """Answer a run or job that asked a question or is paused ([EVENT]). target: the job_id or run id
            from the event; text: the user's decision, complete and self-contained. Starts a follow-up run
            in the same session and returns its job_id."""
            run_session = backend._v_run_session.get(target)
            if run_session is None:
                job_session = jobs.session_id(target)
                run_session = job_session
            if run_session is None:
                return f"Error: unknown target {target!r} (use the job_id or run id from the [EVENT])"
            job = start(run_session, text, f"reply {target}: {text[:60]}")
            return json.dumps({"job_id": job, "status": "started", "session": run_session}) if job \
                else "Error: no engine to run the task"

        def _vfs():
            return getattr(track, "vfs", None)

        async def file_peek(path: str, scroll_to: str = "", line_start: int = 1, line_end: int = -1) -> str:
            """Read-only look at a tight slice of one file of the session (shared with your jobs), e.g. a job
            report /omni/jobs/<job_id>.md. scroll_to centers on a text pattern."""
            vfs = _vfs()
            if vfs is None:
                return json.dumps({"success": False, "error": "no session files"})
            res = _slice_read_only(vfs, path, int(line_start), int(line_end), scroll_to or None, 40)
            if res.get("success") and len(res.get("content", "")) > 6000:
                res["content"] = res["content"][:6000] + "\n... [slice truncated]"
            return json.dumps(res, ensure_ascii=False)

        async def file_tree(path: str = "/", max_depth: int = 2) -> str:
            """Read-only, shallow directory tree of the session files."""
            vfs = _vfs()
            if vfs is None:
                return json.dumps({"success": False, "error": "no session files"})
            try:
                np = vfs._normalize_path(path)
                return json.dumps({"success": True, "path": np,
                                   "tree": vfs._build_tree_string(np, max_depth=int(max_depth)) or "(empty)"},
                                  ensure_ascii=False)
            except Exception as e:
                return json.dumps({"success": False, "error": str(e)})

        def history(n: int) -> list[dict]:               # der CHAT-Session, nicht der Omni-Spur
            sm = getattr(agent, "session_manager", None)
            sess = sm.get(backend.session) if sm is not None else None
            return sess.get_history_for_llm(n) if sess is not None else []

        tm = ToolManager()
        entries = [{"tool_func": delegate, "name": "delegate", "description": delegate.__doc__, "category": ["omni"]},
                   {"tool_func": reply, "name": "reply", "description": reply.__doc__, "category": ["omni"]},
                   {"tool_func": file_peek, "name": "file_peek", "description": file_peek.__doc__,
                    "category": ["omni", "read"]},
                   {"tool_func": file_tree, "name": "file_tree", "description": file_tree.__doc__,
                    "category": ["omni", "read"]},
                   *make_agent_tools(jobs, lambda _name: agent),
                   *make_chat_view_tools(getattr(agent, "list_executions", list), history),
                   *omni_world_model(agent)]                 # das des Agenten; fehlt es: {"user": {}}
        seen: set[str] = set()
        for t in entries:                                # erstes gewinnt: make_agent_tools bringt ein eigenes
            if t["name"] in OMNI_TOOLS and t["name"] not in seen:   # delegate mit (an der Engine vorbei)
                seen.add(t["name"])
                tm.register(t["tool_func"], name=t["name"], description=t["description"],
                            category=list(t.get("category") or []))
        return tm, tm.get_all_litellm()

    # ---------- Omni: Live-Zustand -> UI ----------
    def attach_omni_events(self, emit) -> None:
        """Von der Engine gesetzt: emit(**data) erzeugt ein P.OMNI-Event."""
        self._v_omni_emit = emit

    def _omni_emit(self, **data) -> None:
        emit = getattr(self, "_v_omni_emit", None)
        if emit is None:
            return
        live = getattr(self, "_v_live", None) or {}
        sess = getattr(self, "_v_omni", None)
        jobs = 0
        try:
            jobs = sum(1 for j in sess.jobs.live_state() if j["status"] == "running") if sess else 0
        except Exception:
            pass
        state = {"active": sess is not None, "phase": live.get("phase", "hoert"), "jobs": jobs,
                 "events": int(getattr(self, "_v_events", 0) or 0),
                 "tool": live.get("tool", ""),
                 "text": live.get("out" if live.get("phase") == "antwortet" else "in", "")}
        state.update(data)
        try:
            emit(**state)
        except Exception as e:
            self.app.logger.warning(f"omni emit: {e}")

    def _omni_on_phase(self, phase, meta=None) -> None:
        """Hook fuer OmniSession(on_phase=...). Laeuft im Engine-Loop, darf nie werfen."""
        try:
            live = self._v_live
            val = getattr(phase, "value", phase)
            if (meta or {}).get("error"):                # Reconnects aufgebraucht
                live.update(phase="fehler", tool=str(meta["error"])[:60])
                self._omni_emit()
                return
            new = OMNI_PHASE.get(str(val))
            if new is None:                              # z. B. speaker_detected: Zustand bleibt
                return
            old = live["phase"]
            track = getattr(self, "_v_track", None)
            if old == "antwortet" and new != "antwortet" and live["out"].strip():
                self._omni_emit(answered=live["out"].strip())   # fertige Antwort in den Verlauf
                if track is not None:
                    track.said("assistant", live["out"])
                live["out"] = ""
            if val == "speech_detected":
                live["in"] = ""
            if val == "speech_end" and live["in"].strip():
                self._omni_emit(said=live["in"].strip())         # was der Nutzer gesagt hat
                if track is not None:
                    track.said("user", live["in"])
            live["tool"] = str((meta or {}).get("name", "")) if new == "tool" else ""
            live["phase"] = new
            self._omni_emit()
        except Exception as e:
            self.app.logger.warning(f"omni phase: {e}")

    def _omni_on_text(self, text) -> None:
        """Transkript-Stueck: waehrend der Nutzer spricht -> Eingabe, sonst -> Antwort des Modells."""
        try:
            if not text:
                return
            live = self._v_live
            key = "in" if live["phase"] in ("hoert", "spricht") else "out"
            live[key] = (live[key] + text)[-OMNI_TAIL:]
            self._omni_emit()
        except Exception as e:
            self.app.logger.warning(f"omni text: {e}")

    async def _omni_job_done(self, state: dict) -> None:
        """on_job_done: Bericht nach /omni/jobs/<job>.md, dann als [EVENT] in die Warteschlange - Omni
        spricht erst, wenn niemand redet (quiet gate)."""
        sess, track = self._v_omni, getattr(self, "_v_track", None)
        jid = str(state.get("job_id") or "")
        result = str(state.get("result") or "")
        status = str(state.get("status") or "done")
        report = track.job_done(jid, status, result) if track is not None else ""
        self._omni_emit()
        if sess is None:
            return
        ok = status in ("done", "completed")
        if ok and result.rstrip().endswith("?"):
            return                                       # Rueckfrage: kommt ueber on_run_end (Prioritaet)
        sess.notify(f"[EVENT] job {jid} {'finished' if ok else status}. Review it against the brief, then report "
                    f"briefly. Result: {result[:1500]}" + (f" (report: {report})" if report else ""),
                    priority=1 if ok else 2, key=f"job:{jid}")

    def on_run_end(self, info: dict) -> None:
        """Von der Engine nach jedem Lauf: Rueckfragen, Pausen und Fehler von Laeufen dieser Session
        (Chat und Omni-Spur) gehen als [EVENT] an Omni - wenn proaktiv eingeschaltet."""
        sess, track = getattr(self, "_v_omni", None), getattr(self, "_v_track", None)
        if sess is None or track is None or not self._omni_cfg("omni_proactive"):
            return
        if info.get("session") not in (track.session, track.child) or info.get("agent") != track.agent_name:
            return
        from .omni_track import run_event
        ev = run_event(info, jobs_by_run=getattr(self, "_v_runs", {}))
        if ev is not None:
            self._v_run_session.setdefault(str(info.get("run")), str(info.get("session")))
            sess.notify(ev[1], priority=ev[0], key=f"run:{info.get('run')}")

    def _omni_on_events(self, n: int) -> None:
        self._v_events = int(n)
        self._omni_emit()

    # ---------- Vorlesen ----------
    def _speak(self, text: str) -> None:
        clean = text.strip()
        try:
            from toolboxv2 import remove_styles
            clean = remove_styles(clean)
        except Exception:
            pass
        if not clean or self._v_player is None:
            return
        low = clean.lower()
        from toolboxv2.mods.isaa.base.audio_io.Tts import TTSEmotion
        emo = (TTSEmotion.SERIOUS if any(w in low for w in ("error", "fehler", "achtung", "warning", "kritisch"))
               else TTSEmotion.EXCITED if any(w in low for w in ("!", "super", "perfekt", "great"))
               else TTSEmotion.NEUTRAL)
        t = asyncio.get_running_loop().create_task(self._v_player.queue_text(clean, emo))
        self._v_tasks.add(t)
        t.add_done_callback(self._v_tasks.discard)

    async def _voice_begin(self) -> bool:
        """Vor einer #audio-Antwort: Player bereitstellen. False (statt Fehler), wenn kein Audio geht."""
        try:
            self._voice_init()
            self._v_buffer, self._v_in_code = "", False
            await self._ensure_player()
            return True
        except Exception as e:
            self.app.logger.warning(f"voice begin: {e}")
            return False

    def _voice_feed(self, text: str) -> None:
        """Content-Chunk einer #audio-Antwort. Der Aufrufer entscheidet, ob gesprochen wird."""
        try:
            self._voice_init()
            out, self._v_buffer, self._v_in_code = split_speakable(self._v_buffer, text, self._v_in_code)
            for s in out:
                self._speak(s)
        except Exception as e:
            self.app.logger.warning(f"voice feed: {e}")

    def _voice_flush(self) -> None:
        try:
            self._voice_init()
            rest, self._v_buffer, self._v_in_code = self._v_buffer, "", False
            if rest.strip():
                self._speak(rest)
        except Exception as e:
            self.app.logger.warning(f"voice flush: {e}")

    async def _voice_close(self) -> None:
        self._voice_init()
        self._v_recording = False
        if self._v_omni is not None:                     # mit Uebergabe in die Chat-Session
            try:
                await self._omni_stop()
            except Exception as e:
                try:
                    self.app.logger.warning(f"voice close omni: {e}")
                except Exception:
                    pass
        steps = [(self._v_recorder, "stop"), (self._v_omni, "stop"), (self._v_player, "stop")]
        if self._v_rec_task:
            self._v_rec_task.cancel()
        if self._v_omni:
            self._v_omni.is_active = False
        for obj, meth in steps:
            if obj is None:
                continue
            try:
                await getattr(obj, meth)()
            except Exception as e:
                try:
                    self.app.logger.warning(f"voice close: {e}")
                except Exception:
                    pass
        if self._v_omni is not None:
            self._v_omni = None
            self._omni_emit(active=False, phase="aus")
        self._v_recorder = self._v_omni = self._v_player = self._v_rec_task = None
