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
# Die Arbeit macht der Agent der Session ueber delegate (erscheint als Lauf im Chat).
OMNI_TOOLS = ("delegate", "agent_status", "agent_result", "agent_stop", "vfs_peek", "vfs_tree_peek",
              "chat_history", "chat_executions", "world_model_get", "world_model_edit")

ICLI2_OMNI_ROLE = """ICLI2 SESSION — your role
- You are the voice front of the text session '{session}' of agent '{agent}'. You only talk, listen and
  delegate. You have NO tools to do work yourself; never claim you did something a job did not report.
- The user may have worked in that session before you started. When a request refers to earlier work
  ("das", "die Datei", "weiter"), call chat_history() first; chat_executions() shows what is running.
- Understand before you delegate: if goal or target is unclear, ask ONE short question. Once clear,
  call delegate(query) ONCE with a complete, self-contained task (goal, files/places, constraints,
  expected result). The agent does not hear this conversation — the query is all it gets.
- delegate runs in that session and is shown to the user as a run in the chat. Say in one short
  sentence that you are on it, then stay available. Check with agent_status / agent_result,
  look at files with vfs_peek / vfs_tree_peek (job_id), cancel with agent_stop."""


def omni_instruction(base: str, tools: set[str], agent: str, session: str) -> str:
    """System-Prompt fuer Omni in der icli2: Basis aus omni.py, ohne Abschnitte fuer Tools, die es hier
    nicht gibt (sonst verlangt der Prompt Tools, die das Modell nicht hat), plus die icli2-Rolle."""
    drop = {"WORLD MODEL": "world_model_edit", "STAY FAST": "compress_session"}
    keep = []
    for block in base.strip().split("\n\n"):
        head = block.lstrip().split("\n", 1)[0]
        need = next((tool for key, tool in drop.items() if head.startswith(key)), None)
        if need is None or need in tools:
            keep.append(block.strip())
    keep.append(ICLI2_OMNI_ROLE.format(agent=agent, session=session))
    return "\n\n".join(keep)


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

    async def _omni_toggle(self) -> dict:
        """Omni: Backend + Mikro + Player. Das Omni-Modell bekommt nur OMNI_TOOLS (delegieren, sichten),
        der Live-Zustand geht als P.OMNI an die UI (Fusszeile unter der Eingabe).
        Weltmodell = das des Agenten (agent.json). Ohne VAD und Zustandsspeicher."""
        if self._v_recording:
            raise RuntimeError("Aufnahme läuft – erst mit F4 beenden")
        if self._v_omni:
            sess, self._v_omni = self._v_omni, None
            sess.is_active = False
            try:
                await sess.stop()
            finally:
                self._omni_emit(active=False, phase="aus")
            return {"text": "Omni-Session beendet"}
        from toolboxv2.mods.isaa.base.audio_io.omni import (
            OMNI_SYSTEM_INSTRUCTION, JobManager, OmniSession, VoiceModeConfig)
        from toolboxv2.mods.isaa.base.audio_io.audio_recorder import LocalMicRecorder
        from toolboxv2.mods.isaa.base.audio_io.audioIo import LocalPlayer, StreamingLocalPlayer
        agent = await self._agent()
        jobs = JobManager()
        tools, specs = self._omni_tools(agent, jobs)
        names = {s.get("function", s).get("name") for s in specs}
        from toolboxv2.mods.isaa.base.Agent.builder import world_model_block

        def instruction() -> str:                        # Weltmodell des Agenten ans Ende (cache-stabil davor)
            return "\n\n".join(p for p in (omni_instruction(OMNI_SYSTEM_INSTRUCTION, names, self.agent,
                                                               self.session), world_model_block(agent)) if p)
        cfg = VoiceModeConfig(mode="omni_cloud", device="cuda", agent=agent,
                              kwargs={"voice": "Algenib", "input_transcription": True,
                                      "output_transcription": True, "thinking_level": None})

        def _backend():
            b = cfg.build_backend()
            if b is not None and hasattr(b, "system_instruction"):
                b.system_instruction = instruction()
            return b
        backend = _backend()
        if backend is None:
            raise RuntimeError("Kein Omni-Backend verfügbar")
        stream = backend.backend_name == "GeminiLiveBackend"
        player = (StreamingLocalPlayer(device=self._v_dev_out, sample_rate=24000) if stream
                  else LocalPlayer(device=self._v_dev_out or 0))
        self._v_live = {"phase": "hoert", "in": "", "out": "", "tool": ""}
        # on_phase/on_text ersetzen omni.PhaseCallback: der druckt Spinner ins Terminal (zerstoert die TUI)
        sess = OmniSession(backend, backend_factory=_backend, recorder=LocalMicRecorder(device=self._v_dev_in),
                           player=player, tools=tools, jobs=jobs,
                           output_sample_rate=24000 if stream else None, buffer_audio=not stream,
                           summarizer_agent=agent, context_provider=lambda: world_model_block(agent),
                           on_phase=self._omni_on_phase, on_text=self._omni_on_text,
                           on_job_done=self._omni_job_done)
        sess.is_active = True
        self._v_omni = sess
        try:
            await sess.start(tool_specs=specs)
        except Exception:
            sess.is_active = False
            self._v_omni = None
            self._omni_emit(active=False, phase="aus")
            raise
        self._omni_emit(phase="hoert")
        return {"text": f"Omni-Session aktiv – einfach sprechen · delegiert an {self.agent} · {self.session}"}

    def _omni_tools(self, agent, jobs) -> tuple:
        """Eigener ToolManager nur fuer Omni (die Agent-Tools bleiben unberuehrt).
        delegate startet ueber Engine.spawn einen normalen Lauf in der aktiven Session."""
        from toolboxv2.mods.isaa.base.Agent.builder import omni_world_model
        from toolboxv2.mods.isaa.base.Agent.tool_manager import ToolManager
        from toolboxv2.mods.isaa.base.audio_io.omni import (
            make_agent_tools, make_chat_view_tools, make_vfs_peek_tools)
        backend = self

        async def delegate(query: str) -> str:
            """Hand ONE complete, self-contained task to the session agent (it does the real work).
            Returns a job_id at once; you are notified when it finishes."""
            if backend._spawn is None:
                return "Error: no engine to run the task"
            name, session = backend.agent, backend.session
            job_id = jobs.spawn("agent", query, lambda: backend._spawn(name, session, query, kind="omni"),
                                session_id=session)
            backend._omni_emit()                         # Zahl laufender Auftraege in der Fusszeile
            return json.dumps({"job_id": job_id, "status": "started", "agent": name, "session": session})

        def history(n: int) -> list[dict]:
            sm = getattr(agent, "session_manager", None)
            sess = sm.get(backend.session) if sm is not None else None
            return sess.get_history_for_llm(n) if sess is not None else []

        tm = ToolManager()
        entries = [{"tool_func": delegate, "name": "delegate", "description": delegate.__doc__,
                    "category": ["omni"]},
                   *make_agent_tools(jobs, lambda _name: agent),
                   *make_vfs_peek_tools(agent, jobs),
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
            new = OMNI_PHASE.get(str(val))
            if new is None:                              # z. B. speaker_detected: Zustand bleibt
                return
            old = live["phase"]
            if old == "antwortet" and new != "antwortet" and live["out"].strip():
                self._omni_emit(answered=live["out"].strip())   # fertige Antwort in den Verlauf
                live["out"] = ""
            if val == "speech_detected":
                live["in"] = ""
            if val == "speech_end" and live["in"].strip():
                self._omni_emit(said=live["in"].strip())         # was der Nutzer gesagt hat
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
        """on_job_done: Fusszeile 'fasst zusammen', dann wie omni.py das Ergebnis ansagen lassen."""
        sess = self._v_omni
        label = str(state.get("label") or state.get("job_id") or "")
        self._v_live.update(phase="fasst", tool=label[:60])
        self._omni_emit()
        if sess is None:
            return
        result = str(state.get("result") or "")
        await sess.send_user_text(
            f"[system] The delegated task '{label}' (job {state.get('job_id')}) just finished "
            f"({state.get('status')}). Briefly tell the user and summarize the result:\n{result[:1500]}")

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
