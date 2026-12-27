"""
voice.py — Omni (speech-to-speech) for a chat in the browser.

The behaviour is the one of icli2 (`VoiceMixin`, `OmniTrack`): context handover, delegate/reply,
events, settings. Only the ends differ here:
  microphone  browser → WS op `omni_audio` (PCM16, 16 kHz, 80 ms frames) → WebRecorder
  speaker     BrowserPlayer → WS frame `omni_audio` (WAV)
  jobs        run in this chat through the StreamBridge, visible like any other message

One session per WS connection. Everything here runs on the loop of the WS worker, which handles
one message at a time: slow steps therefore run as tasks.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import logging
import os
import time
import uuid
import wave
from typing import Any, Awaitable, Callable

from toolboxv2.mods.isaa.base.audio_io.audioIo import AudioPlayer
from toolboxv2.mods.isaa.extras.icli2.settings import SettingsMixin
from toolboxv2.mods.isaa.extras.icli2.voice import OMNI_CHOICES, VoiceMixin

logger = logging.getLogger("isaa.ui.voice")

MAX_AUDIO_B64 = 64_000  # one message carries well under a second of sound
MODE_LABELS = {"cloud": "Gemini Live", "local": "Lokaler Server", "pipeline": "Sprache → Text → Sprache"}


class BrowserPlayer(AudioPlayer):
    """Hands WAV chunks to the browser and tracks how long it is going to play."""

    def __init__(self, send: Callable[[dict], None]):
        self._out = send
        self._until = 0.0

    async def start(self) -> None:
        self._until = 0.0

    async def stop(self) -> None:
        self.flush()

    async def queue_audio(self, wav_bytes: bytes, metadata: dict) -> None:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            seconds = w.getnframes() / w.getframerate()
        self._until = max(self._until, time.monotonic()) + seconds
        self._out({"type": "omni_audio", "data": base64.b64encode(wav_bytes).decode("ascii")})

    def flush(self) -> None:
        self._until = 0.0
        self._out({"type": "omni_flush"})

    @property
    def is_active(self) -> bool:
        return time.monotonic() < self._until


class ChatVoice(SettingsMixin, VoiceMixin):
    """One voice session on one chat."""

    def __init__(self, app: Any, bridge: Any, chat_id: str, agent_name: str,
                 send: Callable[[dict], Awaitable[Any]]):
        self.app = app
        self.bridge = bridge
        self.session, self.agent = chat_id, agent_name
        self.recorder: Any = None
        self._out: asyncio.Queue = asyncio.Queue()
        self._writer = asyncio.create_task(self._write_all(send))
        self._spawn = self._run_in_chat
        self._load_settings()
        self._voice_init()
        self.attach_omni_events(self._on_state)

    # ---------- what VoiceMixin asks its host for ----------
    async def _agent(self, name: str | None = None):
        return await self.bridge.agent(name or self.agent)

    def _omni_recorder(self):
        from toolboxv2.mods.isaa.base.audio_io.audio_recorder import WebRecorder
        self.recorder = WebRecorder()
        return self.recorder

    def _omni_player(self, stream: bool):
        return BrowserPlayer(self._out.put_nowait)

    async def _run_in_chat(self, agent: str, session: str, query: str, kind: str = "omni",
                           stream: Any = None, on_start: Any = None) -> str:
        """Engine.spawn for the browser: the job is a normal run of this chat, one after another."""
        run = uuid.uuid4().hex[:12]
        if on_start is not None:
            on_start(run)
        rs = await self.bridge.run_and_wait(self.session, self.agent, query, source="omni")
        if rs.status in ("error", "cancelled"):
            raise RuntimeError(rs.error or "stopped by the user")
        self.on_run_end({"run": run, "session": self.session, "agent": self.agent, "answer": rs.answer,
                         "status": {"max_iterations": "limit"}.get(rs.status, rs.status)})
        return rs.answer

    # ---------- to the browser ----------
    def _on_state(self, said: str = "", answered: str = "", **state) -> None:
        for role, text in (("user", said), ("assistant", answered)):
            if text:
                self._out.put_nowait({"type": "voice", "role": role, "text": text, "keep": True})
        self._out.put_nowait({"type": "omni", **state})

    async def _write_all(self, send: Callable[[dict], Awaitable[Any]]) -> None:
        """One writer keeps sound, transcript and state in order."""
        while (frame := await self._out.get()) is not None:
            try:
                if frame.pop("keep", False):
                    await self.bridge._emit(self.session, frame)  # part of the chat, also after a reload
                else:
                    await send(frame)
            except Exception:
                logger.exception("[voice] frame %s not delivered", frame.get("type"))

    # ---------- used by the WS handler ----------
    async def start(self, mode: str = "") -> None:
        if mode:
            if mode not in OMNI_CHOICES["omni_mode"]:
                raise ValueError(f"Unbekannter Modus: {mode}")
            if mode != self._omni_cfg("omni_mode"):
                await asyncio.to_thread(self.save_setting, "omni_mode", mode)
        await self._omni_toggle()

    async def feed(self, data: Any) -> None:
        if self.recorder is None or not isinstance(data, str) or len(data) > MAX_AUDIO_B64:
            return
        try:
            await self.recorder.feed(base64.b64decode(data, validate=True))
        except binascii.Error:
            logger.warning("[voice] audio frame is not base64")

    async def interrupt(self) -> None:
        if self._v_omni is not None:
            await self._v_omni.interrupt()

    async def close(self) -> None:
        """End the session (with handover into the chat) and the writer behind it."""
        try:
            await self._voice_close()
        finally:
            self._out.put_nowait(None)
            await self._writer


def modes(app: Any) -> dict:
    """What can be started here and what is missing for the rest."""
    host = SettingsMixin()
    host.app = app
    host._load_settings()
    cfg = host._settings
    from toolboxv2.mods.isaa.extras.icli2.voice import OMNI_DEFAULTS

    def missing(mode: str) -> str:
        if mode == "cloud" and not os.getenv("GEMINI_API_KEY"):
            return "GEMINI_API_KEY fehlt"
        if mode == "local" and not cfg.get("omni_local_model"):
            return "omni_local_model fehlt in den icli-Einstellungen"
        return ""

    return {"mode": cfg.get("omni_mode", OMNI_DEFAULTS["omni_mode"]),
            "modes": [{"id": m, "label": MODE_LABELS.get(m, m), "missing": missing(m)}
                      for m in OMNI_CHOICES["omni_mode"]]}
