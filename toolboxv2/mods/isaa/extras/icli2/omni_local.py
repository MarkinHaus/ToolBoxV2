# -*- coding: utf-8 -*-
"""Omni ohne Cloud-Live-Modell, fuer die icli2:

  local     beliebiger OpenAI-kompatibler Server mit Audio-Eingang (llama.cpp, vLLM, ...): der vorhandene
            llama_lab LlamaOmniBackend, uebersetzt auf die OmniEvents von omni.py. Zugweise: die OmniSession
            ruft commit_input() am Ende jeder Aeusserung (VAD-Flanke).
  pipeline  schlanker Sprachagent: STT -> Blitz/Fast-Modell mit NUR den Omni-Tools -> TTS. Kein ReAct-Lauf,
            keine Agent-Tools: die Arbeit geht wie bei Omni ueber delegate in die Kind-Session.

Beide sind Backends im Sinne von omni.OmniBackend (start/send_audio/send_text/send_tool_result/events/stop)
und bekommen den kompletten Omni-System-Prompt. Dazu RmsVAD: abhaengigkeitsfreier Ersatz fuer Silero."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import wave
from array import array
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from toolboxv2.mods.isaa.base.audio_io.omni import OmniBackend, OmniEvent, pcm16_to_wav

logger = logging.getLogger("icli2.omni")
SR = 16000


class RmsVAD:
    """Energie-VAD mit der Schnittstelle, die OmniSession erwartet: is_speech(pcm) -> 0..1, reset()."""

    def __init__(self, threshold: float = 450.0):
        self.threshold = threshold

    def is_speech(self, pcm: bytes) -> float:
        if not pcm:
            return -1.0
        s = array("h")
        s.frombytes(pcm[: len(pcm) - len(pcm) % 2])
        if not len(s):
            return -1.0
        rms = math.sqrt(sum(x * x for x in s) / len(s))
        return min(1.0, rms / (2 * self.threshold))   # threshold -> 0.5 (= vad_threshold der OmniSession)

    def reset(self) -> None:
        pass


def wav_to_pcm(data: bytes) -> tuple[bytes, int]:
    """WAV -> (PCM16 mono, Abtastrate); kein WAV: unveraendert mit 24 kHz."""
    if data[:4] != b"RIFF":
        return data, 24000
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.readframes(w.getnframes()), w.getframerate()


# ───────────────────────── local: OpenAI-kompatibler Server ─────────────────────────
class LocalOmniAdapter(OmniBackend):
    """llama_lab.LlamaOmniBackend (eigene OmniEvent-Klasse) -> omni.OmniEvent."""

    needs_silence = False
    supports_restart = True

    def __init__(self, inner: Any):
        self.inner = inner

    @property
    def backend_name(self) -> str:
        return "LocalOmniAdapter"

    async def start(self, tools: Optional[list[dict]] = None) -> None:
        await self.inner.start(tools=tools)

    async def send_audio(self, pcm: bytes) -> None:
        await self.inner.send_audio(pcm)

    async def commit_input(self) -> None:
        await self.inner.commit_input()

    async def send_text(self, text: str) -> None:
        await self.inner.send_text(text)

    async def send_media(self, data: bytes, mime_type: str, *, as_turn: bool = False) -> None:
        await self.inner.send_media(data, mime_type, as_turn=as_turn)

    async def send_tool_result(self, call_id: str, result: str) -> None:
        await self.inner.send_tool_result(call_id, result)

    async def stop(self) -> None:
        await self.inner.stop()

    async def events(self) -> AsyncIterator[OmniEvent]:
        async for ev in self.inner.events():
            out = translate_llama_event(ev)
            if out is not None:
                yield out


def translate_llama_event(ev: Any) -> Optional[OmniEvent]:
    kind = str(getattr(getattr(ev, "type", None), "value", getattr(ev, "type", "")))
    if kind == "text":
        return OmniEvent.text_chunk(ev.data, source="output") if ev.data else None
    if kind == "audio" and ev.data:
        pcm, sr = wav_to_pcm(bytes(ev.data)) if "wav" in str(getattr(ev, "encoding", "")) \
            else (bytes(ev.data), SR)
        return OmniEvent.audio_chunk(pcm, sample_rate_out=sr)
    if kind == "tool_call":
        return OmniEvent.call(ev.name, ev.arguments or {}, call_id=ev.call_id)
    if kind == "turn_end":
        return OmniEvent.turn_end()
    if kind == "error":
        return OmniEvent.error(f"local: {ev.data}")
    return None


def make_local_backend(settings: dict, instruction: str) -> LocalOmniAdapter:
    from toolboxv2.mods.llama_lab.omni.backend import LlamaOmniBackend
    tts = str(settings.get("omni_tts_url") or "")
    inner = LlamaOmniBackend(str(settings.get("omni_local_url") or "http://localhost:8080/v1"),
                             str(settings.get("omni_local_model") or "local"), sample_rate=SR,
                             system=instruction, tts_base_url=tts, tts_model="tts",
                             tts_voice=str(settings.get("omni_voice") or "alloy"))
    return LocalOmniAdapter(inner)


# ───────────────────────── pipeline: STT -> schlankes Modell -> TTS ─────────────────────────
class PipelineVoiceBackend(OmniBackend):
    """Zugweise wie local, aber mit getrennten Bausteinen:
    stt(wav) -> str, llm(messages, tools) -> {"content", "tool_calls"}, tts(text) -> wav|None.
    Tool-Aufrufe gehen als TOOL_CALL an die OmniSession (deren ToolManager = nur Omni-Tools)."""

    needs_silence = False
    supports_restart = True

    def __init__(self, system: str, stt: Callable[[bytes], Awaitable[str]],
                 llm: Callable[[list, list], Awaitable[dict]],
                 tts: Optional[Callable[[str], Awaitable[Optional[bytes]]]] = None):
        self.system_instruction = system
        self._stt, self._llm, self._tts = stt, llm, tts
        self._tools: list = []
        self._messages: list = []
        self._buf = bytearray()
        self._q: asyncio.Queue = asyncio.Queue()
        self._waiting: dict[str, Optional[str]] = {}   # offene Tool-Aufrufe dieses Zugs
        self._task: Optional[asyncio.Task] = None

    @property
    def backend_name(self) -> str:
        return "PipelineVoiceBackend"

    async def start(self, tools: Optional[list[dict]] = None) -> None:
        self._tools = list(tools or [])
        self._messages = [{"role": "system", "content": self.system_instruction}]

    async def send_audio(self, pcm: bytes) -> None:
        self._buf += pcm

    async def commit_input(self) -> None:
        audio, self._buf = bytes(self._buf), bytearray()
        if len(audio) < SR // 5:                     # < 0.1 s: Klick, kein Satz
            return
        self._spawn(self._turn_from_audio(audio))

    async def send_text(self, text: str) -> None:
        self._spawn(self._turn([{"role": "user", "content": text}]))

    async def send_tool_result(self, call_id: str, result: str) -> None:
        if call_id not in self._waiting:
            return
        self._waiting[call_id] = result
        if all(v is not None for v in self._waiting.values()):
            msgs = [{"role": "tool", "tool_call_id": cid, "content": res} for cid, res in self._waiting.items()]
            self._waiting = {}
            self._spawn(self._turn(msgs))

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        await self._q.put(None)

    async def events(self) -> AsyncIterator[OmniEvent]:
        while True:
            ev = await self._q.get()
            if ev is None:
                return
            yield ev

    def _spawn(self, coro) -> None:
        self._task = asyncio.ensure_future(coro)

    async def _turn_from_audio(self, audio: bytes) -> None:
        try:
            text = (await self._stt(pcm16_to_wav(audio, SR)) or "").strip()
        except Exception as e:  # noqa: BLE001
            await self._q.put(OmniEvent.error(f"pipeline stt: {e}"))
            return
        if not text:
            return
        await self._q.put(OmniEvent.text_chunk(text, source="input"))
        await self._turn([{"role": "user", "content": text}])

    async def _turn(self, new: list) -> None:
        self._messages += new
        try:
            msg = await self._llm(self._messages, self._tools)
        except Exception as e:  # noqa: BLE001
            await self._q.put(OmniEvent.error(f"pipeline llm: {e}"))
            return
        calls = list(msg.get("tool_calls") or [])
        content = str(msg.get("content") or "")
        if calls:
            self._messages.append({"role": "assistant", "content": content or None, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
                for c in calls]})
            self._waiting = {c["id"]: None for c in calls}
            for c in calls:
                await self._q.put(OmniEvent.call(c["name"], c.get("arguments") or {}, call_id=c["id"]))
            return                                       # weiter mit send_tool_result
        self._messages.append({"role": "assistant", "content": content})
        if content:
            await self._q.put(OmniEvent.text_chunk(content, source="output"))
            if self._tts is not None:
                try:
                    wav = await self._tts(content)
                    if wav:
                        pcm, sr = wav_to_pcm(wav)
                        await self._q.put(OmniEvent.audio_chunk(pcm, sample_rate_out=sr))
                except Exception as e:  # noqa: BLE001 - Sprache ist best effort, Text steht
                    logger.warning("pipeline tts: %s", e)
        await self._q.put(OmniEvent.turn_end())


def _language_code(lang: str) -> Optional[str]:
    lang = (lang or "").strip().lower()
    names = {"deutsch": "de", "german": "de", "englisch": "en", "english": "en"}
    if lang in ("", "auto"):
        return None
    return names.get(lang, lang if len(lang) == 2 else None)


def _parse_message(msg: Any) -> dict:
    """LLM-Antwort (litellm-Message, dict oder str) -> {"content", "tool_calls": [{id, name, arguments}]}."""
    if isinstance(msg, str):
        return {"content": msg, "tool_calls": []}
    get = (lambda k: msg.get(k)) if isinstance(msg, dict) else (lambda k: getattr(msg, k, None))
    calls = []
    for i, tc in enumerate(get("tool_calls") or []):
        fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
        raw = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "")
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except json.JSONDecodeError:
            args = {"_raw": raw}
        cid = (tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", "")) or f"call_{i}"
        calls.append({"id": cid, "name": name, "arguments": args})
    return {"content": get("content") or "", "tool_calls": calls}


def make_pipeline_backend(agent: Any, settings: dict, instruction: str,
                          tts_config: Optional[tuple] = None) -> PipelineVoiceBackend:
    """Sprachagent mit Blitz-Modell (BLITZMODEL), sonst dem Fast-Modell des Agenten - ohne dessen Tools."""
    lang = _language_code(str(settings.get("omni_language") or "auto"))

    async def stt(wav: bytes) -> str:
        from toolboxv2.mods.isaa.base.audio_io.Stt import STTConfig, transcribe
        res = await asyncio.to_thread(transcribe, wav, STTConfig(language=lang))
        return getattr(res, "text", "") or ""

    async def llm(messages: list, tools: list) -> dict:
        last: Exception | None = None
        for model in dict.fromkeys([os.getenv("BLITZMODEL") or None, None]):
            try:
                kw = {"model": model} if model else {}
                msg = await agent.a_run_llm_completion(
                    messages=messages, tools=tools or None, model_preference="fast", with_context=False,
                    stream=False, get_response_message=True, do_tool_execution=False,
                    task_id="omni_pipeline", **kw)
                return _parse_message(msg)
            except Exception as e:  # noqa: BLE001 - naechstes Modell
                last = e
        raise RuntimeError(f"no model answered: {last}")

    tts_url = str(settings.get("omni_tts_url") or "")
    voice = str(settings.get("omni_voice") or "")

    async def tts(text: str) -> Optional[bytes]:
        if tts_url:                                      # OpenAI-kompatibel (/audio/speech)
            import httpx
            async with httpx.AsyncClient(timeout=60.0) as http:
                r = await http.post(f"{tts_url.rstrip('/')}/audio/speech", json={
                    "model": "tts", "input": text, "voice": voice or "alloy", "response_format": "wav"})
                return r.content if r.status_code < 400 else None
        from toolboxv2.mods.isaa.base.audio_io.Tts import TTSBackend, TTSConfig, synthesize
        provider, tvoice = tts_config or ("groq_tts", "autumn")
        cfg = TTSConfig(backend=TTSBackend(provider), voice=tvoice, language=lang or "de")
        res = await asyncio.to_thread(synthesize, text, cfg)
        return getattr(res, "audio", None)

    return PipelineVoiceBackend(instruction, stt, llm, tts)
