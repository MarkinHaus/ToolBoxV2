# -*- coding: utf-8 -*-
"""icli2 Omni ohne Cloud: RmsVAD, Pipeline-Sprachagent (STT -> Modell mit Omni-Tools -> TTS) und local-Adapter
gegen einen Ersatz-Server mit OpenAI-kompatiblem /chat/completions (SSE) - jeweils mit der echten OmniSession
(Zug endet an der VAD-Flanke -> commit_input)."""
import asyncio
import json
import math
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from toolboxv2.mods.isaa.base.audio_io.omni import OmniSession, pcm16_to_wav
from toolboxv2.mods.isaa.extras.icli2.omni_local import (
    PipelineVoiceBackend, RmsVAD, _parse_message, make_local_backend, wav_to_pcm)


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return cond()


def tone(ms=40, amp=8000):
    n = 16 * ms
    return struct.pack(f"<{n}h", *(int(amp * math.sin(i / 3)) for i in range(n)))


def silence(ms=40):
    return b"\x00\x00" * 16 * ms


class Recorder:
    """Mikro-Ersatz: spielt die Frames ab und bleibt dann offen."""

    def __init__(self, frames):
        self._frames = frames

    async def start(self):
        pass

    async def stop(self):
        pass

    async def frames(self):
        for f in self._frames:
            await asyncio.sleep(0.005)
            yield f
        while True:
            await asyncio.sleep(1)


class Tools:
    def __init__(self):
        self.calls = []

    def get_function(self, name):
        return object() if name == "delegate" else None

    async def execute(self, name, **kw):
        self.calls.append((name, kw))
        return {"job_id": "j1", "status": "started"}


def test_rms_vad():
    v = RmsVAD()
    assert v.is_speech(silence()) == 0.0 and v.is_speech(tone()) >= 0.5 and v.is_speech(b"") == -1.0


def test_wav_roundtrip_and_parse_message():
    pcm = tone(20)
    assert wav_to_pcm(pcm16_to_wav(pcm, 16000)) == (pcm, 16000)

    class Fn:
        name, arguments = "delegate", '{"brief": "x"}'

    class TC:
        id, function = "c1", Fn()

    class Msg:
        content, tool_calls = "", [TC()]
    assert _parse_message(Msg()) == {"content": "", "tool_calls": [
        {"id": "c1", "name": "delegate", "arguments": {"brief": "x"}}]}
    assert _parse_message("hi") == {"content": "hi", "tool_calls": []}


def test_pipeline_turn_with_tool_call_through_omni_session():
    """Sprache -> VAD-Ende -> commit_input -> STT -> Modell ruft delegate -> Tool-Ergebnis -> Antwort + TTS."""
    async def go():
        seen = {"stt": 0, "llm": [], "tts": []}

        async def stt(wav):
            seen["stt"] += 1
            assert wav[:4] == b"RIFF"
            return "Bau mir X"

        async def llm(messages, tools):
            seen["llm"].append([m["role"] for m in messages])
            if messages[-1]["role"] == "user":
                return {"content": "", "tool_calls": [{"id": "c1", "name": "delegate",
                                                       "arguments": {"brief": "GOAL: X"}}]}
            return {"content": "Läuft.", "tool_calls": []}

        async def tts(text):
            seen["tts"].append(text)
            return pcm16_to_wav(silence(20), 22050)

        be = PipelineVoiceBackend("SYS", stt, llm, tts)
        tools = Tools()
        texts = []
        frames = [tone()] * 10 + [silence()] * 20
        sess = OmniSession(be, recorder=Recorder(frames), tools=tools, vad=RmsVAD(), vad_hangover_frames=3,
                           on_text=texts.append, on_phase=lambda *a: None, buffer_audio=True)
        await sess.start(tool_specs=[{"type": "function", "function": {"name": "delegate"}}])
        assert await _until(lambda: seen["tts"])
        await _until(lambda: sess.turns >= 1)
        await sess.stop()
        return seen, tools, texts, sess, be
    seen, tools, texts, sess, be = run(go())
    assert seen["stt"] == 1
    assert tools.calls == [("delegate", {"brief": "GOAL: X"})]
    assert seen["llm"] == [["system", "user"], ["system", "user", "assistant", "tool"]]
    assert seen["tts"] == ["Läuft."] and "Bau mir X" in texts and "Läuft." in texts
    assert be._messages[0] == {"role": "system", "content": "SYS"} and sess.turns >= 1


# ───────────── local: Ersatz-Server mit OpenAI-kompatiblem Streaming ─────────────
class _Handler(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.requests.append(body)
        last = body["messages"][-1]
        if last["role"] == "user":                        # erst ein Tool-Aufruf
            call1 = {"index": 0, "id": "c1", "function": {"name": "delegate", "arguments": '{"brief":'}}
            call2 = {"index": 0, "function": {"arguments": ' "GOAL: X"}'}}
            deltas = [{"tool_calls": [call1]}, {"tool_calls": [call2]}]
        else:                                             # nach dem Tool-Ergebnis: Antwort
            deltas = [{"content": "Ich "}, {"content": "bin dran."}]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for d in deltas:
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def test_local_adapter_against_openai_compatible_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    _Handler.requests.clear()

    async def go():
        be = make_local_backend({"omni_local_url": url, "omni_local_model": "m", "omni_voice": ""}, "SYS-PROMPT")
        tools = Tools()
        texts = []
        frames = [tone()] * 10 + [silence()] * 20
        sess = OmniSession(be, recorder=Recorder(frames), tools=tools, vad=RmsVAD(), vad_hangover_frames=3,
                           on_text=texts.append, on_phase=lambda *a: None)
        await sess.start(tool_specs=[{"type": "function", "function": {"name": "delegate", "parameters": {}}}])
        assert await _until(lambda: sess.turns >= 1)
        await sess.stop()
        return tools, texts
    try:
        tools, texts = run(go())
    finally:
        srv.shutdown()
    first, second = _Handler.requests
    assert first["model"] == "m" and first["messages"][0] == {"role": "system", "content": "SYS-PROMPT"}
    audio = first["messages"][-1]["content"][0]
    assert audio["type"] == "input_audio" and audio["input_audio"]["format"] == "wav"   # ganze Aeusserung
    assert first["tools"][0]["function"]["name"] == "delegate"
    assert tools.calls == [("delegate", {"brief": "GOAL: X"})]
    assert second["messages"][-1]["role"] == "tool" and second["messages"][-1]["tool_call_id"] == "c1"
    assert "".join(texts) == "Ich bin dran."
