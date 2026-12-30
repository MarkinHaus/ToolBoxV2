"""
ISAA UI — FastTB application.

Single-user, single port. Reuses ToolBoxV2 ISAA module + FastTB infrastructure.

Launch:
    python -m toolboxv2.mods.isaa.ui.app
    # or via tb CLI:
    tb -m isaa launchUI --port 8765
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

from toolboxv2.tb_web import FastTB
from toolboxv2.tb_web.uploads import get_upload_manager

from .chat_store import ChatStore
from .stream_bridge import StreamBridge, BridgeBroadcaster, _load_agent_templates
from .routes import chats as chats_routes
from .routes import vfs as vfs_routes
from .routes import agents as agents_routes
from .routes import skills as skills_routes
from .routes import running as running_routes
from .routes import runs as runs_routes
from .routes import tools as tools_routes
from .routes import jobs as jobs_routes
from .routes import live as live_routes
from .routes import settings as settings_routes

logger = logging.getLogger("isaa.ui")

# ============================================================================
# Greeting (lightweight stand-in; uses isaa.extras.isaa_branding if available)
# ============================================================================

def _greeting(lang: str = "de") -> dict:
    try:
        from toolboxv2.mods.isaa.extras.isaa_branding import get_greeting  # type: ignore
        g = get_greeting(lang=lang)
        if isinstance(g, dict):
            return g
        if isinstance(g, str):
            return {"greeting": g, "time_interval": ""}
    except Exception:
        pass
    import time
    h = int(time.strftime("%H"))
    if h < 5:
        slot, msg_de, msg_en = "night", "Nacht", "Late night"
    elif h < 11:
        slot, msg_de, msg_en = "morning", "Guten Morgen", "Good morning"
    elif h < 14:
        slot, msg_de, msg_en = "noon", "Guten Tag", "Good day"
    elif h < 18:
        slot, msg_de, msg_en = "afternoon", "Schönen Nachmittag", "Good afternoon"
    elif h < 23:
        slot, msg_de, msg_en = "evening", "Guten Abend", "Good evening"
    else:
        slot, msg_de, msg_en = "night", "Späte Stunde", "Late night"
    return {"greeting": msg_de if lang == "de" else msg_en, "time_interval": slot}


# ============================================================================
# WS handler — fixed path /ws/chat
# ============================================================================

class ChatWSHandler:
    """One handler instance, dispatches per chat_id from hello frame."""

    def __init__(self):
        self.bridge: StreamBridge | None = None
        self.store: ChatStore | None = None
        # conn_id -> chat_id
        self._connections: dict[str, str] = {}
        # chat_id -> set of conn_ids
        self._channels: dict[str, set[str]] = {}
        # conn_id -> WebSocketContext (set on connect)
        self._contexts: dict[str, Any] = {}
        # conn_id -> voice session of this connection
        self._voices: dict[str, Any] = {}
        self._tasks: set[asyncio.Task] = set()
        self.tb_app: Any = None

    def attach(self, bridge: StreamBridge, store: ChatStore, tb_app: Any = None) -> None:
        self.bridge = bridge
        self.store = store
        self.tb_app = tb_app

    def _later(self, coro) -> None:
        """Run a slow step beside the message loop, which handles one message at a time."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def on_connect(self, ctx) -> None:
        self._contexts[ctx.conn_id] = ctx
        logger.info("[ws] connect %s", ctx.conn_id)
        self._later(self._start_jobs())

    async def _start_jobs(self) -> None:
        """Jobs run on the loop of the chats, because both use the same agents. Isaa itself is loaded
        without a running loop here, so nothing else has started them."""
        scheduler = getattr(getattr(self.bridge, "isaa", None), "job_scheduler", None)
        if scheduler is None or scheduler._running:
            return
        await scheduler.start()
        if self.bridge.isaa.config.get("catchup_missed_jobs", True):
            await scheduler.fire_missed_jobs()

    async def on_disconnect(self, ctx) -> None:
        cid = self._connections.pop(ctx.conn_id, None)
        if cid:
            self._leave(ctx.conn_id, cid)
        self._contexts.pop(ctx.conn_id, None)
        if ctx.conn_id in self._voices:
            self._later(self._voice_end(ctx.conn_id))
        logger.info("[ws] disconnect %s (chat=%s)", ctx.conn_id, cid)

    def _leave(self, conn_id: str, chat_id: str) -> None:
        conns = self._channels.get(chat_id)
        if conns is not None:
            conns.discard(conn_id)
            if not conns:
                del self._channels[chat_id]

    async def _voice_begin(self, ctx, chat_id: str, mode: str) -> None:
        from .voice import ChatVoice
        meta = self.store.get_meta(chat_id)
        voice = None
        try:
            voice = ChatVoice(self.tb_app, self.bridge, chat_id, (meta.agent if meta else "") or "self", ctx.send)
            self._voices[ctx.conn_id] = voice
            await voice.start(mode)
            if ctx.conn_id not in self._contexts:  # the page was closed while it started
                await self._voice_end(ctx.conn_id)
        except Exception as e:
            logger.exception("[voice] start failed")
            self._voices.pop(ctx.conn_id, None)
            if voice is not None:
                await voice.close()
            await ctx.send({"type": "omni", "active": False, "phase": "aus", "error": str(e) or type(e).__name__})

    async def _voice_end(self, conn_id: str) -> None:
        voice = self._voices.pop(conn_id, None)
        if voice is not None:
            await voice.close()

    async def _voice_op(self, op: str, payload: dict, ctx, chat_id: str) -> None:
        voice = self._voices.get(ctx.conn_id)
        if op == "omni_audio":
            if voice is not None:
                await voice.feed(payload.get("data"))
        elif op == "omni_start":
            if voice is None:
                self._voices[ctx.conn_id] = None  # reserved: a double click starts one session
                self._later(self._voice_begin(ctx, chat_id, str(payload.get("mode") or "")))
        elif voice is None:
            return
        elif op == "omni_stop":
            self._later(self._voice_end(ctx.conn_id))
        elif op == "omni_interrupt":
            self._later(voice.interrupt())

    async def on_message(self, payload, ctx) -> None:
        op = payload.get("op", "")
        if op == "hello":
            chat_id = payload.get("chat_id", "")
            last_seq = int(payload.get("last_seq", 0))
            if not chat_id or not self.store or not self.store.exists(chat_id):
                await ctx.send({"type": "error", "error": "unknown chat_id"})
                return
            before = self._connections.get(ctx.conn_id)
            if before:
                self._leave(ctx.conn_id, before)  # one connection shows one chat
            self._connections[ctx.conn_id] = chat_id
            # Replay first, subscribe after: a live frame sent in between would arrive
            # twice or out of order. There is no await between the last read and subscribing.
            while frames := list(self.store.replay(chat_id, after_seq=last_seq)):
                for frame in frames:
                    await ctx.send(frame)
                last_seq = int(frames[-1]["seq"])
            if self._connections.get(ctx.conn_id) != chat_id:
                return
            self._channels.setdefault(chat_id, set()).add(ctx.conn_id)
            # Widgets of this chat may need templates the agent defined in another one.
            meta = self.store.get_meta(chat_id)
            for template in _load_agent_templates(self.store, meta.agent) if meta else ():
                await ctx.send(template)
            await ctx.send({
                "type": "resync_done",
                "is_running": self.bridge.is_running(chat_id) if self.bridge else False,
                "run_id": self.bridge.get_run_id(chat_id) if self.bridge else None,
            })
            return

        chat_id = self._connections.get(ctx.conn_id)
        if not chat_id:
            await ctx.send({"type": "error", "error": "send hello first"})
            return

        if op in ("send", "steer"):
            text = (payload.get("text") or "").strip()
            atts = payload.get("attachments") or []
            if (text or atts) and self.bridge:
                await self._say(ctx, chat_id, text, atts)

        elif op == "resume":
            if self.bridge:
                await self.bridge.resume(chat_id)

        elif op == "pause":
            if self.bridge:
                await self.bridge.pause(chat_id)

        elif op == "cancel":
            if self.bridge:
                await self.bridge.cancel(chat_id)

        elif op == "ping":
            await ctx.send({"type": "pong"})

        elif op.startswith("omni_"):
            await self._voice_op(op, payload, ctx, chat_id)

        elif op == "rollback":
            step_id = payload.get("step_id")
            if not step_id or not self.store:
                return
            if self.bridge:
                self._later(self.bridge.rollback(chat_id, step_id))

        elif op == "widget_action":
            # Widget emitted an action back to us. Three sub-actions:
            #   - "set_var": persist + broadcast (no agent involvement needed)
            #   - others: persist as event frame
            #   - "submit" of a form also comes with its answers as `text`: a message of the user
            widget_id = payload.get("widget_id", "")
            action = payload.get("action", "")
            data = payload.get("payload", {})
            if action == "set_var":
                scope = (data or {}).get("scope", "agent")
                key = (data or {}).get("key", "")
                value = (data or {}).get("value")
                if not key:
                    return
                scope_key = "vars_" + ("agent" if scope == "agent" else "global")
                meta = self.store.get_meta(chat_id) if self.store else None
                if meta:
                    current = dict(meta.ui.get(scope_key, {}))
                    current[key] = value
                    self.store.update_meta(chat_id, ui={scope_key: current})
                await self.broadcast(chat_id, {
                    "type": "var_set", "scope": scope, "key": key, "value": value,
                })
            else:
                # An event frame, so a replay knows it too.
                frame = {
                    "type": "widget_event",
                    "widget_id": widget_id,
                    "action": action,
                    "payload": data,
                }
                if self.store:
                    self.store.append(chat_id, frame)
                await self.broadcast(chat_id, frame)
                text = str(payload.get("text") or "").strip()
                if action == "submit" and text and self.bridge:
                    await self._say(ctx, chat_id, text, [])

    async def _say(self, ctx, chat_id: str, text: str, atts: list[dict]) -> None:
        """A message of the user: a hint while the agent runs, else the start of a run."""
        if self.bridge.is_running(chat_id):
            hint = text + "".join(f"\n\n[Attached: {a['vfs_path']}]" for a in atts if a.get("vfs_path"))
            if await self.bridge.steer(chat_id, hint):
                return
        meta = self.store.get_meta(chat_id) if self.store else None
        agent = (meta.agent if meta else "") or "self"
        if not await self.bridge.start(chat_id, agent, text, atts):
            await ctx.send({"type": "warning", "message": "already running"})
            return
        # Auto-title from first user message if empty
        if meta and (not meta.title or meta.title == "New Chat"):
            self.store.update_meta(chat_id, title=text[:40])

    async def broadcast(self, chat_id: str, frame: dict) -> None:
        """Send a frame to every WS connection subscribed to this chat."""
        conn_ids = list(self._channels.get(chat_id, set()))
        for cid in conn_ids:
            ctx = self._contexts.get(cid)
            if ctx is None:
                continue
            try:
                await ctx.send(frame)
            except Exception:
                logger.exception("[ws] send to %s failed", cid)


# ============================================================================
# App factory
# ============================================================================

def build_app(tb_app=None) -> FastTB:
    """Build and return the FastTB app, wired to a running ToolBoxV2 instance."""
    from toolboxv2 import get_app
    tb_app = tb_app or get_app(from_="isaa_ui")

    # Get ISAA module (sync get_mod; agents themselves are loaded async on demand).
    isaa = tb_app.get_mod("isaa")
    if isaa is None:
        raise RuntimeError("ISAA module not available. Load it before launching the UI.")

    # Storage paths
    ui_root = Path(str(tb_app.data_dir)) / "isaa_ui" / "chats"
    store = ChatStore(ui_root)
    uploads = get_upload_manager(tb_app)

    # WS handler (need it now so bridge can broadcast through it)
    ws_handler = ChatWSHandler()

    async def _broadcast(chat_id: str, frame: dict) -> None:
        await ws_handler.broadcast(chat_id, frame)

    bridge = StreamBridge(isaa, store, BridgeBroadcaster(send=_broadcast))
    ws_handler.attach(bridge, store, tb_app)

    app = FastTB(title="ISAA UI", app_instance=tb_app)
    app.inject_style = False
    # Static mount: relative to this file
    static_dir = Path(__file__).parent / "static"
    app.mount_static("/static", str(static_dir))
    from toolboxv2.tb_core.localUI.app import STATIC as local_ui_static
    app.mount_static("/plex", str(local_ui_static))     # IBM Plex for the widgets (widget.css)

    ctx = {
        "isaa": isaa,
        "store": store,
        "bridge": bridge,
        "uploads": uploads,
    }

    # Routes
    chats_routes.register(app, ctx)
    vfs_routes.register(app, ctx)
    agents_routes.register(app, ctx)
    skills_routes.register(app, ctx)
    running_routes.register(app, ctx)
    runs_routes.register(app, ctx)
    tools_routes.register(app, ctx)
    jobs_routes.register(app, ctx)
    settings_routes.register(app, ctx)
    live_routes.register(app, ctx)

    @app.get("/api/omni")
    async def omni_modes():
        from .voice import modes
        return modes(tb_app)

    # Welcome (greeting + agent list)
    @app.get("/api/welcome")
    async def welcome(request):
        qp = request.query_params
        lang = qp.get("lang", "de")
        if isinstance(lang, list):
            lang = lang[0] if lang else "de"
        g = _greeting(lang=lang)
        names = isaa.config.get("agents-name-list", []) or []
        return {
            "greeting": g.get("greeting", ""),
            "time_interval": g.get("time_interval", ""),
            "agents": names,
            "default_agent": names[0] if names else "self",
        }

    # Index
    @app.get("/")
    async def index():
        from toolboxv2.tb_core.lang import language
        idx = static_dir / "index.html"
        return idx.read_text(encoding="utf-8").replace('lang="de"', f'lang="{language()}"', 1)

    # WebSocket
    @app.websocket("/ws/chat")
    class _WS:
        async def on_connect(self, conn_id, session, ctx=None, **kw):
            # Accept either signature; build a WebSocketContext-like accessor.
            wctx = _resolve_ctx(conn_id, session, ctx, **kw)
            await ws_handler.on_connect(wctx)

        async def on_message(self, payload, conn_id, session, request=None, ctx=None, **kw):
            wctx = _resolve_ctx(conn_id, session, ctx, **kw)
            await ws_handler.on_message(payload, wctx)

        async def on_disconnect(self, conn_id, session, ctx=None, **kw):
            wctx = _resolve_ctx(conn_id, session, ctx, **kw)
            await ws_handler.on_disconnect(wctx)

    return app


def _resolve_ctx(conn_id, session, ctx, **kw):
    """Build a context object that exposes `conn_id` and an async `send(frame)`.

    The ToolBoxV2 WS infrastructure passes the WebSocketContext-equivalent
    differently depending on entry point. We need at minimum: conn_id + send.

    Resolution order:
      1. explicit `ctx` kwarg with .send → use directly
      2. `session` if it has .send → it IS the context (FastTB WebSocketContext shape)
      3. fallback: build a wrapper that calls app.ws_send(conn_id, ...)
    """
    if ctx is not None and hasattr(ctx, "send"):
        return ctx
    if session is not None and hasattr(session, "send") and hasattr(session, "conn_id"):
        return session
    # Build minimal fallback using ws_send via app
    from toolboxv2 import get_app
    app = get_app()

    class _MinCtx:
        def __init__(self, cid):
            self.conn_id = cid
        async def send(self, data: dict):
            if hasattr(app, "ws_send"):
                return await app.ws_send(self.conn_id, data)
            return False

    return _MinCtx(conn_id)


# ============================================================================
# Launcher
# ============================================================================

_APP: FastTB | None = None


def __getattr__(name: str):
    """Lazy module-level `app` (PEP 562) so a One-Port-Collective owner can
    mount this UI via reload_from_src(module, "app"). Built on first access."""
    global _APP
    if name == "app":
        if _APP is None:
            _APP = build_app()
        return _APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    from toolboxv2.tb_core.localUI import own_apps
    app = build_app()
    own_apps.attach(app)
    app.serve(host=host, port=port)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.getenv("ISAA_UI_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("ISAA_UI_PORT", "8765")))
    args = p.parse_args()
    main(host=args.host, port=args.port)
