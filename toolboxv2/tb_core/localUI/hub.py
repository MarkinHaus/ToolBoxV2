"""Overview of the running ToolBox: apps, services, incidents, focus and settings. Everything is read, nothing listed here."""
import hashlib
import json
import time
from pathlib import Path

from ..lang import LANGUAGES, T, language
from . import catalog as C
from . import commands, vault
from . import focus as F
from .problem import Problem

MODES = ("star", "quick", "system")


def _code():
    return {f.name: f.stat().st_mtime_ns for f in Path(__file__).parent.glob("*.py")}


_LOADED = _code()


def outdated():
    """The files were replaced while this process runs: the page is new, the server is not."""
    return _code() != _LOADED


# ---------------------------------------------------------------- apps and services

def _feature_files():
    return sorted((Path(__file__).resolve().parents[2] / "features").glob("*/feature.yaml"))


def apps(app, isaa=True):
    """Every app of feature.yaml plus whatever else is mounted, with its address and state."""
    from toolboxv2.utils.system.user_apps import _entries
    listed = app.list_mounted()
    mounted = {m["source"]: m["prefix"] for m in listed}
    titles = {m["source"]: m["title"] for m in listed if m["source"].startswith("own:")}
    out = []
    for f in _feature_files():
        installed = (f.parent / ".installed").exists()
        for a in _entries(f):
            path = "/" + ((a["mount"] or {}).get("prefix") or a["name"]).strip("/")
            source = f"app:{a['name']}"
            out.append({"name": a["name"], "title": a["label"], "desc": a["description"], "feature": a["feature"],
                        "path": path, "source": source, "running": source in mounted, "installed": installed,
                        "can_mount": bool(a["mount"]) and installed, "yaml": f.parent.name})
            mounted.pop(source, None)
    for source, prefix in mounted.items():
        out.append({"name": source.removeprefix("app:"), "title": titles.get(source) or source.removeprefix("app:"), "desc": "",
                    "feature": None, "path": "/" + str(prefix).strip("/"), "source": source, "running": True,
                    "installed": True, "can_mount": False, "yaml": None})
    return out if isaa else [a for a in out if a["feature"] != "isaa" and "isaa" not in a["name"].lower()]


def feature_yaml(name):
    f = next((f for f in _feature_files() if f.parent.name == name), None)
    if f is None:
        raise Problem(404, T("{0!r} gibt es nicht", name))
    return {"path": str(f), "text": f.read_text(encoding="utf-8")}


def services(isaa=True):
    from toolboxv2.utils.clis.service_manager import ServiceManager
    rows = [s for s in ServiceManager().get_all_status().values()]
    return rows if isaa else [s for s in rows if "isaa" not in (s["name"] + s["description"]).lower()]


# ---------------------------------------------------------------- incidents

def _newest_lines(path, size=200_000):
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        f.seek(max(0, end - size))
        lines = f.read().split(b"\n")
    return lines[1:] if end > size else lines


def errors(hours=24):
    """Logged errors of the last hours, equal ones counted together, newest first."""
    from toolboxv2.tb_logger import files, settings
    since, found = (time.time() - hours * 3600) * 1e6, {}
    for path in files.log_files(settings.load().logs_dir, "error")[-3:]:
        for line in _newest_lines(path):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("_timestamp", 0) < since:
                continue
            text = str(e.get("msg", "")).strip()
            key = hashlib.sha1(f"{e.get('logger')}|{text[:80]}".encode()).hexdigest()[:12]
            old = found.get(key)
            found[key] = {"id": key, "text": text.split("\n")[0][:300], "logger": e.get("logger"), "ts": e.get("ts"),
                          "detail": "\n".join(x for x in (text, e.get("exc")) if x)[:6000],
                          "count": (old["count"] if old else 0) + 1, "_t": e.get("_timestamp", 0)}
    return [{k: v for k, v in e.items() if k != "_t"} for e in sorted(found.values(), key=lambda e: -e["_t"])][:50]


def incidents(svc, rows=None):
    """What needs attention, each with the command that shows more."""
    out = [{"id": e["id"], "kind": "log", "text": e["text"], "detail": e["detail"], "ts": e["ts"], "count": e["count"],
            "source": e["logger"], "command": {"id": "logs show", "values": {"1.since": "24h"}}} for e in errors()]
    for s in rows if rows is not None else services(svc.isaa_on()):
        if s["auto_start"] and not s["running"]:
            out.append({"id": "svc-" + s["name"], "kind": "service", "text": T("Dienst {0} soll laufen, steht aber", s['name']),
                        "detail": s["description"], "ts": None, "count": 1, "source": "services",
                        "command": {"id": "services start", "values": {"1.name": s["name"]}}})
    latest = {}
    for r in svc.runs():
        latest.setdefault((r["kind"], r["name"]), r)
    for r in latest.values():
        if r["status"] == "error" and r["trigger"] in ("schedule", "after"):
            out.append({"id": r["id"], "kind": "run", "text": T("Ablauf {0} ist fehlgeschlagen", r['name']),
                        "detail": r["error"] or "", "ts": r["started"], "count": 1, "source": "flows", "command": None})
    return out if svc.isaa_on() else [i for i in out if "isaa" not in json.dumps(i).lower()]


def heartbeat(svc, port):
    from toolboxv2.mods.CloudM.LiveSync.share_store import load_shares
    from toolboxv2.utils.system.profile import onboarding_state
    rows = services(svc.isaa_on())
    shares = load_shares()
    return {"port": port, "profile": onboarding_state().get("profile"), "vault": str(vault.current() or "") or None,
            "services": {"running": [s["name"] for s in rows if s["running"]], "total": len(rows)},
            "scheduler": {"on": svc.schedule, "triggers": len([t for t in svc.store.triggers() if not t.get("paused")])},
            "livesync": {"shares": len(shares), "running": _livesync_running()}, "incidents": len(incidents(svc, rows))}


def _livesync_running():
    """The sync service is a process of its own; started elsewhere it is only visible in the process list."""
    import psutil
    for p in psutil.process_iter(["cmdline"]):
        line = " ".join(p.info["cmdline"] or [])
        if "LiveSync" in line and "--vault" in line:
            return True
    return False


# ---------------------------------------------------------------- compass

def roots(svc):
    """Notes of the user and, when isaa is on, what its agents share in /global."""
    root = vault.current()
    out = [(root.resolve(), "")] if root else []
    if svc.isaa_on():
        from toolboxv2 import get_app
        shared = Path(get_app("localUI.global").data_dir) / "Agents" / "VFS" / "global"
        if shared.is_dir():
            out.append((shared.resolve(), "/global/"))
    return out


def _public(card):
    return {k: card.get(k) for k in ("id", "text", "source", "line", "detail", "command")}


def compass(svc, mode, skip=()):
    """Exactly one card. skip: ids the person has already passed over in this round."""
    if mode not in MODES:
        raise Problem(400, T("{0!r} gibt es nicht", mode))
    focus = svc.store.focus()
    chosen, own, error = F.choose(svc, mode, F.Source(svc))
    cards = [c for c in chosen if c["id"] not in focus["dropped"]]
    rest = [c for c in cards if c["id"] not in skip]
    started = next((c for c in cards if c["id"] == focus["started"]), None)
    pick = (started if started and started["id"] not in skip else None) or (rest or cards or [None])[0]
    return {"mode": mode, "card": pick and {**_public(pick), "started": pick["id"] == focus["started"]},
            "left": len(rest), "total": len(cards), "round_over": bool(cards) and not rest,
            "vault": vault.current() is not None, "chooser": {"own": own, "error": error}}


def focus(svc, action, card_id):
    source = F.Source(svc)  # what the notes say first; only a card made by an own flow needs the flow again
    card = source.known(card_id) or next((c for m in MODES for c in F.choose(svc, m, source)[0] if c["id"] == card_id), None)
    if card is None:
        raise Problem(404, T("Diese Karte gibt es nicht mehr"))
    if action == "start":
        svc.store.set_focus(started=card_id)
        return {"ok": True}
    if action == "drop":
        svc.store.set_focus(drop=card_id)
        return {"ok": True}
    if action != "done":
        raise Problem(400, T("{0!r} gibt es nicht", action))
    note = vault.journal(f"✅ {card['text']} ({card['source']})")
    ticked = vault.tick(card) if card.get("file") else False
    svc.store.set_focus(drop=card_id)
    return {"ok": True, "note": note, "ticked": ticked}


# ---------------------------------------------------------------- settings

def person(session):
    """Who is asking. level as in the session: -1 is admin."""
    from toolboxv2.utils.system.profile import account_state
    known = bool(session and not session.anonymous and session.user_id)
    level = int(session.level) if known else 0
    return {"signed_in": known, "name": session.user_name if known else None, "level": level,
            "admin": known and level == -1, "account": account_state()}


def settings(svc, session):
    from toolboxv2.utils.system.profile import PROFILES, onboarding_state
    prefs, profile = svc.store.state()["settings"], onboarding_state().get("profile")
    root = vault.current()
    on = svc.isaa_on()
    return {"profile": profile, "profiles": [{"id": k, "title": t, "desc": T(d)} for k, (t, d) in PROFILES.items()],
            "language": language(), "languages": list(LANGUAGES.items()),
            "advanced": prefs["advanced"] == "on" or prefs["advanced"] == "auto" and profile not in (None, "local"),
            "prefs": {**prefs, "isaa": on},
            "isaa_off": "" if commands.isaa_feature() else
            T("Das Feature isaa ist abgeschaltet. Einschalten: tb manifest enable isaa"),
            "vault": str(root) if root else None, "places": vault.places(root) if root else [],
            "features": [{"name": n, **f} for n, f in sorted(commands.features().items()) if on or n != "isaa"],
            "tray": tray_settings(), "person": person(session)}


def tray_settings():
    from toolboxv2.tb_manifest import get_manifest

    from ..tray import autostart, why_not
    m = get_manifest(reload=True)
    return {"enabled": m.tray.enabled, "autostart": autostart.is_on(), "notifications": m.app.notifications, "reason": why_not()}


def set_tray(enabled=None, on=None, notifications=None):
    """enabled: the icon at all, on this machine. on: after the login of this person. notifications: its messages."""
    from toolboxv2.tb_manifest import ManifestError, set_values

    from .. import tray
    from ..tray import autostart, processes
    try:
        if enabled is not None:
            set_values({"tray.enabled": enabled})
            tray.ensure()                           # switched off, the icon closes itself
        if notifications is not None:
            set_values({"app.notifications": notifications})
        if on is not None:
            autostart.switch(bool(on))
    except (ManifestError, OSError, processes.ProcessError) as e:
        raise Problem(400, str(e)) from None
    return tray_settings()


def set_profile(name):
    from toolboxv2.utils.system.profile import apply_profile
    try:
        r = apply_profile(str(name or "-"))
    except ValueError:
        raise Problem(400, T("Profil {0!r} gibt es nicht", name)) from None
    if not r["ok"]:
        raise Problem(400, "; ".join(r["errors"]))
    return r["profile"]


def set_language(name):
    from toolboxv2.tb_manifest import ManifestError, set_values
    try:
        set_values({"app.language": name})          # the manifest knows the allowed ones
    except ManifestError as e:
        raise Problem(400, str(e)) from None
    return language()


def mods(isaa=True):
    cat = C.load() if isaa else C.hide_isaa(C.load())
    return [{"name": i["name"], "desc": i["desc"], "path": i["path"], "editable": i["editable"]}
            for i in cat["items"] if i["kind"] == "mod"]
