"""`tb logs ...` (specs.md §10, P14). main(argv) gets the arguments after `logs`."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from typing import List, Optional

from .record import CATEGORIES

_DURATION = re.compile(r"^(\d+)([smhd])$")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tb logs", description="ToolBoxV2 logs (tb_logger)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="files, sent/pending bytes and errors per category")
    t = sub.add_parser("tail", help="last lines")
    t.add_argument("cat", nargs="?", choices=CATEGORIES)
    t.add_argument("-n", type=int, default=20)
    s = sub.add_parser("show", help="entries since a time")
    s.add_argument("cat", nargs="?", choices=CATEGORIES)
    s.add_argument("--since", default="1h", help="1h, 30m, 2d or an ISO date/time (UTC)")
    s.add_argument("--json", action="store_true", help="raw JSON lines")
    sw = sub.add_parser("send", help="switch sending of a category on or off")
    sw.add_argument("state", choices=("on", "off"))
    sw.add_argument("cat")
    sub.add_parser("flush", help="write everything and send what is pending (max 30 s)")
    sub.add_parser("cleanup", help="apply observability.cleanup now")
    sv = sub.add_parser("server", help="local OpenObserve in Docker")
    sv.add_argument("action", choices=("up", "down", "status"))
    c = sub.add_parser("connect", help="connect a remote OpenObserve (creates an ingest token)")
    c.add_argument("endpoint")
    c.add_argument("--org", default="default")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:              # --help (0) or a usage error (2): an exit code
        return int(e.code or 0)
    try:
        return _COMMANDS[args.cmd](args)
    except _UserError as e:
        print(f"tb logs: {e}", file=sys.stderr)
        return 2


class _UserError(Exception):
    pass


def _settings():
    from . import settings
    return settings.load()


def _status(args) -> int:
    import toolboxv2.tb_logger as tbl
    st = tbl.status()
    print(f"{'cat':<7} {'send':<4} {'size':>10} {'sent':>10} {'pending':>10} {'fail':>4}  file / last error")
    for cat in CATEGORIES:
        r = st[cat]
        print(f"{cat:<7} {'on' if r['send'] else 'off':<4} {r['size']:>10} {r['sent']:>10} "
              f"{r['pending']:>10} {r['failures']:>4}  {r['file'] or '-'}")
        if r["last_error"]:
            print(f"{'':<50}{r['last_error']}")
    return 0


def _entries(cat):
    from . import files
    s = _settings()
    out = []
    for p in files.log_files(s.logs_dir, cat):
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    out.append({"_timestamp": 0, "ts": "?", "level": "?", "cat": "?",
                                "logger": "?", "msg": line})
    out.sort(key=lambda e: e.get("_timestamp", 0))
    return out


def _fmt(e: dict) -> str:
    line = f"{e.get('ts', '')} {e.get('level', ''):<8} {e.get('cat', ''):<6} " \
           f"{e.get('logger', '')}: {e.get('msg', '')}"
    if e.get("exc"):
        line += "\n" + e["exc"]
    return line


def _tail(args) -> int:
    for e in _entries(args.cat)[-max(args.n, 0):] if args.n else []:
        print(_fmt(e))
    return 0


def _since(value: str) -> int:
    m = _DURATION.match(value.strip())
    now = _dt.datetime.now(_dt.timezone.utc)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}[unit]
        t = now - _dt.timedelta(**{delta: n})
    else:
        try:
            t = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise _UserError(f"--since: use 1h/30m/2d or an ISO date, not {value!r}") from None
        if t.tzinfo is None:
            t = t.replace(tzinfo=_dt.timezone.utc)
    return int(t.timestamp() * 1_000_000)


def _show(args) -> int:
    since = _since(args.since)
    for e in _entries(args.cat):
        if e.get("_timestamp", 0) >= since:
            print(json.dumps(e, ensure_ascii=False) if args.json else _fmt(e))
    return 0


def _send(args) -> int:
    if args.cat not in CATEGORIES:
        raise _UserError(f"unknown category {args.cat!r}; one of {', '.join(CATEGORIES)}")
    from toolboxv2 import tb_manifest as tm
    m = tm.get_manifest(reload=True)
    setattr(m.observability.send, args.cat, args.state == "on")
    path = tm.save_manifest(m)
    print(f"sending {args.cat}: {args.state} ({path}); applies from the next start")
    if args.state == "on" and not m.observability.ingest.endpoint:
        print("note: observability.ingest.endpoint is empty, nothing is sent "
              "(tb logs server up / tb logs connect)")
    return 0


def _flush(args) -> int:
    import toolboxv2.tb_logger as tbl
    tbl.start()
    ok = tbl.flush(timeout=30.0)
    tbl.shutdown(timeout=1.0)
    print("everything sent" if ok else "still pending, see `tb logs status`")
    return 0 if ok else 1


def _cleanup(args) -> int:
    from . import files
    s = _settings()
    deleted = files.cleanup(s.logs_dir, max_age_days=s.max_age_days, max_size_mb=s.max_size_mb,
                            keep_audit=s.keep_audit,
                            sending=[c for c in CATEGORIES if s.sending(c)])
    for p in deleted:
        print(f"deleted {p}")
    print(f"{len(deleted)} file(s) deleted")
    return 0


def _server(args) -> int:
    from . import openobserve as o2
    try:
        if args.action == "up":
            r = o2.server_up()
            print(f"OpenObserve running at {r['endpoint']} (container {o2.CONTAINER}); "
                  f"ingest token in .env")
        elif args.action == "down":
            o2.server_down()
            print(f"container {o2.CONTAINER} stopped and removed; data kept")
        else:
            r = o2.server_status()
            print(f"running: {r['running']}  healthy: {r['healthy']}")
    except o2.ServerSetupError as e:
        raise _UserError(str(e)) from e
    return 0


def _connect(args) -> int:
    from . import openobserve as o2
    try:
        r = o2.connect(args.endpoint, args.org)
    except o2.ServerSetupError as e:
        raise _UserError(str(e)) from e
    print(f"connected {r['endpoint']} (org {r['org']}); token {r['token_name']} stored in .env")
    return 0


_COMMANDS = {"status": _status, "tail": _tail, "show": _show, "send": _send, "flush": _flush,
             "cleanup": _cleanup, "server": _server, "connect": _connect}
