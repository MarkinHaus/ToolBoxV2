"""tb logs: the log files, read from their end."""
from __future__ import annotations

import json
import time

from ...lang import N_, T
from .. import Action, Command, Goto, Page, Row, Tool, ToolError

STATUS, FILTER, SINCE = "status", "filter", {"15m": 900, "1h": 3600, "24h": 86400, "7d": 604800}
CATS = {"1": "system", "2": "audit", "3": "error"}
LEVELS = {"ERROR": "error", "CRITICAL": "error", "WARNING": "warn"}


def _dir():
    from toolboxv2.tb_logger import settings
    return settings.load().logs_dir


def _backwards(path, block=1 << 16):
    """(offset, line) from the end of the file."""
    with open(path, "rb") as f:
        end = f.seek(0, 2)
        rest = b""
        while end > 0:
            start = max(0, end - block)
            f.seek(start)
            data = f.read(end - start) + rest
            lines = data.split(b"\n")
            pos = start + len(data)
            for line in reversed(lines[1:]):
                pos -= len(line)
                if line.strip():
                    yield pos, line
                pos -= 1
            rest, end = lines[0], start
        if rest.strip():
            yield 0, rest


def _entries(path, cat):
    for pos, line in _backwards(path):
        try:
            e = json.loads(line)
        except ValueError:
            e = {"_timestamp": 0, "ts": "?", "level": "?", "cat": cat, "logger": "?", "msg": line.decode("utf-8", "replace")}
        yield f"{path.name}@{pos}", e


def _newest():
    """All entries, newest first: the categories are merged, a day after the other."""
    import heapq

    from toolboxv2.tb_logger import files
    streams = {}
    for p in reversed(files.log_files(_dir())):
        streams.setdefault(files.parse_name(p.name)[0], []).append(p)
    def stream(cat, paths):
        last = float("inf")
        for p in paths:
            for id, e in _entries(p, cat):
                last = min(last, e.get("_timestamp") or last)      # a broken line keeps its place
                yield -last, id, e
    return ((id, e) for _, id, e in heapq.merge(*(stream(c, ps) for c, ps in streams.items()), key=lambda x: x[0]))


def _options(path):
    return dict(p.split("=", 1) for p in path[1:]) if path[:1] == (FILTER,) else {}


class Logs(Tool):
    title, group, live = "Logs", N_("Status & Übersicht"), 1.0

    def parser(self):
        from toolboxv2.tb_logger.cli import _parser
        return _parser()

    def main(self, argv):
        from toolboxv2.tb_logger.cli import main
        return main(argv)

    def page(self, path, query, limit):
        if path == (STATUS,):
            return self._status(query, limit)
        if path and "@" in path[-1]:
            return self._entry(path[-1])
        o, words, rows = _options(path), query.lower().split(), []
        since = (time.time() - SINCE[o["since"]]) * 1e6 if "since" in o else 0
        for id, e in _newest():
            at = e.get("_timestamp") or since
            if at < since - 60e6:       # processes write side by side, so the order is only nearly exact
                break
            if at < since:
                continue
            if o.get("cat", e.get("cat")) != e.get("cat") or "warn" in o and e.get("level") not in LEVELS:
                continue
            msg = str(e.get("msg", ""))
            if not all(w in f"{msg} {e.get('logger')} {e.get('exc', '')}".lower() for w in words):
                continue
            rows.append(Row(id, (str(e.get("ts", ""))[11:23], str(e.get("level", "")), str(e.get("cat", "")),
                                 str(e.get("logger", "")), " ".join(msg.split())), LEVELS.get(e.get("level"), ""), True))
            if len(rows) >= limit:
                break
        return Page("Logs", (T("Zeit (UTC)"), T("Stufe"), T("Kategorie"), "Logger", T("Meldung")), tuple(rows),
                    note=" · ".join(f"{k} {v}".strip() for k, v in o.items()))

    def _entry(self, id):
        from toolboxv2.tb_logger import files
        name, _, pos = id.partition("@")
        if files.parse_name(name) is None or not pos.isdigit():
            raise ToolError(T("Diesen Eintrag gibt es nicht"))
        try:
            with open(_dir() / name, "rb") as f:
                f.seek(int(pos))
                e = json.loads(f.readline())
        except (OSError, ValueError) as err:
            raise ToolError(T("Der Eintrag ist nicht lesbar: {0}", err)) from err
        more = {k: v for k, v in e.items() if k not in ("msg", "exc", "_timestamp")}
        return Page(f"{e.get('level')} · {e.get('ts')}", text="\n\n".join(
            x for x in (str(e.get("msg", "")), e.get("exc"), "\n".join(f"{k}: {v}" for k, v in more.items())) if x))

    def _status(self, query, limit):
        import toolboxv2.tb_logger as tbl
        from toolboxv2 import tb_manifest as tm
        send = tm.get_manifest(reload=True).observability.send
        rows = [Row(c, (c, T("an") if getattr(send, c) else T("aus"), str(r["size"]), str(r["sent"]), str(r["pending"]),
                        r["last_error"] or "", str(r["file"] or "")), "error" if r["last_error"] else "")
                for c, r in tbl.status().items() if query.lower() in c]
        return Page(T("Zustand"), (T("Kategorie"), T("Senden"), T("Größe"), T("gesendet"), T("ausstehend"), T("Fehler"),
                                   T("Datei")),
                    tuple(rows[:limit]))

    def _filter(self, **change):
        def run(path, row_id, since=None):
            if since is not None and since not in SINCE:
                raise ToolError(T("Zeitraum: {0}", ', '.join(SINCE)))
            o = _options(path)
            for k, v in (change or {"since": since}).items():
                if v is None or k == "warn" and k in o:
                    o.pop(k, None)
                else:
                    o[k] = v
            return Goto((FILTER, *(f"{k}={v}" for k, v in o.items())) if o else ())
        return run

    def _send(self, path, cat):
        from toolboxv2 import tb_manifest as tm
        send = tm.get_manifest(reload=True).observability.send
        tm.set_values({f"observability.send.{cat}": not getattr(send, cat)})
        return T("Senden von {0}: {1}. Gilt ab dem nächsten Start", cat, T("aus") if getattr(send, cat) else T("an"))

    def _cleanup(self, path, row_id):
        return T("aufgeräumt") if self.main(["cleanup"]) == 0 else T("Aufräumen fehlgeschlagen")

    def actions(self, path):
        if path == (STATUS,):
            return (Action("s", T("Senden an/aus"), self._send),)
        return (Action("0", T("alle"), self._filter(cat=None), needs_row=False),
                *(Action(k, c, self._filter(cat=c), needs_row=False) for k, c in CATS.items()),
                Action("w", T("nur Warnungen"), self._filter(warn=""), needs_row=False),
                Action("z", T("Zeitraum"), self._filter(), ({"dest": "since", "required": True, "choices": list(SINCE)},),
                       needs_row=False),
                Action("t", T("Zustand"), lambda p, r: Goto((STATUS,)), needs_row=False),
                Action("f", "senden", lambda p, r: Command(("logs", "flush")), needs_row=False),
                Action("c", T("aufräumen"), self._cleanup, admin=True, confirm=T("aufräumen"), needs_row=False))


TOOL = Logs()
