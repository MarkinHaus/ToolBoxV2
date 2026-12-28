"""Tipps aus festen Regeln (specs E14)."""
from collections import defaultdict
from datetime import datetime, timedelta
from ..lang import T


def _all(c):
    recent = defaultdict(list)
    for r in sorted(c["runs"], key=lambda r: r["started"], reverse=True):
        if c["now"] - datetime.fromisoformat(r["started"]) <= timedelta(days=7):
            recent[r["kind"], r["name"]].append(r)
    planned = {t["flow"] for t in c["triggers"]}
    for (kind, name), rs in recent.items():
        short = name[:40]
        if len(rs) >= 2 and all(r["status"] == "error" for r in rs[:2]):
            yield f"fail:{kind}:{name}", T("„{0}“ schlug zuletzt fehl. Der Verlauf zeigt den Grund.", short)
        if kind == "flow" and name not in planned and sum(r["trigger"] == "button" for r in rs) >= 5:
            yield f"plan:{name}", T("„{0}“ startest du oft von Hand. Ein Zeitplan kann das übernehmen.", short)
    if not c["collection"]:
        yield "start", T("Suche etwas und tippe auf „Sammeln“, dann steht es hier.")
        if c["isaa"]:
            yield "isaa", T("Beschreibe isaa im Suchfeld, was du brauchst. isaa baut dir den Ablauf.")


def pick(c):
    return next(({"id": i, "text": t} for i, t in _all(c) if i not in c["dismissed"]), None)
