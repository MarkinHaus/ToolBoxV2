"""Ausloeser rechnen (specs E13)."""
import re
from datetime import datetime, timedelta
from ..lang import T

MAX_DEPTH = 10


def validate(t):
    if not t.get("flow"):
        return T("Ablauf fehlt")
    kind = t.get("type")
    if kind == "every":
        return None if type(t.get("minutes")) is int and t["minutes"] >= 1 else T("Minuten: ganze Zahl ab 1")
    if kind == "daily":
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(t.get("time"))):
            return T("Uhrzeit: HH:MM")
        return None if all(type(d) is int and 0 <= d <= 6 for d in t.get("days") or []) else T("Wochentage: 0 bis 6")
    if kind == "after":
        return None if t.get("after") and t.get("on") in ("ok", "error", "always") else T("Ablauf und Bedingung nötig")
    return T("Art des Auslösers unbekannt")


def next_run(t, after):
    if t.get("paused") or t["type"] == "after":
        return None
    if t["type"] == "every":
        return after + timedelta(minutes=t["minutes"])
    h, m = map(int, t["time"].split(":"))
    at = datetime(after.year, after.month, after.day, h, m)
    while at <= after or (t.get("days") and at.weekday() not in t["days"]):
        at += timedelta(days=1)
    return at


def missed(t, last, now):
    if t.get("paused") or t["type"] == "after":
        return 0
    if t["type"] == "every":
        return max(0, int((now - last) // timedelta(minutes=t["minutes"])))
    n = 0
    while (last := next_run(t, last)) <= now:
        n += 1
    return n


def followers(triggers, flow, status, depth):
    if depth >= MAX_DEPTH or status not in ("ok", "error"):
        return []
    return [t for t in triggers if t["type"] == "after" and t["after"] == flow and not t.get("paused")
            and t["on"] in (status, "always")]
