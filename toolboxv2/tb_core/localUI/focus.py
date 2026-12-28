"""How the card on the overview is chosen: a flow the person can see and change in the workshop.

As long as there is no own file, FLOW below decides. Its steps are ordinary functions (mods/DayFocus.py), so an
own flow can mix them with any other function. If an own flow fails, FLOW decides and the card says why.
"""
import asyncio
import functools
import hashlib

from ..lang import N_, T
from . import blocks as B
from .problem import Problem

NAME, TITLE, OWNER = "tagesauswahl", N_("Aufgabe des Tages"), "DayFocus"
DESC = N_("Wählt die Aufgabe auf der Übersicht: Der erste Eintrag der Liste ist dran, „Anderer Vorschlag“ geht zum "
          "nächsten. modus ist der Schalter dort: star, quick oder system. Löschen holt die mitgelieferte Auswahl zurück.")
MARKS, MAX_CARDS, MAX_SECONDS = ("star", "p1", "quick", "block"), 500, 20


def _ref(x):
    return {"ref": x}


def _only(id_, title, **args):
    return {"id": id_, "type": "function", "target": f"{OWNER}.only", "title": title,
            "args": {"tasks": _ref("alle"), **{k: {"value": v} for k, v in args.items()}}}


def _join(id_, *parts):
    return {"id": id_, "type": "function", "target": f"{OWNER}.join", "title": N_("In dieser Reihenfolge"),
            "args": {k: _ref(p) for k, p in zip(("first", "second", "third"), parts)}}


def _mode(id_, title, mode, then, other):
    return {"id": id_, "type": "if", "title": title, "left": _ref("start.modus"), "op": "eq",
            "right": {"value": mode}, "then": then, "else": other}


FLOW = [
    {"id": "start", "type": "start", "inputs": [{"name": "modus", "type": "str", "default": "star"}]},
    {"id": "alle", "type": "function", "target": f"{OWNER}.open_tasks", "title": N_("Offene Aufgaben holen"), "args": {}},
    _mode("wahl", N_("North Star gewählt?"), "star",
          [_only("ziel_p1", N_("P1 aus der Roadmap"), marks="star,p1"), _only("p1", N_("P1 aus allen Notizen"), marks="p1"),
           _only("ziel", N_("Rest der Roadmap"), marks="star"), _join("liste_star", "ziel_p1", "p1", "ziel")],
          [_mode("wahl2", N_("10-Min-Win gewählt?"), "quick",
                 [_only("schnell", N_("Als schnell markiert"), marks="quick"),
                  _only("kurz", N_("Kurz und ohne Druck"), without="p1,block", max_length=60),
                  _join("liste_quick", "schnell", "kurz")],
                 [_only("blocker", N_("Blocker aus den Notizen"), marks="block"),
                  {"id": "stoerung", "type": "function", "target": f"{OWNER}.incidents", 
                   "title": N_("Störungen der ToolBox"), "args": {}},
                  _join("liste_system", "blocker", "stoerung")])]),
]


def _named(x):
    """The blocks with their titles in the chosen language."""
    if isinstance(x, list):
        return [_named(v) for v in x]
    return {k: T(v) if k == "title" else _named(v) for k, v in x.items()} if isinstance(x, dict) else x


# ---------------------------------------------------------------- steps

def _marks(text):
    names = [m for m in str(text or "").replace(",", " ").lower().split()]
    for m in names:
        if m not in MARKS:
            raise ValueError(T("Merkmal {0!r} gibt es nicht, nur {1}", m, ', '.join(MARKS)))
    return names


def only(tasks, marks="", without="", contains="", max_length=0):
    need, no, words, longest = _marks(marks), _marks(without), str(contains or "").lower(), int(max_length or 0)
    return [t for t in tasks if all(t.get(m) for m in need) and not any(t.get(m) for m in no)
            and words in f"{t.get('text')} {t.get('source')}".lower()
            and (not longest or len(str(t.get("text"))) <= longest)]


def join(first, second=None, third=None, fourth=None):
    out = {}
    for t in [*first, *(second or []), *(third or []), *(fourth or [])]:
        out.setdefault(t["id"] if isinstance(t, dict) and "id" in t else str(t), t)
    return list(out.values())


class Source:
    """Everything a card can stand for, read at most once per request."""

    def __init__(self, svc):
        self.svc = svc

    @functools.cached_property
    def tasks(self):
        from . import hub, vault
        return vault.tasks(hub.roots(self.svc))

    @functools.cached_property
    def incidents(self):
        from . import hub
        return [{k: i[k] for k in ("id", "text", "source", "detail", "command")} for i in hub.incidents(self.svc)]

    def open_tasks(self):
        """Without the path of the file: a flow only needs what the notes say."""
        return [{k: t[k] for k in ("id", "text", "source", "line", *MARKS)} for t in self.tasks]

    def steps(self):
        return {f"{OWNER}.open_tasks": self.open_tasks, f"{OWNER}.only": only, f"{OWNER}.join": join,
                f"{OWNER}.incidents": lambda: [{k: i[k] for k in ("id", "text", "source")} for i in self.incidents]}

    def known(self, card_id):
        return next((c for part in ("tasks", "incidents") for c in getattr(self, part) if c["id"] == card_id), None)

    def cards(self, value):
        """What a flow returned as cards. An id only points to a task; file and line never come from the flow."""
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            value = [value]
        real, out = {}, {}
        for x in value[:MAX_CARDS]:
            x = x if isinstance(x, dict) else {"text": x}
            card = None
            if "id" in x:
                real = real or {c["id"]: c for c in [*self.incidents, *self.tasks]}
                card = real.get(x["id"])
            if card is None:
                text = " ".join(str(x.get("text") or "").split())[:500]
                if not text:
                    raise ValueError(T("Das Ergebnis muss eine Liste von Aufgaben sein, jede mit text"))
                card = {"id": hashlib.sha1(f"flow|{text}".encode()).hexdigest()[:12], "text": text,
                        "source": str(x.get("source") or T(TITLE))[:200]}
            out.setdefault(card["id"], card)
        return list(out.values())


# ---------------------------------------------------------------- choosing

def _own():
    """Text of the person's own flow or None."""
    from toolboxv2.utils.system.code_paths import home_dirs
    p = home_dirs()[1] / f"{NAME}.py"
    return p.read_text(encoding="utf-8-sig") if p.is_file() else None


def _here(blocks, mode, steps):
    async def call(_kind, target, args):
        return steps[target](**args)
    return asyncio.run(B.run(blocks, {"modus": mode}, call))["value"]


def choose(svc, mode, source):
    """(cards, own flow?, error)."""
    text, steps = _own(), source.steps()
    if text is not None:
        try:
            own = B.read_flow(text)
            if own and all(b["type"] not in ("function", "flow") or b["target"] in steps for b in B.walk(own["blocks"])):
                value = _here(own["blocks"], mode, steps)
            else:  # other functions run where every flow runs: in the child process
                value = svc.value_of("flow", NAME, {"modus": mode}, MAX_SECONDS)
            return source.cards(value), True, None
        except (B.BlockError, Problem, ValueError, KeyError, OSError) as e:
            return source.cards(_here(FLOW, mode, steps)), True, str(e) or type(e).__name__
    return source.cards(_here(FLOW, mode, steps)), False, None


def as_file(svc):
    """The flow to look at and change; written the first time somebody asks for it."""
    if _own() is None:
        svc.save_flow(NAME, T(TITLE), _named(FLOW), create=True, desc=T(DESC))
    return {"name": NAME}


def reader():
    """For the functions of mods/DayFocus.py, which run outside of the server."""
    from toolboxv2 import get_app

    from .service import Files

    class Reader(Files):
        def runs(self):
            return self.store.runs()
    return Source(Reader(get_app(OWNER).prefix))
