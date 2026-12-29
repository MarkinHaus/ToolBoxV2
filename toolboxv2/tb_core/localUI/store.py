"""Was localUI sich merkt, in tb_data (Namespace `localui`): Ansicht, Sammlung, Verlauf, Ausloeser, Fassungen."""
import copy
import secrets
import time
from ..lang import T

RUNS, VERSIONS, MAX_VALUE = 200, 10, 256_000
DEFAULT = {"view": "simple", "collection": [], "dismissed": [], "settings": {"isaa": True, "agent": "self", "style": "glass", "theme": "system",
                                                                       "advanced": "auto"}}
CHOICES = {"style": ("glass", "paper", "terminal"), "theme": ("system", "dark", "light"),
           "advanced": ("auto", "on", "off")}


class Store:

    def __init__(self, app_id):
        from toolboxv2 import tb_data
        self.ns = tb_data.open_store(app_id).namespace("localui")
        self._runs = {}

    # Ansicht, Sammlung, Einstellungen
    def state(self):
        saved = self.ns.get_json("state") or {}
        return {**copy.deepcopy(DEFAULT), **saved, "settings": {**DEFAULT["settings"], **saved.get("settings", {})}}

    def change_state(self, change):
        """Nur genannte Schluessel; Einstellungen werden einzeln uebernommen. ValueError, wenn etwas nicht passt."""
        tip = change.pop("dismiss_tip", None)
        for k, x in change.items():
            ok = {"view": lambda: x in ("simple", "pro"),
                  "collection": lambda: isinstance(x, list) and all(
                      isinstance(e, dict) and e.keys() == {"kind", "name"} and all(isinstance(s, str) for s in e.values())
                      for e in x),
                  "settings": lambda: isinstance(x, dict) and all(
                      k in DEFAULT["settings"] and type(v) is type(DEFAULT["settings"][k])
                      and v in CHOICES.get(k, (v,)) for k, v in x.items()),
                  }.get(k)
            if ok is None or not ok():
                raise ValueError(T("{0}: ungültiger Wert", k) if ok else T("{0!r} gibt es nicht", k))

        def apply(old):
            s = {**(old or {}), **change}
            if "settings" in change:
                s["settings"] = {**(old or {}).get("settings", {}), **change["settings"]}
            if tip:
                s["dismissed"] = [*s.get("dismissed", []), str(tip)]
            return s
        self.ns.update_json("state", apply)

    # Kompass: die eine angefangene Karte und was erledigt oder verworfen ist
    def focus(self):
        return {"started": None, "dropped": [], **(self.ns.get_json("focus") or {})}

    def set_focus(self, started=None, drop=None):
        def apply(old):
            old = {"started": None, "dropped": [], **(old or {})}
            if drop:
                return {"started": None if old["started"] == drop else old["started"],
                        "dropped": [*old["dropped"], drop][-500:]}
            return {**old, "started": started}
        self.ns.update_json("focus", apply)

    # Verlauf: ein Schluessel je Lauf, damit Terminal und Browser zugleich schreiben koennen
    def save_run(self, run):
        value = (run.get("output") or {}).get("value")
        if len(str(value)) > MAX_VALUE:
            run = {**run, "output": {"type": "text", "value": str(value)[:MAX_VALUE] + T("\n… gekürzt")}}
        self.ns.set_json("run/" + run["id"], run)
        for key in sorted(self.ns.list("run/"))[:-RUNS]:
            self.ns.delete(key)

    def runs(self):
        keys = sorted(self.ns.list("run/"), reverse=True)[:RUNS]
        self._runs = {k: self._runs.get(k) or self.ns.get_json(k) for k in keys}
        return [r for r in self._runs.values() if r]

    # Ausloeser
    def triggers(self):
        return self.ns.get_json("triggers") or []

    def change_triggers(self, fn):
        self.ns.update_json("triggers", lambda old: fn(old or []))

    # Zuletzt gelaufen: daraus ergibt sich das Verpasste
    def seen(self, now=None):
        if now:
            self.ns.set_json("seen", now)
        return self.ns.get_json("seen")

    # Alte Fassungen eines Ablaufs
    def push_version(self, name, text):
        self.ns.update_json("old/" + name, lambda v: [*(v or []), text][-VERSIONS:])

    def pop_version(self, name):
        got = []

        def take(v):
            got[:] = (v or [])[-1:]
            return (v or [])[:-1]
        self.ns.update_json("old/" + name, take)
        return got[0] if got else None

    def versions(self, name):
        return len(self.ns.get_json("old/" + name) or [])

    def forget_versions(self, name):
        self.ns.delete("old/" + name)


def new_id():
    return f"{time.time_ns() // 1_000_000:013d}-{secrets.token_hex(3)}"
