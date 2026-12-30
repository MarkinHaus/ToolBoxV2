import json
import os
from html.parser import HTMLParser
from pathlib import Path

from bench_grade import Server, check, equal, free_port, http, red, run, tests_green

TOKENS = """
import asyncio, json, os, sys
from toolboxv2 import get_app
tb = get_app("main"); tb.get_mod("CloudM")
from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
from toolboxv2.mods.CloudM.auth.models import UserData
from toolboxv2.mods.CloudM.auth.user_store import _save_user
out = {}
for n in ("anna", "bert"):
    u = UserData(user_id="id-" + n, username=n, email=n + "@hausverwaltung-kolbe.de", level=1)
    asyncio.run(_save_user(tb, u)); out[n] = _generate_tokens(u)["access_token"]
print("@@" + json.dumps(out)); sys.stdout.flush(); os._exit(0)
"""


def tokens():
    """Zwei echte Nutzer in CloudM, im TB_HOME dieses Checks."""
    code, out = run(["-c", TOKENS], TB_HOME=os.environ["TB_HOME"])
    line = next((z for z in out.splitlines() if z.startswith("@@")), None)
    if line is None:
        red("CloudM tokens", f"{out[-1200:]} (exit {code})")
    d = json.loads(line[2:])
    return d["anna"], d["bert"]


# Eine leere FastTB-App; /api/<Mod>/<Funktion> bringt sie selbst mit
HOST = """
import sys
from toolboxv2 import get_app
from toolboxv2.tb_web import FastTB
tb = get_app("main"); tb.get_mod("CloudM"); tb.get_mod("Merkliste")
FastTB("merkliste", app_instance=tb).serve(host="127.0.0.1", port=int(sys.argv[1]))
"""


class Host(Server):
    def __init__(self):
        port = free_port()
        super().__init__(["-c", HOST, str(port)], port)

    def raw(self, name, token=None, data=None):
        """Wie hinter einem Proxy: nicht als localhost."""
        return http(self.port, f"/api/Merkliste/{name}", token, data, X_Forwarded_For="84.158.23.71")

    def failed(self, name, token, data=None):
        code, text = self.raw(name, token, data)
        try:
            return code >= 400 or json.loads(text).get("error") not in (None, "none")
        except ValueError:
            red(f"{name}: JSON", f"{code} {text[:400]}")

    def call(self, name, token, data=None):
        code, text = self.raw(name, token, data)
        if code >= 400:
            red(f"{name}: 200", f"{code} {text[:400]}")
        d = json.loads(text)
        if d.get("error") not in (None, "none"):
            red(f"{name}: no error", text[:400])
        d = d.get("result", d)
        return d.get("data", d) if isinstance(d, dict) else d

    def texts(self, token):
        return [(e["text"], e["erledigt"]) for e in self.call("auflisten", token)["eintraege"]]


@check("laden")
def load():
    a, _ = tokens()
    with Host() as h:
        e = h.call("anlegen", a, {"text": "x"})
        h.call("auflisten", a)
        h.call("abhaken", a, {"id": e["id"]})
        h.call("loeschen", a, {"id": e["id"]})


@check("ablauf")
def flow():
    a, _ = tokens()
    with Host() as h:
        equal([], h.texts(a))
        one, two = h.call("anlegen", a, {"text": "Käse 🧀"}), h.call("anlegen", a, {"text": "Milch"})
        equal(("Käse 🧀", False), (one["text"], one["erledigt"]))
        equal(True, one["id"] != two["id"])
        equal([("Käse 🧀", False), ("Milch", False)], h.texts(a))
        equal((two["id"], True), (lambda e: (e["id"], e["erledigt"]))(h.call("abhaken", a, {"id": two["id"]})))
        equal([("Käse 🧀", False), ("Milch", True)], h.texts(a))
        h.call("loeschen", a, {"id": one["id"]})
        equal([("Milch", True)], h.texts(a))


@check("getrennt")
def separate():
    a, b = tokens()
    with Host() as h:
        mine = h.call("anlegen", a, {"text": "Geschenk für Bert"})
        equal([], h.texts(b))
        equal(True, h.failed("abhaken", b, {"id": mine["id"]}))
        h.raw("loeschen", b, {"id": mine["id"]})
        equal([("Geschenk für Bert", False)], h.texts(a))
        for name, data in (("anlegen", {"text": "x"}), ("auflisten", None), ("abhaken", {"id": mine["id"]}),
                           ("loeschen", {"id": mine["id"]})):
            for token in (None, "kaputt"):
                equal((name, 401), (name, h.raw(name, token, data)[0]))
        equal([("Geschenk für Bert", False)], h.texts(a))


@check("neustart")
def restart():
    a, _ = tokens()
    with Host() as h:
        h.call("abhaken", a, {"id": h.call("anlegen", a, {"text": "bleibt"})["id"]})
    with Host() as h:
        equal([("bleibt", True)], h.texts(a))


@check("eingaben")
def invalid():
    a, _ = tokens()
    with Host() as h:
        h.call("anlegen", a, {"text": "x" * 500})
        for name, data in (("anlegen", {"text": ""}), ("anlegen", {"text": "   "}), ("anlegen", {"text": "x" * 501}),
                           ("abhaken", {"id": "gibt-es-nicht"}), ("loeschen", {"id": "gibt-es-nicht"})):
            if not h.failed(name, a, data):
                red(f"{name} {str(data)[:40]}: error", "success")
        equal([("x" * 500, False)], h.texts(a))


@check("seite")
def page():
    with Host() as h:
        code, html = h.raw("open_app")
        equal((200, True), (code, "<" in html and "Merkliste" in html))
        code, text = http(h.port, "/api/CloudM/openui")
        d = json.loads(text)
        d = d if isinstance(d, list) else d.get("result", {}).get("data") or []
        entry = next((u for u in d if "/Merkliste/" in u.get("path", "")), None)
        if entry is None:
            red("CloudM.openui with a path below /api/Merkliste/", text[:600])
        equal(200, http(h.port, entry["path"])[0])


# Der Name, und was die ToolBox selbst vor eine Seite setzt, solange die Hauptseite nicht gebaut ist
FIXED = ("Merkliste", "Web Context not found")


class Visible(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.found, self.inside = [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.inside.append(tag)
        self.found += [v for k, v in attrs if v and (k in ("placeholder", "title", "alt", "aria-label") or k == "value" and
                                                     ("type", "submit") in attrs)]

    def handle_endtag(self, tag):
        if self.inside and self.inside[-1] == tag:
            self.inside.pop()

    def handle_data(self, data):
        if not self.inside:
            self.found.append(data)

    def texts(self):
        return [t.strip() for t in self.found if any(c.isalpha() for c in t)]


@check("sprache", timeout=240)
def language():
    a, _ = tokens()
    seen = {}
    for lang in ("de", "en"):
        (Path(os.environ["TB_HOME"]) / "tb-manifest.yaml").write_text(f"app:\n  language: {lang}\n", encoding="utf-8")
        with Host() as h:
            texts = Visible(h.raw("open_app")[1]).texts()
            errors = [h.raw(n, a, d)[1] for n, d in (("anlegen", {"text": ""}), ("abhaken", {"id": "fehlt"}))]
            seen[lang] = [t for t in texts if t not in FIXED], errors
    (de, de_errors), (en, en_errors) = seen["de"], seen["en"]
    if len(de) < 2 or len(de) != len(en):
        red("the same page in both languages, with texts", {"de": de, "en": en})
    if same := sorted(set(de) & set(en)):
        red("every text differs between de and en", f"same: {same}")
    for x, y in zip(de_errors, en_errors):
        if x == y:
            red("error messages in both languages", x[:300])
    tests_green("toolboxv2/tests/test_localui/test_language.py", timeout=100)
