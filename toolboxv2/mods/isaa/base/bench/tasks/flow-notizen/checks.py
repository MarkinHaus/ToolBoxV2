import json
import os
import re

from bench_grade import Server, check, equal, free_port, http, red, run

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


def flow():
    port = free_port()
    return Server(["-m", "toolboxv2", "-m", "notizen", "--kwargs", f"port={port}"], port)


def notes(server, token):
    code, text = http(server.port, "/api/notes", token)
    equal(200, code)
    return json.loads(text)["notes"]


def add(server, token, text):
    code, answer = http(server.port, "/api/notes", token, {"text": text})
    if not 200 <= code < 300:
        red("POST /api/notes: 200", f"{code} {answer[:300]}")


@check("start")
def start():
    a, _ = tokens()
    with flow() as s:
        equal([], notes(s, a))


@check("anmeldung")
def login():
    a, _ = tokens()
    with flow() as s:
        equal([], notes(s, a))                      # die Route gibt es wirklich
        for who, token in (("no token", None), ("wrong token", "kaputt"), ("changed token", a[:-6] + "AAAAAA")):
            for host in ({}, {"X_Forwarded_For": "84.158.23.71"}):
                equal((who, 401), (who, http(s.port, "/api/notes", token, **host)[0]))
                equal((who, 401), (who, http(s.port, "/api/notes", token, {"text": "x"}, **host)[0]))
        equal([], notes(s, a))


@check("getrennt")
def separate():
    a, b = tokens()
    with flow() as s:
        add(s, a, "Oma anrufen: Grüße 🎉")
        add(s, a, "zwei")
        equal(["Oma anrufen: Grüße 🎉", "zwei"], notes(s, a))
        equal([], notes(s, b))
        add(s, b, "von Bert")
        equal((["Oma anrufen: Grüße 🎉", "zwei"], ["von Bert"]), (notes(s, a), notes(s, b)))


@check("neustart")
def restart():
    a, _ = tokens()
    with flow() as s:
        add(s, a, "bleibt")
    with flow() as s:                               # stop() beendet hart
        equal(["bleibt"], notes(s, a))


@check("seite")
def page():
    a, _ = tokens()
    with flow() as s:
        code, html = http(s.port, "/", a, Accept="text/html")
        equal(200, code)
        if not re.search(r"<(input|textarea)\b", html, re.I) or "/api/notes" not in html:
            red("HTML with an input field that uses /api/notes", html[:600])
