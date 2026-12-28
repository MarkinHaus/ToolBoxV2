"""isaa-Tools fuer Ablaeufe (specs E20, §4a). Dieselbe Pruefung wie im Raster; Fehler kommen als Text zurueck.

Kein Loeschen, kein Starten, keine Ausloeser. Beim Bau des Agenten registriert wie extras/jobs/job_tools.py.
"""
import functools
import json

from ..lang import T
from . import catalog as C
from .service import Files, Problem

_FORMAT = """blocks: JSON list. Every block has "id" and "type". A value is {"value": x} or {"ref": "<id of an earlier block>"}.
start: inputs [{"name","type": str|int|float|bool,"default"?}], referenced as {"ref": "<id>.<name>"}
function / flow: target (from search_functions / list_flows), args {param: value}
request: args method, path, query, form, body, headers (all optional); pass it as {"ref"} to the "request" parameter of a function
value: value; for a parameter with fields the object with these fields | text: template "Hi {x}", args {x: value}
if: left, op (eq ne gt lt contains empty not_empty), right, then [blocks], else [blocks]
each: list, do [blocks]; the item is {"ref": "<id>.item"}
output: format (text table html), content
Example: [{"id":"s","type":"start","inputs":[{"name":"n","type":"int","default":3}]},
{"id":"t","type":"text","template":"n = {n}","args":{"n":{"ref":"s.n"}}},
{"id":"o","type":"output","format":"text","content":{"ref":"t"}}]"""


def _files():
    from toolboxv2 import get_app
    return Files(get_app("localUI.flow_tools").prefix)


def _tool(fn):
    @functools.wraps(fn)
    def safe(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (Problem, ValueError) as e:
            return T("Fehler: {0}", e)
    return safe


def _blocks(blocks):
    if isinstance(blocks, str):
        try:
            blocks = json.loads(blocks)
        except ValueError as e:
            raise ValueError(T("blocks ist kein JSON: {0}", e)) from None
    return blocks


@_tool
def list_flows() -> str:
    """Name, Titel, Eingaben; [editierbar] markiert die, die edit_flow aendern darf."""
    rows = [f"{i['name']}({', '.join(p['name'] for p in i['params'])}) – {i['title']}. {i['desc']}"
            + (" [editierbar]" if i["editable"] and i.get("blocks") else "")
            for i in C.load()["items"] if i["kind"] == "flow" and i["callable"]]
    return "\n".join(rows) or T("Keine Abläufe")


@_tool
def get_flow(name: str) -> str:
    return json.dumps(_files().get_flow(name), ensure_ascii=False)


def _fields(p):
    """` {host: str, port: int = 1}` of a class, ` (a | b)` of a choice."""
    s = p.get("shape") or {}
    while "of" in s:
        s = s["of"]
    if s.get("kind") == "enum":
        return f" ({' | '.join(map(str, s['options']))})"
    if s.get("kind") != "object":
        return ""
    return " {" + ", ".join(f["name"] + ": " + (f["type"] or "any") + _fields(f)
                            + ("" if f["required"] else f" = {f.get('default')!r}") for f in s["fields"]) + "}"


@_tool
def search_functions(query: str) -> str:
    from toolboxv2.tb_core.localCLI.menu import search
    items = [i for i in C.load()["items"] if i["kind"] == "function" and i["callable"]]
    rows = [f"{i['name']}({', '.join(p['name'] + ': ' + (p['type'] or 'any') + _fields(p) + ('' if p['required'] else ' = ' + repr(p['default'])) for p in i['params'])}) – {i['desc']}"
            for i in search(items, [], query)[:30]]
    return "\n".join(rows) or T("Keine Treffer. Versuche weniger oder andere Wörter.")


@_tool
def create_flow(name: str, title: str, blocks: str) -> str:
    _files().save_flow(name, title, _blocks(blocks), by_isaa=True, create=True)
    return T("Ablauf {0!r} ist gespeichert. Er läuft erst, wenn der Nutzer ihn startet.", name)


@_tool
def edit_flow(name: str, blocks: str, title: str = "") -> str:
    f = _files()
    f.save_flow(name, title or f.get_flow(name)["title"], _blocks(blocks), by_isaa=True, create=False)
    return T("Ablauf {0!r} ist geändert. Die alte Fassung lässt sich zurückholen.", name)


def get_tools() -> list:
    """(Funktion, Name, Beschreibung, Kategorien) wie job_tools.get_tools()."""
    cat = ["localui_flows"]
    return [
        (list_flows, "list_flows", "List the user's ToolBox flows (automations built from blocks)", cat),
        (get_flow, "get_flow", "Read the blocks of one flow as JSON", cat),
        (search_functions, "search_functions",
         "Search callable ToolBox functions with their parameters; use before create_flow", cat),
        (create_flow, "create_flow", "Create a new flow from blocks. The user starts it, never you.\n" + _FORMAT, cat),
        (edit_flow, "edit_flow", "Replace the blocks of a flow marked [editierbar].\n" + _FORMAT, cat),
    ]
