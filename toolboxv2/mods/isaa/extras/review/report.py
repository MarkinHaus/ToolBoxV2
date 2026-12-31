"""The report for people (specs §9) from what the review has found."""
import html
import json
import math

from toolboxv2.mods.isaa.extras.review import facts
from toolboxv2.tb_core.lang import N_, T

SHOWN = 10
ENOUGH = 20                                                     # hidden errors, before that a rate says nothing (S44)
KINDS = {"spec": "Spec", "loss": N_("Verlust"), "unfinished": N_("Unfertig"), "rule": N_("TB-Regel"),
         "security": N_("Sicherheit"), "correctness": N_("Richtigkeit"), "test_gap": N_("Testlücke")}
MARK = {"proven": "🔴", "reasoned": "🟡"}


def finding(kind, file, line, effect, proof, suggestion, level="proven", **more) -> dict:
    return {"level": level, "kind": kind, "file": file, "line": line, "effect": effect, "proof": proof, "suggestion": suggestion, **more}


def _grouped(items: list[dict]) -> list[tuple[str, str, int, list[str]]]:
    """(kind, file, first line, names): one finding per kind and file"""
    out: dict[tuple, list[dict]] = {}
    for x in items:
        out.setdefault((x["kind"], x["file"]), []).append(x)
    return [(kind, file, min(x["line"] for x in xs), [x["name"] for x in xs]) for (kind, file), xs in out.items()]


def _some(names: list[str]) -> str:
    more = len(names) - 8
    return ", ".join(names[:8]) + (T(" und {0} weitere", more) if more > 0 else "")


LOST = {"function": N_("Öffentliche Funktion weg: {0}"), "route": N_("Route weg: {0}"), "command": N_("Befehl weg: {0}"),
        "field": N_("Feld im Manifest weg: {0}"), "test": N_("Test weg: {0}")}
WEAKER = {"skip": N_("Test wird jetzt übersprungen: {0}"), "assertion": N_("Test prüft weniger: {0}"),
          "timeout": N_("Test bekommt mehr Zeit: {0}"), "changed": N_("Bestehender Test geändert: {0}")}
RULES = {"import": N_("Regel 16, ein Baustein lädt den Altbestand: {0}"),
         "language": N_("Regel 15, Text ohne Übersetzung oder en.json nicht lesbar: {0}"),
         "except": N_("Fehler wird still verschluckt: {0}"), "path": N_("Pfad am Manifest vorbei: {0}"),
         "syntax": N_("Datei ist nicht lesbar: {0}")}


def from_facts(found: dict, red: list[dict], missing: list[tuple[str, int, str]]) -> list[dict]:
    """What needs no model: the program has seen it itself."""
    out = [finding("correctness", x["file"], x["line"], T("Test war grün und ist jetzt rot: {0}", x["name"]), T("alt grün, neu zweimal rot, auch allein"),
                   T("Ursache in der Änderung beheben, nicht den Test anpassen"), command=x["command"], names=[x["id"]]) for x in red if x["before"]]
    out += [finding("correctness", x["file"], x["line"], T("Neuer Test ist rot: {0}", x["name"]),
                    T("zweimal rot, auch allein. Ohne alten Stand zum Vergleich kann es auch an der Sandbox liegen"),
                    T("Allein starten und Code oder Test berichtigen"), "reasoned", command=x["command"], names=[x["id"]]) for x in red if not x["before"]]
    out += [finding("correctness", p, line, T("Lädt {0}, diese Datei ist nicht in Git", name), T("Import in Zeile {0}", line),
                    T("{0} mit aufnehmen", name), names=[name]) for p, line, name in missing]
    out += [finding("security", file, line, T("Schlüssel oder Passwort im Code"), T("in der Änderung"),
                    T("Entfernen und den Schlüssel erneuern"), names=names)
            for kind, file, line, names in _grouped(found["security"]) if kind == "secret"]
    out += [finding("loss", file, line, T(LOST[kind], _some(names)), T("vorher da, jetzt weg"),
                    T("Wieder aufnehmen. Wenn es gewollt ist: ablehnen mit reject"), names=[kind, *names])
            for kind, file, line, names in _grouped(found["lost"])]
    out += [finding("rule", file, line, T(WEAKER[kind], _some(names)), T("Vergleich von alt und neu"),
                    T("Den Test wie vorher lassen und den Code anpassen"), "reasoned" if kind == "changed" else "proven", names=[kind, *names])
            for kind, file, line, names in _grouped(found["weakened"])]
    out += [finding("rule", file, line, T(RULES[kind], _some(names)), T("Vergleich von alt und neu"),
                    T("An die TB-Regeln anpassen"), names=[kind, *names]) for kind, file, line, names in _grouped(found["rules"])]
    return out


def ordered(findings: list[dict]) -> list[dict]:
    """Proven ones first; what an agent found before what the program lists."""
    first = ["correctness", "security", "spec", "loss", "rule", "unfinished", "test_gap"]
    out = sorted(findings, key=lambda f: (f["level"] != "proven", first.index(f["kind"]), "names" in f and f["kind"] != "correctness"))
    return [{"id": f"F{n}", **f} for n, f in enumerate(out, 1)]


def span(found: int, planted: int) -> tuple[int, int]:
    """The rate lies between these per cents (Wilson, 95 %)."""
    z, p = 1.96, found / planted
    middle, wide = p + z * z / (2 * planted), z * math.sqrt(p * (1 - p) / planted + z * z / (4 * planted ** 2))
    return tuple(round(100 * x / (1 + z * z / planted)) for x in (middle - wide, middle + wide))


def _trust(data: dict) -> str:
    seeds = data["seeds"]
    if data["reliable"] is None:
        return T("Prüfer nicht geprüft")
    text = T("PRÜFUNG VERLÄSSLICH") if data["reliable"] else T("PRÜFUNG NICHT VERLÄSSLICH")
    return f"{text} ({T('{0} von {1} versteckten Fehlern gefunden', seeds['found'], seeds['planted'])})"


def _verdict(fix: dict) -> str:
    head = {"ok": T("PATCH IN ORDNUNG"), "unsure": T("PATCH UNSICHER, etwas ließ sich nicht prüfen"),
            "broken": T("PATCH DEFEKT, siehe Funde"), "failed": T("nicht behoben")}[fix["verdict"]]
    return f"{T('Fund {0} aus Lauf {1}', fix['finding'], fix['run'])}: {head}" + (f". {fix['reason']}" if fix["reason"] else "")


def _head(data: dict) -> str:
    took = data["seconds"]
    return " · ".join([f"Code-Review · {T('Lauf {0}', data['run'])}", T("Dateien: {0}", len(data["files"])), T("voll") if data["full"] else T("schnell"),
                       f"{took / 60:.0f} min" if took >= 90 else f"{took:.0f} s", _trust(data)])


def _place(data: dict) -> list[str]:
    if data["place"] == "none":
        return [T("**ohne Ausführung**: Docker läuft nicht, Tests und Beweise fehlen. Ohne Sandbox, mit deinen Rechten: `local=true`")]
    return [T("Lokal ausgeführt, ohne Sandbox.")] if data["place"] == "local" else []


def _proof(f: dict) -> str:
    return f"{T('Beleg') if f['level'] == 'proven' else T('Weg, nicht ausgeführt')}: {f['proof']}"


def render(data: dict) -> str:
    out = [f"# {_head(data)}", ""]
    if fix := data.get("fix"):
        out += [f"**{_verdict(fix)}**", ""]
        if fix["patch"]:
            out += [T("Einspielen, wenn du willst:"), "", "```bash", f'git apply "{fix["patch"]}"', "```", ""]
    out += [x for line in _place(data) for x in (line, "")]
    if not data["findings"]:
        out += [T("Keine Funde."), ""]
    for f in data["findings"][:SHOWN]:
        where = f["file"].removeprefix("toolboxv2/") + (f":{f['line']}" if f["line"] else "")
        out += [f"**{f['id']} {MARK[f['level']]} {T(KINDS[f['kind']])}** `{where}`", "", f"- {f['effect']}",
                f"- {_proof(f)}",
                f"- {T('Vorschlag')}: {f['suggestion']}", ""]
    if (more := len(data["findings"]) - SHOWN) > 0:
        out += [T("{0} weitere stehen in bericht.json", more), ""]
    out += _checked(data) + _open(data)
    if data["findings"] and not (fix and fix["verdict"] != "failed"):
        run, one = data["run"], data["findings"][0]["id"]
        out += [T("Beheben, das Ergebnis ist ein Patch:"), "", "```bash", f"tb -m review --kwargs run={run} fix={one}", "```", "",
                T("Kein Fehler, nie wieder melden:"), "", "```bash", f"tb -m review --kwargs run={run} reject={one}", "```", ""]
    return "\n".join(out)


class Outcome(dict):
    """What the flow returns (S53). localUI shows the report instead, with buttons (S46, S57)."""

    def __init__(self, values: dict, page: str):
        super().__init__(values)
        self.page = page

    def _repr_html_(self) -> str:
        return self.page


STYLE = """<style>.rv{border-top:1px solid #8886;padding:.6em 0}.rv p{margin:.2em 0}.rv pre{white-space:pre-wrap;overflow-wrap:anywhere}
.rv small{opacity:.75}.rv button{font:inherit;padding:.3em .9em;margin:.4em .4em 0 0;cursor:pointer}</style>"""
# A button waits while its run goes on. No answer (html is null) means that the run failed, localUI says why
BUSY = """<script>addEventListener('message',e=>{if(e.data&&e.data.hx&&e.data.html==null)
document.querySelectorAll('button:disabled').forEach(b=>{b.disabled=false;b.textContent=b.dataset.text})})</script>"""


def _button(text: str, data: dict, finding_: dict, what: str, target: str) -> str:
    models = data["models"]
    values = {"run": str(data["run"]), what: finding_["id"], "fast": models["fast"], "complex": models["complex"],
              "local": data["place"] == "local"}
    return (f'<button type="button" data-text="{html.escape(text)}" data-busy="{html.escape(T("läuft …"))}" '
            f'onclick="this.disabled=true;this.textContent=this.dataset.busy" hx-post="" hx-target="#{target}" '
            f'hx-vals="{html.escape(json.dumps(values))}">{html.escape(text)}</button>')


def page(data: dict, patch: str = "") -> str:
    """The report for localUI. Everything in it comes from code or a model, so everything is escaped."""
    x, fix = html.escape, data.get("fix")
    out = [STYLE, BUSY, f"<p><b>{x(_head(data))}</b></p>"]
    if fix:
        out.append(f"<p><b>{x(_verdict(fix))}</b></p>")
        if fix["patch"]:
            out.append(f"<p>{x(T('Einspielen, wenn du willst:'))}</p><pre>git apply &quot;{x(fix['patch'])}&quot;</pre>"
                       f"<details><summary>{x(T('Patch ansehen'))}</summary><pre>{x(patch)}</pre></details>")
    out += [f"<p>{x(line)}</p>" for line in _place(data)]
    if not data["findings"]:
        out.append(f"<p>{x(T('Keine Funde.'))}</p>")
    for f in data["findings"][:SHOWN]:
        where = f["file"].removeprefix("toolboxv2/") + (f":{f['line']}" if f["line"] else "")
        target = f"r{data['run']}{f['id']}"
        out.append(f"<div class='rv'><p><b>{x(f['id'])} {MARK[f['level']]} {x(T(KINDS[f['kind']]))}</b> <code>{x(where)}</code></p>"
                   f"<p>{x(f['effect'])}</p><p><small>{x(_proof(f))}</small></p><p>{x(T('Vorschlag'))}: {x(f['suggestion'])}</p>")
        if not (fix and fix["verdict"] != "failed"):
            out.append(f"<div id='{target}'>{_button(T('Beheben'), data, f, 'fix', target)}"
                       f"{_button(T('Kein Fehler'), data, f, 'reject', target)}</div>")
        out.append("</div>")
    if (more := len(data["findings"]) - SHOWN) > 0:
        out.append(f"<p>{x(T('{0} weitere stehen in bericht.json', more))}</p>")
    rest = [line.removeprefix("- ").replace("**", "") for line in _checked(data) + _open(data) if line]
    return "".join([*out, "<div class='rv'>", *(f"<p><small>{x(line)}</small></p>" for line in rest), "</div>"])


def _checked(data: dict) -> list[str]:
    found, parts = data["facts"], []
    tests, analyze = found.get("tests"), found.get("analyze")
    if tests and tests["areas"] and not tests["problem"]:
        parts.append(T("Tests {0}: neu rot {1}", ", ".join(tests["areas"]), len(tests["new_red"])))
        if tests["old_red"]:                                    # they hide what the change does to them
            parts.append(T("schon vorher rot {0}, dort fällt ein neuer Fehler nicht auf", len(tests["old_red"])))
    if analyze:
        parts.append(T("Analyse: {0} neu", len(analyze["issues"])))
    if data["spec_rules"]:
        parts.append(T("Spec-Regeln: {0}", len(data["spec_rules"])))
    if data["old"]:
        parts.append(T("Schon vorher da: {0}", data["old"]))
    out = [f"- {T('Geprüft')}: {' · '.join(parts)}"] if parts else []
    if found.get("unfinished"):
        out.append(f"- {T('Vielleicht unfertig')}: {_some([x['name'] for x in found['unfinished']])}")
    if hints := [x["name"] for x in found.get("security", ()) if x["kind"] != "secret"]:
        out.append(f"- {T('Neue Routen und Abhängigkeiten')}: {_some(hints)}")
    if specs := [p for p in data["files"] if p.rsplit("/", 1)[-1].lower() == "specs.md"]:
        out.append(f"- {T('Geänderte Spec, bitte selbst lesen')}: {_some(specs)}")
    models = data["models"]
    out.append(f"- {T('Modelle')}: fast {models['fast']}, complex {models['complex']} · {data['tokens']} Tokens")
    rate = data["rate"]
    if rate["planted"] >= ENOUGH:
        low, high = span(rate["found"], rate["planted"])
        out.append(f"- {T('Trefferquote über alle Läufe: {0} bis {1} %, aus {2} versteckten Fehlern', low, high, rate['planted'])}")
    return [*out, ""]


def _open(data: dict) -> list[str]:
    if not data["not_checked"]:
        return []
    return [f"**{T('Nicht geprüft')}**", "", *(f"- {x['what']}: {x['reason']}" for x in data["not_checked"]), ""]


def clean(value):
    """Nothing that looks like a key gets into a report either (S25)."""
    if isinstance(value, str):
        return facts.redact(value)
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return [clean(v) for v in value] if isinstance(value, (list, tuple)) else value
