"""tb manifest: the settings file, section by section."""
from __future__ import annotations

import json
import sys

from ...lang import N_, T
from .. import Action, Command, Goto, Page, Row, Tool, ToolError
from ..guard import MASK, is_secret

FEATURES, CHECK = "features", "pruefen"


def _models():
    """(model of the values that apply, raw file). Unreadable: ToolError with the reason."""
    from toolboxv2.tb_manifest import ManifestError, manifest_file
    from toolboxv2.tb_manifest.loader import build_manifest, read_raw
    path = manifest_file()
    try:
        raw = read_raw(path) if path.exists() else {}
        return build_manifest(raw, str(path)), raw
    except ManifestError as e:
        raise ToolError(str(e)) from e


def _flat(model, prefix=""):
    """(dotted key, value, field) for every single value of a section."""
    from pydantic import BaseModel
    for name, info in type(model).model_fields.items():
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            yield from _flat(value, f"{prefix}{name}.")
        else:
            yield prefix + name, value, info


def _raw(raw, dotted):
    for k in dotted.split("."):
        if not isinstance(raw, dict) or k not in raw:
            return None
        raw = raw[k]
    return raw


def _show(value):
    value = getattr(value, "value", value)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _kind(info):
    return getattr(info.annotation, "__name__", str(info.annotation)).replace("typing.", "")


def _cut(rows, query, limit):
    rows = [r for r in rows if all(w in " ".join((r.id, *r.cells)).lower() for w in query.lower().split())]
    return tuple(rows[:limit]), len(rows)


class Manifest(Tool):
    title, group = "Manifest", N_("Konfiguration & Daten")
    secret_output = frozenset({"show"})

    def parser(self):
        from toolboxv2.utils.clis.manifest_cli import create_parser
        return create_parser()

    def main(self, argv):
        from toolboxv2.utils.clis.manifest_cli import cli_manifest_main
        old, sys.argv = sys.argv, ["tb manifest", *argv]
        try:
            return cli_manifest_main() or 0
        finally:
            sys.argv = old

    def page(self, path, query, limit):
        if path == (FEATURES,):
            rows, title = self._features(), "Features"
        elif path == (CHECK,):
            rows, title = self._messages(), T("Prüfung")
        elif path:
            rows, title = self._values(path[0]), path[0]
        else:
            rows, title = self._sections(), "Manifest"
        rows, total = _cut(rows, query, limit)
        columns = {"Manifest": (T("Abschnitt"), T("Werte")), "Features": ("Feature", T("Zustand"), "Version", T("Hinweis")),
                   T("Prüfung"): (T("Meldung"),)}.get(title, (T("Schlüssel"), T("Wert"), T("Art"), T("Herkunft")))
        return Page(title, columns, rows, total=total)

    def _sections(self):
        from pydantic import BaseModel
        model, _ = _models()
        for name in type(model).model_fields:
            if name == FEATURES:
                yield Row(FEATURES, ("Features", T("an / aus")), opens=True)
            elif isinstance(getattr(model, name), BaseModel):
                yield Row(name, (name, str(len(list(_flat(getattr(model, name)))))), opens=True)

    def _section(self, name):
        model, raw = _models()
        section = getattr(model, name, None)
        if name == FEATURES or section is None or not hasattr(type(section), "model_fields"):
            raise ToolError(T("Den Abschnitt {0!r} gibt es nicht", name))
        return section, raw.get(name) or {}

    def _values(self, name):
        section, raw = self._section(name)
        for key, value, info in _flat(section):
            written, hidden = _raw(raw, key), is_secret(key) and value not in (None, "")
            origin = (T("Standard") if written is None else
                      str(written) if isinstance(written, str) and "${" in written and not hidden else T("Datei"))
            yield Row(key, (key, MASK if hidden else _show(value), _kind(info), origin))

    def _features(self):
        from toolboxv2.tb_core.localUI.commands import features
        _, raw = _models()
        for name, f in sorted(features().items()):
            told = _raw(raw, f"features.{name}.enabled")
            differs = isinstance(told, bool) and told != f["enabled"]
            yield Row(name, (name, T("an") if f["enabled"] else T("aus"), str(f["version"]),
                             T("Manifest sagt {0}, das wirkt nicht", T("an") if told else T("aus")) if differs else ""),
                      "warn" if differs else "ok" if f["enabled"] else "off")

    def _messages(self):
        from toolboxv2.tb_manifest import validate
        ok, messages = validate(_models()[0])
        for i, m in enumerate(messages):
            yield Row(str(i), (m,), "error" if m.startswith("ERROR") else "warn")
        if not messages:
            yield Row("ok", (T("Keine Meldungen"),), "ok")

    def _field(self, path, key):
        if not path:
            raise ToolError(T("Öffne zuerst einen Abschnitt"))
        section, raw = self._section(path[0])
        found = next(((v, i) for k, v, i in _flat(section) if k == key), None)
        if found is None:
            raise ToolError(T("{0!r} gibt es in {1} nicht", key, path[0]))
        return (*found, _raw(raw, key))

    def _start(self, path, key):
        value, _, written = self._field(path, key)
        return {"value": "" if is_secret(key) else str(written) if isinstance(written, str) else _show(value)}

    def _edit(self, path, key, value):
        from pydantic import TypeAdapter, ValidationError

        from toolboxv2.tb_manifest import ManifestError, set_values
        _, info, _ = self._field(path, key)
        new = value
        if "${" not in value:
            adapter = TypeAdapter(info.annotation)
            tries = [value]
            try:
                tries.append(json.loads(value))
            except ValueError:
                tries.append([x.strip() for x in value.split(",") if x.strip()])
            for i, x in enumerate(tries):
                try:
                    new = adapter.dump_python(adapter.validate_python(x), mode="json")
                    break
                except ValidationError as e:
                    if i == len(tries) - 1:
                        raise ToolError(f"{key}: {e.errors()[0]['msg']}") from None
        try:
            set_values({f"{path[0]}.{key}": new})
        except ManifestError as e:
            raise ToolError(str(e)) from e
        return T("{0}.{1} gespeichert", path[0], key)

    def _switch(self, path, name):
        from toolboxv2.tb_core.localUI.commands import features
        f = features().get(name)
        if f is None:
            raise ToolError(T("Das Feature {0!r} gibt es nicht", name))
        return Command(("manifest", "disable" if f["enabled"] else "enable", name))

    def actions(self, path):
        general = (Action("p", T("prüfen"), lambda p, r: Goto((CHECK,)), needs_row=False),
                   Action("a", T("anwenden"), lambda p, r: Command(("manifest", "apply", "--dry-run")), needs_row=False))
        if path == (FEATURES,):
            return (Action("x", T("an/aus"), self._switch), *general)
        if path and path != (CHECK,):
            return (Action("e", T("ändern"), self._edit, ({"dest": "value", "kind": "text", "help": T("Neuer Wert")},),
                           values=self._start),
                    Action("v", T("zeigen"), lambda p, r: _show(self._field(p, r)[0])), *general)
        return general


TOOL = Manifest()
