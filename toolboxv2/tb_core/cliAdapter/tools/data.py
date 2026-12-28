"""tb data: the encrypted store, namespace by namespace."""
from __future__ import annotations

import hashlib
import json

from ...lang import N_, T
from .. import Action, Command, Page, Row, Tool, ToolError
from ..guard import MASK, is_secret

CONFLICTS, CUT = "konflikte", 200_000


def _store():
    from toolboxv2.tb_data import DataError, open_store
    from toolboxv2.tb_data.cli import default_app_id
    try:
        return open_store(default_app_id())
    except DataError as e:
        raise ToolError(str(e)) from e


def _kind(raw):
    """(kind, text or None)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return T("Datei"), None
    if "\0" in text:
        return T("Datei"), None
    try:
        json.loads(text)
        return "JSON", text
    except ValueError:
        return "Text", text


def _size(n):
    return f"{n} B" if n < 1024 else f"{n / 1024:.1f} KB" if n < 1 << 20 else f"{n / (1 << 20):.1f} MB"


def _rev(raw):
    return hashlib.sha256(raw).hexdigest()


class Data(Tool):
    title, group = N_("Daten"), N_("Konfiguration & Daten")
    secret_output = frozenset({"export", "rekey"})

    def parser(self):
        from toolboxv2.tb_data.cli import _parser
        return _parser()

    def main(self, argv):
        from toolboxv2.tb_data.cli import main
        return main(argv)

    def _ns(self, path):
        if not path:
            raise ToolError(T("Öffne zuerst einen Namespace"))
        try:
            return _store().namespace(path[0])
        except ValueError as e:
            raise ToolError(str(e)) from e

    def _get(self, path, key):
        raw = self._ns(path).get(key)
        if raw is None:
            raise ToolError(T("{0!r} gibt es nicht (mehr)", key))
        return raw

    def page(self, path, query, limit):
        store = _store()
        if len(path) == 2:
            return self._value(path)
        words = query.lower().split()

        def cut(ids):
            ids = [i for i in ids if all(w in i.lower() for w in words)]
            return ids[:limit], len(ids)
        if not path:
            st = store.status()
            found, total = cut(sorted(st["namespaces"]))
            rows = [Row(n, (n, str(len(store.namespace(n).list()))), opens=True) for n in found]
            if n := len(store.conflicts()):
                rows.append(Row(CONFLICTS, (T("Konflikte"), str(n)), "warn", True))
            return Page(T("Daten"), ("Namespace", T("Schlüssel")), tuple(rows), total=total,
                        note=" · ".join(f"{k}: {v}" for k, v in st.items() if k != "namespaces"))
        if path[0] == CONFLICTS:
            rows = [Row(f"{c['ns']}/{c['copy_key']}", (c["ns"], c["key"], c["copy_key"]), "warn") for c in store.conflicts()]
            return Page(T("Konflikte"), ("Namespace", T("gültig"), T("Kopie")), tuple(rows[:limit]), total=len(rows))
        ns = self._ns(path)
        found, total = cut(sorted(ns.list()))
        raws = [(k, ns.get(k) or b"") for k in found]
        return Page(path[0], (T("Schlüssel"), T("Größe"), T("Art")),
                    tuple(Row(k, (k, _size(len(r)), _kind(r)[0]), opens=True) for k, r in raws), total=total)

    def _value(self, path, reveal=False):
        raw = self._get(path[:1], path[1])
        kind, text = _kind(raw)
        if is_secret(path[1]) and not reveal:
            return Page(path[1], text=MASK, note=T("v zeigt den Wert"))
        if text is None:
            text = raw[:256].hex(" ")
        elif kind == "JSON":
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        note = T("gekürzt, ganz sind es {0}", _size(len(raw))) if len(text) > CUT else kind
        return Page(path[1], text=text[:CUT], note=note)

    def _start(self, path, key):
        raw = self._get(path, key)
        kind, text = _kind(raw)
        if text is None:
            raise ToolError(T("Eine Datei lässt sich hier nicht ändern"))
        return {"value": "" if is_secret(key) else text, "rev": _rev(raw), "kind": kind}

    @staticmethod
    def _bytes(value, kind=None):
        try:
            return json.dumps(json.loads(value), ensure_ascii=False).encode()
        except ValueError as e:
            if kind == "JSON":
                raise ToolError(T("kein gültiges JSON: {0}", e)) from None
            return value.encode()

    def _change(self, path, key, value, check, kind=None):
        new = value.encode() if kind == "Text" else self._bytes(value, kind)

        def fn(old):
            check(old)
            return new
        self._ns(path).update(key, fn)
        return T("{0} gespeichert", key)

    def _edit(self, path, key, value, rev, kind=None):
        def check(old):
            if old is None or _rev(old) != rev:
                raise ToolError(T("{0!r} wurde inzwischen geändert. Öffne ihn neu", key))
        return self._change(path, key, value, check, kind)

    def _new(self, path, _, key, value):
        def check(old):
            if old is not None:
                raise ToolError(T("{0!r} gibt es schon", key))
        return self._change(path, key, value, check)

    def _delete(self, path, key):
        if not self._ns(path).delete(key):
            raise ToolError(T("{0!r} gibt es nicht (mehr)", key))
        return T("{0} gelöscht", key)

    def actions(self, path):
        text = lambda dest, help, **k: {"dest": dest, "kind": "text", "help": help, "required": True, **k}   # noqa: E731
        reveal = Action("v", T("zeigen"), lambda p, r: self._value((p[0], r or p[1]), True).text, needs_row=False)
        if path and path[0] == CONFLICTS:
            return (Action("k", T("verwerfen"), lambda p, r: T("{0} verworfen", _store().drop_conflicts()), admin=True,
                           confirm=T("verwerfen"), needs_row=False),)
        if len(path) == 1:
            return (Action("n", T("neu"), self._new, (text("key", T("Schlüssel")), text("value", T("Wert (JSON oder Text)"))),
                           needs_row=False),
                    Action("e", T("ändern"), self._edit, (text("value", T("Wert")),), values=self._start),
                    Action("d", T("löschen"), self._delete, admin=True, confirm="{id}"), reveal)
        if path:
            return (reveal,)
        return (Action("x", T("exportieren"), lambda p, r, target: Command(("data", "export", target)),
                       (text("target", T("Datei")),), needs_row=False),
                Action("i", T("importieren"), lambda p, r, source, key: Command(
                    ("data", "import", source, "--key-env", "TB_PACKAGE_KEY"), {"TB_PACKAGE_KEY": key}),
                       (text("source", T("Datei")), text("key", T("Paketschlüssel"), secret=True)), needs_row=False))


TOOL = Data()
