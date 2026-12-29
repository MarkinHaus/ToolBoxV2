"""The one place where a CLI tool is attached to the ToolBox: contract, finding, loading (specs.md)."""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import re
from dataclasses import dataclass, field
from typing import Callable
from ..lang import N_, T


class ToolError(Exception):
    """Something expected went wrong; the text is for the person."""


@dataclass(frozen=True)
class Row:
    id: str
    cells: tuple[str, ...]
    state: str = ""            # "", "ok", "warn", "error", "off"
    opens: bool = False        # Enter opens page(path + (id,))


@dataclass(frozen=True)
class Page:
    title: str
    columns: tuple[str, ...] = ()
    rows: tuple[Row, ...] = ()
    text: str | None = None    # detail text instead of rows
    note: str = ""
    total: int | None = None   # rows may be cut to the asked limit


@dataclass(frozen=True)
class Goto:
    """Result of an action: open this page of the tool."""
    path: tuple[str, ...]


@dataclass(frozen=True)
class Command:
    """Result of an action: run `tb <argv>`; as a job, or in the terminal when the output holds a secret."""
    argv: tuple[str, ...]
    env: dict = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class Action:
    key: str
    label: str
    run: Callable              # run(path, row_id, **values) -> str | Goto | Command; raises ToolError
    fields: tuple[dict, ...] = ()
    admin: bool = False
    confirm: str | None = None      # text to type; "{id}" is the row
    needs_row: bool = True
    values: Callable | None = None  # values(path, row_id) -> what the form starts with


class Tool:
    title = ""                 # title and group: marked with N_(), translated where they are shown
    group = N_("Weitere")
    feature: str | None = None
    needs_app = False
    live: float | None = None
    secret_output: frozenset[str] = frozenset()

    def parser(self) -> argparse.ArgumentParser | None:
        return None

    def main(self, argv: list[str]) -> int:
        raise ToolError(T("{0}: kein Text-Befehl", T(self.title)))

    def page(self, path: tuple[str, ...], query: str, limit: int) -> Page | None:
        return None

    def actions(self, path: tuple[str, ...]) -> tuple[Action, ...]:
        return ()


def names() -> list[str]:
    from . import tools
    return sorted({m.name.replace("_", "-") for m in pkgutil.iter_modules(tools.__path__) if m.name[0] != "_"})


def load(name: str) -> Tool:
    if name not in names():
        raise ToolError(T("Das Werkzeug {0!r} gibt es nicht", name))
    try:
        module = importlib.import_module(f"{__name__}.tools.{name.replace('-', '_')}")
    except (Exception, SystemExit) as e:   # one broken file must not take `tb` down; the reason is shown
        raise ToolError(f"{name}: {type(e).__name__}: {e}") from e
    tool = getattr(module, "TOOL", None)
    if not isinstance(tool, Tool):
        raise ToolError(T("{0}: TOOL fehlt oder ist kein Tool", name))
    keys = [a.key for a in tool.actions(())]
    if bad := [k for k in keys if keys.count(k) > 1 or not re.fullmatch("[a-z0-9]", k)]:
        raise ToolError(T("{0}: Taste {1!r} ist doppelt oder vergeben", name, bad[0]))
    return tool


def as_text(page: Page) -> str:
    out = [page.title]
    if page.text is not None:
        out.append(page.text)
    rows = [page.columns, *(r.cells for r in page.rows)] if page.columns else [r.cells for r in page.rows]
    wide = [max(len(r[i]) for r in rows if i < len(r)) for i in range(max(map(len, rows), default=0))]
    out += ["  ".join(c.ljust(w) for c, w in zip(r, wide)).rstrip() for r in rows]
    if page.total is not None and page.total > len(page.rows):
        out.append(T("{0} von {1}", len(page.rows), page.total))
    return "\n".join([*out, *([page.note] if page.note else [])])
