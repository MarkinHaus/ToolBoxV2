"""The screen: a stack of tool pages. Knows no tool by name (specs.md §2, cliAdapter/specs.md §5).

Everything a tool does runs in a thread of its own; the screen only draws what has arrived.
"""
import asyncio
import contextlib
import re
import shlex
import signal
import textwrap
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from prompt_toolkit.application import Application, in_terminal
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (BufferControl, ConditionalContainer, DynamicContainer, FormattedTextControl, HSplit,
                                   Layout, ScrollablePane, VSplit, Window)
from prompt_toolkit.layout.processors import BeforeInput, PasswordProcessor
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from ..lang import N_, T
from ..cliAdapter import Command, Goto, Page, Row, Tool, ToolError, guard
from ..localUI.problem import Problem

LIMIT, SLOW, LOG, THAT = 300, 0.2, N_("Log dieser Sitzung"), N_("Das")
# The 16 colours of the terminal, so its own light or dark theme decides; NO_COLOR switches them off (prompt_toolkit).
STYLE = {"head": "bold ansicyan", "ssh": "bold bg:ansiyellow fg:ansiblack", "dim": "ansibrightblack", "on": "reverse",
         "ok": "ansigreen", "warn": "ansiyellow", "error": "ansired", "off": "ansibrightblack", "title": "bold ansicyan",
         "key": "bold ansicyan", "command": "ansicyan", "function": "ansigreen", "flow": "ansimagenta", "mod": "ansiblue",
         "app": "ansiyellow", "tool": "bold ansimagenta"}
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


# ---------------------------------------------------------------- results only the CLI itself uses

@dataclass(frozen=True)
class Open:
    """Open a page of another tool."""
    tool: Tool
    path: tuple = ()


@dataclass(frozen=True)
class Foreground:
    """fn() gets the whole terminal and returns an exit code; then the menu is back."""
    fn: Callable
    hold: bool = True          # wait for Enter even when it went well


@dataclass(frozen=True)
class Home:
    """Back to the first page, with this search text."""
    text: str = ""
    message: str = ""


@dataclass(frozen=True)
class Clear:
    """Empty the screen: log, messages, what was typed."""


@dataclass(frozen=True)
class Quit:
    """End the CLI."""


class Confirm(ToolError):
    """The form has to ask for this line to be typed."""


@dataclass
class Form:
    title: str
    fields: tuple = ()
    values: dict = field(default_factory=dict)
    run: Callable = None               # run(values, typed line) -> like an action
    confirm: str | None = None
    all: bool = False                  # show every field at once, not only the required ones
    hint: str = ""


class Local(Tool):
    """A page of the CLI itself. Unlike a native tool it may keep state: a new one for every opening."""
    typing = False                     # letters search, they are no keys

    def head(self):
        """The first line, as text or [(style, text)]; empty: made from the title."""
        return ""

    def paint(self, row):
        """Styles of the cells of a row, for as many cells as there are."""
        return ()

    def clear(self):
        """Forget what is only shown, nothing that is stored."""

    def below(self):
        """[(style, text)] under the list."""
        return []

    def keys(self):
        """Key line; None: made from the actions."""
        return None

    def follow(self, path):
        """Stay at the end of a growing text."""
        return False

    def enter(self, path, row_id, whole=False, all=False):
        """Enter on a row that does not open; `whole`: with the whole terminal (F6); `all`: every field (Tab)."""
        return None


class Choice(Local):
    """One question: options are (text, fn() -> like an action); Esc changes nothing."""

    def __init__(self, title, question, *options):
        self.title, self.question, self.options = title, question, options

    def page(self, path, query, limit):
        return Page(self.title, rows=tuple(Row(str(n), (text,)) for n, (text, _) in enumerate(self.options)),
                    note=self.question)

    def keys(self):
        return [T("Enter auswählen"), T("Esc abbrechen")]

    def enter(self, path, row_id, whole=False, all=False):
        return self.options[int(row_id)][1]() if row_id else None


class Place:
    def __init__(self, tool, path=()):
        self.tool, self.path, self.text, self.searching = tool, tuple(path), "", getattr(tool, "typing", False)
        self.page, self.error, self.i, self.top, self.moved = None, False, 0, 0, False
        self.seq, self.since, self.fresh, self.at = 0, None, False, 0.0      # since: a new page is awaited
        self.owed, self.loading = 0, False      # steps down past the end while more rows are on their way
        self.message, self.style, self.then, self.busy, self.used = "", "", None, "", False

    @property
    def row(self):
        rows = self.page.rows if self.page else ()
        return rows[self.i] if self.i < len(rows) else None


def _clean(text):
    return _CONTROL.sub("", str(text).replace("\t", "    "))


def _cut(text, width):
    out, used = [], 0
    for c in text:
        used += get_cwidth(c)
        if used > width:
            break
        out.append(c)
    return "".join(out)


def _pad(text, width):
    text = _cut(text, width)
    return text + " " * (width - get_cwidth(text))


def _wrap(text, width):
    return [part for line in _clean(text).split("\n")
            for part in (textwrap.wrap(line, max(10, width), drop_whitespace=False, replace_whitespace=False) or [""])]


def flow(parts, width):
    """Key names side by side, as many lines as needed: none is ever cut."""
    lines = [""]
    for p in parts:
        joined = f"{lines[-1]} · {p}" if lines[-1] else p
        if get_cwidth(joined) > width and lines[-1]:
            lines.append(p)
        else:
            lines[-1] = joined
    return lines


class Screen:
    """start: the first page. run(argv, env): a Command of a tool -> result. admin(): may this person do it.

    veil(page): takes out what must not be named. device: shown on every page; ssh: coloured head line.
    log() -> (number of changes, entries) of output.py, already without what must not be named; wipe() empties it;
    away() -> text about an application that has been left, for the head line; leave() -> question before the end, or None.
    paused(): context in which a command has the terminal. output: the terminal, when stdout is caught.
    """

    def __init__(self, start, *, run, admin, veil=lambda p: p, device="", ssh=False, tools=None, failed=lambda e: None,
                 log=lambda: (0, ()), wipe=lambda: None, paused=contextlib.nullcontext, output=None,
                 away=lambda: "", leave=lambda: None):
        self.stack, self.run_command, self.admin, self.veil = [Place(start)], run, admin, veil
        self.device, self.ssh, self.failed, self.form, self.reveal, self.buffers = device, ssh, failed, None, False, {}
        self.line = Buffer(multiline=False, on_text_changed=self._typed)
        self.quiet, self.log, self.wipe, self.paused, self.broken = False, log, wipe, paused, ""
        self.away, self.leave = away, leave
        self.app = self._app(tools or {}, output)

    # ------------------------------------------------------------ state

    @property
    def place(self):
        return self.stack[-1]

    def _thread(self, work, done):
        """work() in a daemon thread, done(result, error) back in the loop: nothing here can hold up the end."""
        def go():
            try:
                got = work(), None
            except BaseException as e:      # shown on the page; SystemExit of a tool must not end the menu
                got = None, e
            try:
                self.loop.call_soon_threadsafe(done, *got)
            except RuntimeError:
                return                      # the menu has ended meanwhile
        threading.Thread(target=go, daemon=True).start()

    def _reason(self, e):
        if isinstance(e, (ToolError, Problem)):
            return str(e)
        self.failed(e)
        return T("Fehler: {0}: {1}", type(e).__name__, e)

    def load(self, p, fresh=True):
        """Reads the page again. fresh: the person waits for it; otherwise it is only an update."""
        p.seq += 1
        p.at = time.monotonic()
        if fresh:
            p.since = p.since or p.at
        seq, tool, path, text = p.seq, p.tool, p.path, p.text
        p.loading = True

        def done(page, error):
            if seq != p.seq:
                return
            p.loading, p.since, p.at = False, None, time.monotonic()
            if error:
                page = Page(p.page.title if p.page else T(tool.title), text=self._reason(error))
            self._show(p, page, bool(error))
            if p.then:
                then, p.then = p.then, None
                then()
            self.app.invalidate()
        self._thread(lambda: self.veil(tool.page(path, text, LIMIT)), done)

    def _show(self, p, page, error):
        """New content; the marker stays on its row, and the picture does not jump."""
        old, keep = p.row, not getattr(p.tool, "typing", False) or p.moved
        p.page, p.error = page, error
        if page.text is None and old and keep:
            at = next((n for n, r in enumerate(page.rows) if r.id == old.id), None)
            if at is not None:
                if p.top:
                    p.top = max(0, p.top + at - p.i)
                p.i = at
        p.i = max(0, min(p.i + p.owed, len(page.rows) - 1)) if page.text is None else 0
        if not getattr(p.tool, "incomplete", False):
            p.owed = 0

    def _typed(self, _):
        p = self.place
        if not self.quiet and self.line.text != p.text:
            p.text, p.i, p.top, p.moved, p.fresh, p.message = self.line.text, 0, 0, False, False, ""
            self.load(p)

    def _enter_place(self):
        """After every change of the page: search line, focus and a clean picture."""
        p = self.place
        self.quiet = True
        self.line.document = Document(p.text, len(p.text))
        self.quiet = False
        self._focus()
        self.app.renderer.clear()
        self.app.invalidate()

    def _focus(self):
        if self.form:
            return
        self.app.layout.focus(self.search if self.place.searching else self.body)

    def push(self, tool, path=(), base=None):
        self.form = None
        self.stack = (self.stack[:base] if base is not None else self.stack) + [Place(tool, path)]
        self.load(self.place)
        self._enter_place()

    def pop(self):
        self.stack.pop()
        self.load(self.place, fresh=False)
        self._enter_place()

    def say(self, text, style="", place=None):
        p = place or self.place
        p.message, p.style = _clean(text), style
        self.app.invalidate()

    # ------------------------------------------------------------ doing something

    def do(self, work, label="", form=None):
        """One action at a time per page, in a thread; its result decides what happens next."""
        p = self.place
        if p.busy:
            return self.say(T("{0} läuft noch", T(p.busy)))
        p.busy, p.used = label or THAT, True

        def done(result, error):
            p.busy = ""
            if isinstance(error, Confirm) and form is self.form and form:
                form.confirm = str(error)
                self._build(reveal=self.reveal, last=True)
            elif error:
                self.say(self._reason(error), "error", p)
            else:
                if form and form is self.form:
                    self.close_form()
                self.result(result, p)
            self.app.invalidate()
        self._thread(work, done)

    def clear(self):
        """Log, messages and search text; pages stay open."""
        self.wipe()
        for p in self.stack:
            p.message = ""
            if isinstance(p.tool, Local):
                p.tool.clear()
        if self.form is None and self.place.text:
            self.line.text = ""                 # reads the page again
        else:
            self.load(self.place, fresh=False)
        self.app.renderer.clear()
        self.app.invalidate()

    def quit(self):
        if isinstance(self.place.tool, Choice):
            return self.pop()
        if question := self.leave():
            self.push(question)
        else:
            self.app.exit(result=0)

    def result(self, r, p):
        if isinstance(p.tool, Choice) and p is self.place:      # answered: the page it was asked on is back
            self.pop()
            p = self.place
        if isinstance(r, Form):
            if p is self.place:
                self.form = r
                self._build(reveal=r.all)
        elif isinstance(r, Goto):
            if p is self.place:
                self.push(p.tool, r.path, base=len(self.stack) - bool(p.path))
        elif isinstance(r, Open):
            if p is self.place:
                self.push(r.tool, r.path)
        elif isinstance(r, Home):
            self.stack = self.stack[:1]
            self.place.text = r.text
            self.load(self.place)
            self._enter_place()
            self.say(r.message)
        elif isinstance(r, Clear):
            self.clear()
        elif isinstance(r, Quit):
            self.app.exit(result=0)
        elif isinstance(r, Command):
            self.do(lambda: self.run_command(r.argv, r.env))
        elif isinstance(r, Foreground):
            self.app.create_background_task(self._foreground(r, p))
        else:
            if getattr(p.tool, "typing", False) and r is not None:
                p.fresh = True
            if r:
                self.say(r, "", p)
            self.load(p, fresh=False)

    async def _foreground(self, r, p):
        async with in_terminal():
            before = signal.signal(signal.SIGINT, lambda *_: None)      # Ctrl+C belongs to the command, not to the menu
            try:
                with self.paused():
                    code = r.fn()
                    if (r.hold or code) and not getattr(code, "early", False):
                        print(T("\nExit-Code {0}", code) if code else "")
                        try:
                            input(T("Enter zurück zum Menü "))
                        except EOFError:
                            print()
            except (Exception, SystemExit) as e:        # a command that cannot start does not end the menu
                self.say(self._reason(e), "error", p)
            finally:
                signal.signal(signal.SIGINT, before)
        p.fresh = getattr(p.tool, "typing", False)
        self.load(p, fresh=False)
        self.app.renderer.clear()
        self.app.invalidate()

    def _row(self, fn):
        """fn(row id) for the marked row, once the list on the screen belongs to the text."""
        p = self.place
        if p.since:
            p.then = lambda: p is self.place and self._row(fn)
            return
        fn(p.row.id if p.row else None)

    def enter(self, whole=False, all=False):
        p = self.place
        p.message = ""
        if p.page and p.page.text is not None and not getattr(p.tool, "typing", False) and not p.since:
            return

        def go(row_id):
            if p.row and p.row.opens:
                if not (whole or all):
                    self.push(p.tool, (*p.path, row_id))
            elif isinstance(p.tool, Local) and not (p.searching and not p.tool.typing):
                more = {"whole": whole, "all": all, **({"text": p.text, "chosen": p.moved} if p.tool.typing else {})}
                self.do(lambda: p.tool.enter(p.path, row_id, **more))
            elif p.searching:
                p.searching = False
                self._focus()
        self._row(go)

    def action(self, key):
        p = self.place
        a = next((a for a in p.tool.actions(p.path) if a.key == key), None)
        if a is None:
            return
        p.message = ""

        def go(row_id):
            if a.needs_row and row_id is None:
                return self.say(T("{0}: keine Zeile gewählt", a.label), "error")

            def run(values, typed=None):
                return guard.run(p.tool, p.path, key, row_id, values, admin=not a.admin or self.admin(), confirm=typed)

            def first():
                if a.admin and not self.admin():
                    raise ToolError(T("{0}: dafür brauchst du Admin-Rechte. Anmelden: tb login", a.label))
                if not a.fields and a.confirm is None:
                    return run({})
                return Form(a.label + (f" · {row_id}" if a.needs_row else ""), a.fields,
                            a.values(p.path, row_id) if a.values else {}, run,
                            a.confirm and a.confirm.replace("{id}", str(row_id)))
            self.do(first, a.label)
        self._row(go)

    # ------------------------------------------------------------ forms

    def _build(self, reveal=False, last=False):
        """Input lines of the open form. Values that were typed stay."""
        f, old = self.form, {k: b.text for k, b in self.buffers.items()}
        same = getattr(self, "_built", None) is f
        self._built, self.reveal, self.buffers, rows, self.fields = f, reveal, {}, [], []
        wanted = [x for x in f.fields if x.get("required")]
        wanted += [x for x in f.fields if not x.get("required")] if reveal or not wanted and f.confirm is None else []
        if f.confirm is not None:
            wanted.append({"dest": "\0", "label": T("Bestätigung"), "required": True})
        room = min(28, max((len(self._label(x)) for x in wanted), default=8) + 2)
        for x in wanted:
            key = x.get("key") or x["dest"]
            start = f.values.get(key, x.get("default"))
            start = T("ja") if start is True else "" if start is None or start is False or x.get("secret") else str(start)
            text = old.get(key, start) if same else start
            buf = Buffer(multiline=False, document=Document(text, len(text)))
            self.buffers[key] = buf
            control = BufferControl(buf, input_processors=[PasswordProcessor()] if x.get("secret") else [])
            window = Window(control, height=1, style="class:field")
            self.fields.append((x, window))
            rows.append(VSplit([Window(FormattedTextControl(_pad(self._label(x), room)), width=room, height=1), window]))
        self.pane = ScrollablePane(HSplit(rows or [Window(height=1)]), show_scrollbar=False)
        if self.fields:
            empty = [w for x, w in self.fields if x.get("required") and not w.content.buffer.text]
            self.app.layout.focus(self.fields[-1][1] if last else (empty or [self.fields[0][1]])[0])
        self.app.renderer.clear()
        self.app.invalidate()

    @staticmethod
    def _label(x):
        name = x.get("label") or (max(x["flags"], key=len).lstrip("-") if x.get("flags") else x["dest"])
        return name + (T(" (Pflicht)") if x.get("required") else "")

    def _current(self):
        return next((n for n, (_, w) in enumerate(self.fields) if self.app.layout.has_focus(w)), 0)

    def _step(self, by):
        n = self._current()
        if by > 0 and not self.reveal and any(not x.get("required") for x in self.form.fields):
            self._build(reveal=True)
        if self.fields:
            self.app.layout.focus(self.fields[(n + by) % len(self.fields)][1])

    def submit(self):
        f, values, typed = self.form, dict(self.form.values), None
        for x, w in self.fields:
            text = w.content.buffer.text
            if x["dest"] == "\0":
                typed = text
                continue
            if x.get("required") and not text.strip():
                self.app.layout.focus(w)
                return self.say(T("{0} fehlt (Pflicht)", self._label(x).removesuffix(T(" (Pflicht)"))), "error")
            if x.get("kind") == "bool":
                text = text.strip().lower() in ("ja", "j", "an", "on", "true", "1", "yes", "y", "x")
            elif x.get("many"):
                try:
                    text = shlex.split(text)
                except ValueError:
                    return self.say(T("{0}: ein Anführungszeichen fehlt", self._label(x)), "error")
            values[x.get("key") or x["dest"]] = text
        self.place.message = ""
        self.do(lambda: f.run(values, typed), f.title, form=f)

    def close_form(self):
        self.form = None
        self._focus()
        self.app.renderer.clear()

    def _form_top(self):
        f, width = self.form, self.app.output.get_size().columns
        out = [("bold", _cut(_clean(f.title), width - 1) + "\n")]
        out += [("class:dim", _cut(x, width - 1) + "\n") for x in _wrap(f.hint, width - 1)[:8] if x]
        if f.confirm is not None:
            out.append(("class:warn", T("Zur Bestätigung eintippen: {0}\n", _clean(f.confirm))))
        return out + [("", "\n")]

    def _form_help(self):
        x = self.fields[self._current()][0] if self.fields else {}
        choices = T("eines von: {0}", ', '.join(x['choices'])) if x.get("choices") else ""
        text = " · ".join(t for t in (_clean(x.get("help") or ""), choices,
                                      T("ja oder leer") if x.get("kind") == "bool" else "",
                                      T("bleibt verdeckt") if x.get("secret") else "") if t)
        return [("class:dim", "\n" + _cut(text, self.app.output.get_size().columns - 1))]

    # ------------------------------------------------------------ drawing

    def _safe(self, draw, broken):
        """A fault while drawing becomes a line on the page; drawn again and again it is reported once."""
        def safe():
            try:
                return draw()
            except Exception as e:
                text = T("Fehler: {0}: {1}", type(e).__name__, e)
                if text != self.broken:
                    self.broken = text
                    self.failed(e)
                return broken(_clean(text))
        return safe

    def _crash(self, loop, context):
        """Faults in keys and callbacks: told on the page, the menu goes on."""
        e = context.get("exception")
        self.say(self._reason(e) if isinstance(e, Exception) else T("Fehler: {0}", context.get('message')), "error")

    def _head(self):
        p, size = self.place, self.app.output.get_size()
        text, away = p.tool.head() if isinstance(p.tool, Local) else "", _cut(_clean(self.away()), size.columns // 2)
        if text and not isinstance(text, str):
            whole = _clean("".join(t for _, t in text))
            if not self.ssh and get_cwidth(whole) + get_cwidth(away) <= size.columns:
                return [(f"class:{s}" if s else "", _clean(t)) for s, t in text] + [("class:warn", away)]
            text = whole
        if not text:
            text = " · ".join(x for x in ("ToolBox", self.device, "SSH" if self.ssh else "",
                                          p.page.title if p.page else T(p.tool.title)) if x)
        room = size.columns - get_cwidth(away)
        text = _cut(_clean(text), room)
        return [("class:ssh" if self.ssh else "class:head", text), ("class:warn", away), ("", _pad("", room - get_cwidth(text)))]

    def _keys(self):
        p, width = self.place, self.app.output.get_size().columns - 1
        if self.form:
            more = not self.reveal and any(not x.get("required") for x in self.form.fields)
            parts = [T("Enter ausführen"), "Tab " + (T("alle Felder") if more else T("nächstes Feld")),
                     T("Esc abbrechen")]
        elif p.page is None:
            parts = [T("Esc zurück")]
        elif isinstance(p.tool, Local) and p.tool.keys() is not None:
            parts = p.tool.keys()
        else:
            parts = [f"{a.key} {a.label}" for a in p.tool.actions(p.path)]
            text = p.page is not None and p.page.text is not None
            parts = [T("↑↓ blättern") if text else T("Enter öffnen"), *parts, *([] if text else [T("/ suchen")]),
                     T("Esc zurück")]
        return flow(parts, width)

    def _key_line(self):
        out = []
        for line in self._keys():
            for n, part in enumerate(line.split(" · ")):
                key, _, label = part.partition(" ")
                out += [("class:dim", " · " if n else ""), ("class:key", key), ("class:dim", f" {label}" if label else "")]
            out.append(("", "\n"))
        return out[:-1]

    def _strip(self):
        """The newest log entries, always at the same place under the page. -> [(style, text)]"""
        size, entries = self.app.output.get_size(), self.log()[1]
        if not entries or self.form or self.place.tool.title == LOG:
            return []
        width, shown = size.columns - 1, entries[-(3 if size.rows >= 24 else 1):]
        title = T("── Log ({0}) · F9 alles · Strg+L leeren ", len(entries))
        return [("class:dim", _pad(title + "─" * max(0, width - get_cwidth(title)), width))] + [
            (f"class:{e.style}", _cut(f"{e.at} {e.text}", width)) for e in shown]

    def _message(self):
        p, size = self.place, self.app.output.get_size()
        if p.message:
            lines, room = _wrap(p.message, size.columns - 2), max(3, size.rows // 3)
            return p.style, lines[:room] + (["…"] if len(lines) > room else [])
        now = time.monotonic()
        if p.since and now - p.since > SLOW and p.page is not None:
            return "dim", [T("lädt …")]
        if p.busy and p.busy != THAT:
            return "dim", [f"{p.busy} …"]
        return "", []

    def _room(self):
        size = self.app.output.get_size()
        return max(3, size.rows - 2 - self.place.searching - len(self._message()[1]) - len(self._keys()) - 1
                   - len(self._strip()))

    def _body(self):
        p, size = self.place, self.app.output.get_size()
        width, room = size.columns, self._room()
        if p.page is None:
            return [("class:dim", T("lädt …") if p.since and time.monotonic() - p.since > SLOW else "")]
        if p.page.text is not None:
            return self._text(p, width, room)
        below = p.tool.below() if isinstance(p.tool, Local) else []
        note = _wrap(p.page.note, width - 2)[:4] if p.page.note else []
        room = max(3, room - len(below) - len(note) - bool(p.page.columns) - 1)
        rows = p.page.rows
        p.top = min(max(p.top, p.i - room + 1), p.i, max(0, len(rows) - room))
        shown = rows[p.top:p.top + room]
        cells = [[_clean(c).replace("\n", " ") for c in r.cells] for r in shown]
        table = [list(p.page.columns), *cells] if p.page.columns else cells
        wide = [min(44, max((get_cwidth(r[n]) for r in table if n < len(r)), default=0))
                for n in range(max(map(len, table), default=0))]

        def line(row):
            text = "  ".join(_pad(c, wide[n]) if n < len(row) - 1 else c for n, c in enumerate(row))
            return _cut(text.rstrip(), width - 3)

        def painted(row, styles):
            """The same line, cell by cell."""
            text, parts, at = line(row), [], 0
            for n, style in enumerate(styles[:len(row)]):
                end = len(text) if n == len(row) - 1 else at + len(_pad(row[n], wide[n])) + 2
                parts.append((f"class:{style}" if style else "", text[at:end]))
                at = end
            return [*parts, ("", text[at:] + "\n")]
        out = []
        if p.page.columns:
            out.append(("class:title", "  " + line(p.page.columns) + "\n"))
        for n, (r, c) in enumerate(zip(shown, cells), p.top):
            on = n == p.i
            styles = p.tool.paint(r) if isinstance(p.tool, Local) and not on and not r.state else ()
            if styles:
                out += [("", "  "), *painted(c, styles)]
                continue
            out.append((" ".join([f"class:{r.state}" if r.state else "", "class:on" if on else ""]),
                        ("❯ " if on else "  ") + line(c) + "\n"))
        total = max(p.page.total or 0, len(rows))
        if total > len(shown):
            out.append(("class:dim", T("  {0} bis {1} von {2}\n", p.top + 1, p.top + len(shown), total)))
        if not rows and not note:
            out.append(("class:dim", T("  Nichts gefunden\n") if p.text else T("  Noch nichts da\n")))
        out += [("class:dim", x + "\n") for x in note]
        return out + [(f"class:{s}" if s else "", _cut(_clean(t), width - 1) + "\n") for s, t in below]

    def _text(self, p, width, room):
        lines = _wrap(p.page.text, width - 1) + ([""] + _wrap(p.page.note, width - 1) if p.page.note else [])
        last = max(0, len(lines) - room)
        if not p.moved and isinstance(p.tool, Local) and p.tool.follow(p.path):
            p.top = last
        p.top = max(0, min(p.top, last))
        return [("class:error" if p.error else "", "\n".join(lines[p.top:p.top + room]))]

    # ------------------------------------------------------------ keys and layout

    def _app(self, tools, output):
        busy_form = Condition(lambda: self.form is not None)
        typing = Condition(lambda: self.form is None and self.place.searching)
        start = Condition(lambda: self.form is None and getattr(self.place.tool, "typing", False))
        listing = ~busy_form & ~typing
        kb = KeyBindings()

        def move(by):
            p = self.place
            p.message, p.moved = "", True
            if p.page is not None and p.page.text is not None:
                p.top = max(0, p.top + by)
                if by > 0 and isinstance(p.tool, Local) and p.tool.follow(p.path):
                    self._text(p, self.app.output.get_size().columns, self._room())
                    size = len(_wrap(p.page.text, self.app.output.get_size().columns - 1))
                    p.moved = p.top + self._room() < size
            elif p.page is not None:
                last = max(0, len(p.page.rows) - 1)
                if getattr(p.tool, "incomplete", False):
                    p.owed = max(0, p.i + by - last)
                p.i = max(0, min(last, p.i + by))
        for key, by in (("up", -1), ("down", 1), ("pageup", -10), ("pagedown", 10)):
            kb.add(key, filter=~busy_form)(lambda e, by=by: move(by))
        kb.add("home", filter=listing)(lambda e: move(-10**9))
        kb.add("end", filter=listing)(lambda e: move(10**9))
        for key, by in (("tab", 1), ("down", 1), ("s-tab", -1), ("up", -1)):
            kb.add(key, filter=busy_form)(lambda e, by=by: self._step(by))
        kb.add("enter", filter=busy_form)(lambda e: self.submit())
        kb.add("enter", filter=~busy_form)(lambda e: self.enter())
        kb.add("tab", filter=start)(lambda e: self.enter(all=True))
        kb.add("delete", filter=listing)(lambda e: self.action("x") if isinstance(self.place.tool, Local) else None)

        @kb.add("escape")
        def _(e):
            p = self.place
            if self.form:
                p.message = ""
                self.close_form()
            elif p.searching and not getattr(p.tool, "typing", False):
                p.searching = False
                self.line.text = ""
                self._focus()
            elif p.text:
                self.line.text = ""
            elif len(self.stack) > 1:
                self.pop()
            else:
                self.quit()
        kb.add("c-l")(lambda e: self.clear())
        kb.add("c-c")(lambda e: self.quit())
        kb.add("c-d")(lambda e: self.quit())

        @kb.add("/", filter=listing)
        def _(e):
            if self.place.page is None or self.place.page.text is None:
                self.place.searching = True
                self._focus()

        @kb.add(Keys.Any, filter=listing)
        def _(e):
            self.action(e.data)

        @kb.add(Keys.Any, filter=start & Condition(lambda: self.place.fresh))
        def _(e):
            self.line.text = ""             # the last command has started: a new word begins
            self.line.insert_text(e.data)

        @kb.add("+", filter=start & Condition(lambda: not self.place.text.startswith("!")))
        def _(e):
            self._row(lambda row_id: self.do(lambda: self.place.tool.pin(row_id)))
        for n, make in tools.items():
            def go(e, make=make):
                if self.form:
                    self.close_form()
                make(self)
            kb.add(f"f{n}")(go)
            kb.add("escape", str(n))(go)

        self.search = Window(BufferControl(self.line, input_processors=[BeforeInput("> ", "class:key")]), height=1)
        broken = lambda text: [("class:error", text)]       # noqa: E731
        self.body = Window(FormattedTextControl(self._safe(self._body, broken), focusable=True, show_cursor=False),
                           wrap_lines=False, always_hide_cursor=True)
        self.pane = Window()
        form = HSplit([Window(FormattedTextControl(self._form_top), dont_extend_height=True),
                       DynamicContainer(lambda: self.pane),
                       Window(FormattedTextControl(self._form_help), height=2)])
        lines = lambda get, style: Window(FormattedTextControl(lambda: [(style(), "\n".join(get()))]),      # noqa: E731
                                          height=lambda: len(get()), dont_extend_height=True)
        message = ConditionalContainer(
            lines(lambda: self._message()[1], lambda: f"class:{self._message()[0]}" if self._message()[0] else ""),
            Condition(lambda: bool(self._message()[1])))
        strip = Window(FormattedTextControl(lambda: [x for s, t in self._strip() for x in ((s, t), ("", "\n"))][:-1]),
                       height=lambda: len(self._strip()), dont_extend_height=True)
        head = self._safe(self._head, broken)
        layout = Layout(HSplit([
            Window(FormattedTextControl(head), height=1),
            ConditionalContainer(self.search, typing),
            Window(height=1),
            ConditionalContainer(form, busy_form), ConditionalContainer(self.body, ~busy_form),
            message,
            ConditionalContainer(strip, Condition(lambda: bool(self._strip()))),
            Window(FormattedTextControl(self._key_line), height=lambda: len(self._keys()), dont_extend_height=True)]),
            focused_element=self.search if self.place.searching else self.body)
        app = Application(layout=layout, key_bindings=kb, full_screen=True, mouse_support=False, style=Style.from_dict(STYLE),
                          output=output)
        app.ttimeoutlen, app.timeoutlen = 0.05, 0.08      # Esc alone at once, Alt+2 still one key
        return app

    async def _tick(self):
        """Pages that change by themselves, and "lädt …" after a moment."""
        logged = away = 0
        while True:
            await asyncio.sleep(0.2)
            p = self.place
            if (self.log()[0], self.away()) != (logged, away):
                logged, away = self.log()[0], self.away()
                self.app.invalidate()
            if p.tool.live and not p.loading and time.monotonic() - p.at >= p.tool.live and not self.form:
                self.load(p, fresh=False)
            if p.since or p.busy:
                self.app.invalidate()

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.loop.set_exception_handler(self._crash)
        first = self.stack[0]
        self._show(first, self.veil(first.tool.page((), "", LIMIT)), False)     # must be cheap: it is the first picture
        for p in self.stack[1:]:
            self.load(p)
        tick = asyncio.create_task(self._tick())
        try:
            return await self.app.run_async(handle_sigint=False, set_exception_handler=False)
        finally:
            tick.cancel()
