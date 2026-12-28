"""While the screen is open: whatever this process prints or logs becomes an entry, never text across the picture.

Threads of mods, progress bars and the logger all write to stdout or stderr. Both end in a pipe here; only the
screen itself keeps the terminal (specs.md §2, "Log").
"""
import io
import os
import re
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

KEEP, MORE = 500, 200
STYLES = {"CRITICAL": "error", "ERROR": "error", "WARNING": "warn"}
_ESCAPE = re.compile(r"\x1b(?:\[[0-9;?<>=]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|.)")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_RECORD = re.compile(r"(\d\d:\d\d:\d\d) (DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+\S+: (.*)")       # tb_logger.TERMINAL_FORMAT


@dataclass
class Entry:
    id: str
    at: str
    level: str
    text: str
    more: list = field(default_factory=list)        # indented lines and tracebacks that follow

    @property
    def style(self):
        return STYLES.get(self.level, "dim")


class Output:
    """`with Output() as out:` catches; `with out.paused():` gives the terminal to a command."""

    def __init__(self):
        self.entries, self.count, self._trace = deque(maxlen=KEEP), 0, False

    # ------------------------------------------------------------ catching

    def __enter__(self):
        read, write = os.pipe()
        self._old = sys.stdout, sys.stderr
        for s in self._old:
            s.flush()
        self.pipe = os.fdopen(write, "w", encoding="utf-8", errors="replace", buffering=1)
        if sys.platform == "win32":                 # the console belongs to handles there: only Python's own output
            self.terminal = sys.stdout
        else:
            self._fds = os.dup(1), os.dup(2)
            self.terminal = os.fdopen(os.dup(1), "w", encoding=sys.stdout.encoding, errors="replace")
        self._catch()
        threading.Thread(target=self._read, args=(read,), daemon=True).start()
        return self

    def __exit__(self, *_):
        self._release()

    def _catch(self):
        if sys.platform == "win32":
            sys.stdout = sys.stderr = self.pipe
        else:
            os.dup2(self.pipe.fileno(), 1)
            os.dup2(self.pipe.fileno(), 2)

    def _release(self):
        for s in (sys.stdout, sys.stderr):
            s.flush()
        if sys.platform == "win32":
            sys.stdout, sys.stderr = self._old
        else:
            os.dup2(self._fds[0], 1)
            os.dup2(self._fds[1], 2)

    @contextmanager
    def paused(self):
        self._release()
        try:
            yield
        finally:
            for s in (sys.stdout, sys.stderr):
                s.flush()
            self._catch()

    def _read(self, fd):
        with io.open(fd, encoding="utf-8", errors="replace", newline="") as f:
            for line in iter(f.readline, ""):       # newline="": \r of a progress bar stays part of the line
                if line.endswith("\r"):
                    continue                        # overwritten by what follows, as on a terminal
                try:
                    self.add(line)
                except Exception:                   # a line that cannot be read must not stop the reading
                    continue

    # ------------------------------------------------------------ entries

    def add(self, line):
        text = _CONTROL.sub("", _ESCAPE.sub("", line).rstrip("\r\n").rsplit("\r", 1)[-1].replace("\t", "    ")).rstrip()
        if not text.strip():
            return
        record = _RECORD.match(text)
        last = self.entries[-1] if self.entries else None
        trace = text.startswith(("Traceback (", "During handling of", "The above exception"))
        if last and not record and (trace or self._trace or text[0] == " "):
            self._trace = trace or self._trace and text[0] == " "       # its last line is not indented and ends it
            if len(last.more) < MORE:
                last.more.append(text)
            self.count += 1
            return
        self._trace = trace
        self.count += 1
        at, level, text = record.groups() if record else (time.strftime("%H:%M:%S"), "", text.strip())
        self.entries.append(Entry(str(self.count), at, level, text))

    def clear(self):
        self.entries.clear()
        self.count += 1
