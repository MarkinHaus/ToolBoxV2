"""What counts as a proof. The program checks it itself, never the agent (specs §6)."""
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from toolboxv2.mods.isaa.extras.review import facts
from toolboxv2.tb_core.lang import T

NO_COMMAND = {125, 126, 127}                                    # did not even start
FINISHED = {0, 1, 5}                                            # of pytest: green, red, nothing to run; others mean it broke off
SUMMARY = re.compile(r"\b\d+ (passed|failed|errors?|skipped|deselected)\b|no tests ran")
RED = re.compile(r"^(?:SUB)?(?:FAILED|ERROR)(?:\[.*?\])? (?:\[.*?\] )?(\S+?\.py(?:::.+?)?)(?: - .*)?$", re.M)
COLOR = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class TestRun:
    red: set = field(default_factory=set)
    problem: str = ""                                           # why there is no result, or only a part of it


def run_tests(box, state: str, areas: list[str], full: bool, timeout: float, again=False) -> TestRun:
    """`tb --test` for these areas. again: only what failed the last time in this box."""
    command = f"python -m toolboxv2 --test {' '.join(areas)}{'' if full else ' --fast'}{' -- --lf' if again else ''}"
    code, out = box.run(command, state, timeout)
    out = COLOR.sub("", out)
    if code == 124:                                             # what was red until then counts
        return TestRun({m[1] for m in RED.finditer(out)}, T("nach {0} s nicht fertig", f"{timeout:.0f}"))
    if code not in FINISHED or "INTERNALERROR>" in out or not SUMMARY.search(out):
        return TestRun(problem=T("kein Ergebnis, Exit {0}: {1}", code, facts.redact(out.strip()[-300:])))
    return TestRun({m[1] for m in RED.finditer(out)})


def exists(root: Path, node: str) -> bool:
    """This state has a test of this name."""
    file, _, rest = node.partition("::")
    source = facts.text(root, file) if (root / file).is_file() else ""
    return bool(source) and (not rest or rest.rsplit("::", 1)[-1].split("[")[0] in source)


def run_only(box, state: str, root: Path, red: set[str], full: bool, timeout: float) -> TestRun:
    """Which of these tests are red in this state. Only they run, not everything a second time. root: the files of the state."""
    known = {x for x in red if exists(root, x)}
    if not known:
        return TestRun()
    box.write(state, ".pytest_cache/v/cache/lastfailed", json.dumps(dict.fromkeys(sorted(known), True)))
    run = run_tests(box, state, facts.areas(root, sorted({x.partition("::")[0] for x in known})), full, timeout, again=True)
    return TestRun({x for x in red if x in run.red or x.partition("::")[0] in run.red}, run.problem)    # a file that does not load: all of it


class Judge:
    """Checks for one review. program: the place where nothing but the program works."""

    def __init__(self, program, old: Path, new: Path, files: list[str], areas: list[str], full: bool, seconds: float):
        self.program, self.old, self.new, self.files = program, old, new, files
        self.areas, self.full, self.seconds = areas, full, seconds
        self.red_now: set[str] | None = None                    # red tests of `new`, None = not known
        self.lock = threading.Lock()                            # tests one after another

    def command(self, command: str) -> tuple[str, str]:
        """("proven" | "old" | "", what happened)"""
        if self.program is None:
            return "", T("ohne Ausführung nicht prüfbar")
        box = self.program.box("proof")
        try:
            (now, out), (before, _) = box.run(command, "new"), box.run(command, "old")
        finally:
            box.close()
        out = facts.redact(out.strip()[-600:])
        if now in NO_COMMAND and before in NO_COMMAND:
            return "", f"the command does not run (exit {now}): {out}"
        if now == 0:
            return "", "the command ends with 0 in new/, so it shows no error. It must end with 0 only when everything is right"
        if before != 0:
            return "old", f"the command fails in old/ too (exit {before}), so the change did not cause it: {out}"
        return "proven", T("alt Exit 0, neu Exit {0}", now)

    def quote(self, file: str, quote: str) -> tuple[str, str]:
        def flat(s):
            return " ".join(s.split())
        if len(flat(quote)) < 12:
            return "", "the quote is too short"
        for root in (self.old, self.new):
            if _inside(root, file) and flat(quote) in flat(facts.text(root, file)):
                return "proven", T("{0}: „{1}“", file, flat(quote)[:200])
        return "", f"this text is not in {file}. Copy it exactly"

    def way(self, path: str) -> tuple[str, str]:
        places = [x for x in re.split(r"[,;\s]+", path or "") if x]
        for x in places:
            file, _, line = x.rpartition(":")
            if not line.isdigit() or not _inside(self.new, file) or not 0 < int(line) <= len(facts.text(self.new, file).splitlines()):
                return "", f"{x} is no place in new/. Write file:line, file:line"
        return ("reasoned", " → ".join(places)) if places else ("", "path is empty. Write file:line, file:line")

    def gap(self, file: str, before: str, after: str) -> tuple[str, str]:
        """An error in the changed lines that no test notices (S35)."""
        source = facts.text(self.new, file) if _inside(self.new, file) else ""
        if not before or source.count(before) != 1:
            return "", f"find_text must occur exactly once in {file}, it occurs {source.count(before) if before else 0} times"
        if self.program is None or self.red_now is None or not self.areas:
            return "", T("die Tests liefen nicht")
        old = set(facts.text(self.old, file).splitlines())
        start = source.count("\n", 0, source.index(before))
        if not any(x.strip() and x not in old for x in source.splitlines()[start:start + before.count("\n") + 1]):
            return "", "this line was not changed. Take one that differs between old/ and new/"
        red = self.with_change([(file, before, after)])
        if red is None:
            return "", T("die Tests liefen nicht")
        if red - self.red_now:
            return "", f"a test notices it: {sorted(red - self.red_now)[0]}"
        return "proven", T("Fehler „{0}“ eingebaut, alle Tests blieben grün", after.strip()[:120])

    def with_change(self, changes: list[tuple[str, str, str]]) -> set[str] | None:
        """Red tests of `new` with these replacements, None = no result"""
        box = self.program.box("change")
        try:
            for file, before, after in changes:
                box.write("new", file, (box.read("new", file) or "").replace(before, after, 1))
            with self.lock:
                run = run_tests(box, "new", self.areas, self.full, self.seconds)
            return None if run.problem else run.red
        finally:
            box.close()


def _inside(root: Path, name: str) -> bool:
    """A file of this state; the name comes from a model."""
    path = (root / name).resolve()
    return bool(name) and path.is_file() and path.is_relative_to(root.resolve())


def key(kind: str, file: str, line: int, root: Path) -> str:
    """The same finding after lines have moved (S54)."""
    lines = facts.text(root, file).splitlines()
    shown = " ".join(lines[line - 1].split()) if 0 < line <= len(lines) else ""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"{kind}\n{file}\n{shown}").hex
