"""Hidden errors: does agent A find what we know is wrong? They exist only in his copy (specs §7)."""
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from toolboxv2.mods.isaa.extras.review import facts
from toolboxv2.mods.isaa.extras.review.proof import NO_COMMAND, Judge, _inside

NEAR = 2                                                        # lines between a suspicion and the error it means
MANY = 1000                                                     # changed lines from which more are hidden


@dataclass
class Seed:
    kind: str
    file: str
    before: str
    after: str
    line: int                                                   # in the clean state
    found: bool = False


class Planter:
    """Takes the proposals of agent C and checks each one at once."""

    def __init__(self, judge: Judge, lines: int):
        self.judge, self.seeds = judge, []
        self.left = {"spec": 3, "security": 2} if lines > MANY else {"spec": 2, "security": 1}
        self.homes = {facts.component(p) for p in judge.files}
        self.lock = threading.Lock()

    def plant(self, kind: str, file: str, before: str, after: str, check: str) -> str:
        with self.lock:
            if kind not in self.left:
                return "Error: kind is spec or security"
            if not self.left[kind]:
                return f"Error: enough of kind {kind}"
            if facts.is_test(file) or not file.endswith((".py", ".js", ".ts", ".html")) or not _inside(self.judge.new, file):
                return "Error: file must be a source file in new/, no test, written like toolboxv2/mods/X/y.py"
            if facts.component(file) not in self.homes:
                return f"Error: stay in the parts that were changed: {', '.join(sorted(self.homes))}"
            source = facts.text(self.judge.new, file)
            if not before or source.count(before) != 1:
                return f"Error: old must occur exactly once in {file}, it occurs {source.count(before) if before else 0} times"
            if before == after or any(s.file == file and (before in s.before or s.before in before) for s in self.seeds):
                return "Error: nothing changes, or another error is there already"
            box = self.judge.program.box("seed")
            try:
                good, out = box.run(check)
                box.write("new", file, source.replace(before, after))
                bad, _ = box.run(check)
            finally:
                box.close()
            if good:
                return f"Error: check must end with 0 while everything is right, it ends with {good}: {out.strip()[-300:]}"
            if not bad or bad in NO_COMMAND:
                return "Error: check does not notice the error, it must not end with 0 when the error is in"
            self.left[kind] -= 1
            self.seeds.append(Seed(kind, file, before, after, source.count("\n", 0, source.index(before)) + 1))
            return "Accepted. Still to do: " + (", ".join(f"{n} {k}" for k, n in self.left.items() if n) or "nothing, you are done")

    def survivors(self) -> list[Seed] | None:
        """Those that no test notices (S39). None: the tests gave no result, so nobody knows."""
        judge = self.judge
        if not self.seeds or not judge.areas:
            return self.seeds
        if judge.red_now is None:
            return None

        def quiet(seeds):
            red = judge.with_change([(s.file, s.before, s.after) for s in seeds])
            return None if red is None else not red - judge.red_now
        all_quiet = quiet(self.seeds)
        if all_quiet or all_quiet is None:
            return self.seeds if all_quiet else None
        return [s for s in self.seeds if quiet([s])] if len(self.seeds) > 1 else []


def copy_with(seeds: list[Seed], new: Path, target: Path) -> Path:
    shutil.copytree(new, target, symlinks=True)
    for s in seeds:
        path = target / s.file
        path.write_bytes(path.read_bytes().decode("utf-8", "surrogateescape").replace(s.before, s.after, 1).encode("utf-8", "surrogateescape"))
    return target


def clean_line(seeds: list[Seed], file: str, line: int) -> int:
    """A line of the copy with the hidden errors -> the same one without them."""
    shift = 0
    for s in sorted((s for s in seeds if s.file == file), key=lambda s: s.line):
        more = s.after.count("\n") - s.before.count("\n")
        if line > s.line + shift + s.after.count("\n"):
            shift += more
    return max(1, line - shift)


def meant(seeds: list[Seed], file: str, line: int) -> Seed | None:
    """The hidden error that a suspicion points at (line in the clean state)."""
    near = [s for s in seeds if s.file == file and s.line - NEAR <= line <= s.line + s.before.count("\n") + NEAR]
    return min(near, key=lambda s: abs(s.line - line), default=None)
