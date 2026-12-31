"""python -m toolboxv2.mods.IsaaLoop new|check|start|status|pause|resume|stop|apply|ui: the processes behind module.py and web.py"""
import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from contextlib import suppress
from pathlib import Path

from toolboxv2.tb_core.lang import T

ERRORS = 1


_terminal = None


def say(*text) -> None:
    try:
        print(*text, file=_terminal or sys.stdout, flush=True)
    except OSError:                                     # the terminal is gone; there is still something to put away
        pass


def _quiet() -> Path:
    """Everything that isaa and its libraries print goes to a file; the terminal is for say()."""
    global _terminal
    from .loop import root
    log = root().parent / "log.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() and log.stat().st_size > 20 * 1024 ** 2:
        log.replace(log.with_suffix(".old.txt"))
    sys.stdout.flush()
    sys.stderr.flush()
    _terminal = os.fdopen(os.dup(1), "w", encoding=sys.stdout.encoding, errors="replace")
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    return log


def _ask(question: str) -> str:
    print(question, end="", file=_terminal or sys.stdout, flush=True)
    return sys.stdin.readline().strip().lower()


def _positive(kind):
    def number(text):
        if not 0 < (value := kind(text)) < float("inf"):
            raise ValueError
        return value
    number.__name__ = T("positive Zahl")                # argparse: "invalid ... value"
    return number


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m toolboxv2.mods.IsaaLoop",
                                description=T("Ein Agent verbessert ein Projekt Runde für Runde, ein festes Eval entscheidet."))
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, text, run=True):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        if run:
            s.add_argument("run", nargs="?", help=T("Name eines Laufs oder sein Anfang; ohne: der letzte"))
        else:
            s.add_argument("package", type=Path, help=T("Ordner mit agenttask.md, eval.py und env.yaml"))
            models(s)
        return s

    def models(s):
        s.add_argument("--model", default="", help=T("Modell für alles, anbieter/name; ohne: $FASTMODEL und $COMPLEXMODEL"))
        s.add_argument("--fast", default="", help=T("nur das Fast-Modell des Agents"))
        s.add_argument("--complex", default="", help=T("nur das Complex-Modell des Agents"))
    s = add("new", new, T("Paket im Gespräch anlegen oder an einem Entwurf weiterarbeiten"), run=False)
    s.add_argument("--source", type=Path, help=T("Projekt-Ordner; ohne: kein Projekt"))
    s.add_argument("--json", action="store_true", help=T("für Programme"))
    add("check", check, T("Paket und Rechner prüfen, nichts starten"), run=False)
    def limits(s):
        s.add_argument("--rounds", type=_positive(int), help=T("so viele Runden insgesamt, statt der Zahl aus dem Paket"))
        s.add_argument("--minutes", type=_positive(float), help=T("so lange darf eine Runde dauern, statt der Zeit aus dem Paket"))
    s = add("start", start, T("Ausgangsstand messen und loslegen; Strg+C pausiert"), run=False)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--with-changes", dest="changes", action="store_const", const=True,
                   help=T("Änderungen, die nicht committet sind, gehören zum Ausgangsstand"))
    g.add_argument("--only-committed", dest="changes", action="store_const", const=False,
                   help=T("Der Ausgangsstand ist der letzte Commit"))
    limits(s)
    add("status", status, T("Läufe zeigen")).add_argument("--json", action="store_true", help=T("für Programme"))
    add("pause", pause, T("Nach der laufenden Runde anhalten"))
    s = add("resume", resume, T("Nach der letzten fertigen Runde weitermachen; mit --rounds auch, wenn alle Runden gelaufen sind"))
    limits(s)
    models(s)
    add("stop", stop, T("Endgültig beenden, der beste Stand bleibt"))
    s = add("apply", apply, T("Den besten Stand übernehmen"))
    s.add_argument("--yes", action="store_true", help=T("nicht nachfragen"))
    s.add_argument("--to", type=Path, help=T("in einen neuen Ordner statt ins Projekt"))
    s = sub.add_parser("ui", help=T("Web-UI, nur auf diesem Rechner erreichbar"))
    s.set_defaults(fn=ui)
    s.add_argument("--port", type=int, default=8792)
    return p


def ui(a) -> int:
    from .web import serve
    serve(a.port, say)
    return 0


def _models(a, now: str = "") -> str:
    from .agent import choose_models
    try:
        return choose_models(a.model, a.fast, a.complex, now)
    except ValueError as e:
        from .loop import LoopError
        raise LoopError(str(e)) from None


def new(a) -> int:
    from .generator import talk
    from .package import command
    model = _models(a)

    lock = threading.Lock()                             # a tool may tell from a thread of its own

    def tell(**what):
        with lock:
            say(json.dumps(what, ensure_ascii=False))

    def ask(question, approval):
        if a.json:
            tell(ask=question, approval=approval)
        else:
            print(question, end="", file=_terminal, flush=True)
        line = sys.stdin.readline()
        return None if not line else json.loads(line).strip() if a.json else line.strip()
    out = {"say": lambda *t: tell(say=" ".join(map(str, t))), "note": lambda tool, **what: tell(step={"tool": tool, **what})} \
        if a.json else {"say": say}
    if not talk(a.package, a.source, model, ask=ask, **out):
        return ERRORS
    if a.json:
        tell(approved=True)
        return 0
    say(T("Freigegeben. Los geht es mit: {0}", command("start", a.package.expanduser().resolve(),
                                                       model if a.model or a.fast or a.complex else "")))
    return 0


def check(a) -> int:
    from . import loop, package
    p = package.load(a.package)
    if problems := loop.missing(p, _models(a)):
        raise loop.LoopError("\n".join(problems))
    say(T("{0}: alles da", p.name))
    return 0


def start(a) -> int:
    from . import loop
    say(T("Ausgangsstand wird gemessen …"))
    return _follow(loop.create(a.package, _models(a), a.changes, a.rounds, a.minutes))


def resume(a) -> int:
    from . import loop
    run = loop.get(a.run)
    other = _models(a, run.info["model"])
    return _follow(run, a.rounds, a.minutes, other if other != run.info["model"] else None)


def _line(row: dict, many: bool = False) -> str:
    score = "-" if row["score"] is None else f"{row['score']:.8g}"
    text = " ".join(row["idea"].split())[:100]
    if row["score"] is None or not text:                # why it does not count
        text = " · ".join(x for x in (text, " ".join(row["notes"].split())[-160:]) if x)
    who = (f"Agent {row['agent']}" if row["agent"] else "").ljust(10) if many else ""
    return f"{row['round']:>4}  {who}{row['decision']:<8} {score:>10}  {text}"


def _pair(models: str) -> str:
    fast, _, complex_ = models.partition(",")
    return T("{0} (Fast) und {1} (Complex)", fast, complex_) if complex_ else fast


def _follow(run, rounds=None, minutes=None, model=None) -> int:
    """Work on the run in this process until it is over or paused."""
    from toolboxv2.tb_web import runs

    from . import loop
    job, pressed = loop.begin(run, rounds, minutes, model), []
    runner = runs.Runner()

    def ctrl_c(*_):
        pressed.append(1)
        loop.interrupted.set()
        runner._interrupt(job.id)
    loop.on_signals(ctrl_c)
    if links := run.info.get("submodules"):
        say(T("Submodule bleiben für die Agents und das Eval leer: {0}", ", ".join(links)))
    if files := run.info.get("filtered"):
        say(T("Git-Filter wie LFS laufen nicht. In diesen {0} Dateien sehen Agents und Eval, was Git speichert, bei LFS nur "
              "Platzhalter: {1}", len(files), ", ".join(files[:5]) + (" …" if len(files) > 5 else "")))
    say(T("Lauf {0}, Modell {1}. Strg+C pausiert.", run.id, _pair(run.info["model"])))
    shown, many = 0, len(run.state["agents"]) > 1
    runner.start()
    while True:
        over = job.status in (*runs.OVER, runs.PAUSED) and not runner.busy
        for row in run.rows[shown:]:
            say(_line(row, many))
            shown += 1
        if over:
            break
        time.sleep(0.2)
    runner.stop()
    (run.folder / "worker.json").unlink(missing_ok=True)
    s = run.summary()
    _show(s)
    if pressed:
        return 130
    return 0 if s["state"] == runs.DONE or (s["state"] == runs.PAUSED and not s["reason"]) else ERRORS


def _show(s: dict) -> None:
    from toolboxv2.tb_web import runs
    names = {runs.WAITS: T("wartet"), runs.RUNS: T("läuft"), runs.DONE: T("fertig"), runs.FAILED: T("fehler"),
             runs.CANCELLED: T("abgebrochen"), runs.PAUSED: T("pausiert"), "unterbrochen": T("unterbrochen")}
    say(T("{0}: {1}, Runde {2}, Score {3} (Anfang {4})", s["id"], names[s["state"]], s["round"],
            f"{s['best']['score']:.8g}", f"{s['base']['score']:.8g}") + (f" · {s['reason']}" if s["reason"] else ""))
    if len(s["agents"]) > 1:
        for a in s["agents"]:
            say("  " + T("Agent {0}: Score {1} aus Runde {2}", a["agent"], f"{a['score']:.8g}", a["round"]))


def status(a) -> int:
    from . import loop
    if a.json:
        say(json.dumps(loop.get(a.run).summary(), ensure_ascii=False))
    elif a.run:
        run = loop.get(a.run)
        _show(run.summary())
        for row in run.rows:
            say(_line(row, len(run.state["agents"]) > 1))
    else:
        runs = loop.every()
        for run in runs:
            _show(run.summary())
        if not runs:
            say(T("Es gibt noch keinen Lauf"))
    return 0


def pause(a) -> int:
    from . import loop
    run = loop.get(a.run)
    loop.pause(run)
    say(T("{0} hält nach der laufenden Runde an", run.id))
    return 0


def stop(a) -> int:
    from . import loop
    run = loop.get(a.run)
    loop.stop(run)
    _show(run.summary())
    return 0


def apply(a) -> int:
    from . import loop
    from .source import SourceError, Workspace
    run = loop.get(a.run)
    package, info, best = run.package, run.info, run.state["best"]
    space = Workspace(run.folder, package)
    if best["commit"] == info["base"]:
        raise loop.LoopError(T("Es gibt nichts zu übernehmen, der Ausgangsstand ist noch der beste"))
    if a.to:
        to = a.to.expanduser().resolve()
        space.to_new(best["commit"], to)
        say(T("Kopiert nach {0}", to))
        return 0
    if package.source.path is None:
        raise SourceError(T("Der Lauf hat kein Projekt. Gib mit to=<ordner> an, wohin das Ergebnis soll."))
    if info["head"] is not None:
        branch = space.to_branch(info["head"], best["commit"], T("isaa loop {0}: Score {1} statt {2} nach {3} Runden", run.id,
                                                                 f"{best['score']:.8g}", f"{run.state['base']['score']:.8g}",
                                                                 best["round"]))
        look = f"git diff HEAD {branch}" if info["head"] else f"git log -p {branch}"
        say(T("Branch {0} in {1} angelegt. Ansehen: {2}", branch, package.root, look))
        return 0
    say(space.diff(info["base"], best["commit"]))
    if not a.yes and _ask(T("In {0} kopieren? [j/N] ", package.root)) not in ("j", "ja", "y", "yes"):
        say(T("Nichts kopiert"))
        return ERRORS
    names = space.to_folder(info["base"], best["commit"])
    say(T("Kopiert: {0}", ", ".join(names)))
    return 0


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    log = _quiet()
    from . import agent, evalrun, loop, package, source
    loop.on_signals(signal.default_int_handler)         # until something finer takes over
    try:
        return a.fn(a)
    except (loop.LoopError, package.PackageError, source.SourceError, evalrun.DockerError,
            agent.ModelDead) as e:
        say(e)
        return ERRORS
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        say(T("Unerwarteter Fehler: {0}. Einzelheiten in {1}", f"{type(e).__name__}: {e}", log))
        with suppress(OSError):                         # the disk with the log may be full
            traceback.print_exc()
        return ERRORS
