"""Ein ToolBox-Prozess im Test, gesteuert ueber stdin/stdout (Gegenstueck: _helpers.Proc).

Fast die ganze Startzeit sind Importe (gemessen unter Windows: 1,2 von 1,3 s). Darum dient ein Prozess
nacheinander mehreren Tests: je Test neues TB_HOME, neue Umgebung, neues `com`. Er wird nur dann noch
einmal benutzt, wenn er nachweislich sauber ist (like_new); sonst beendet er sich.
"""
import asyncio, hashlib, io, json, os, sys, tempfile, threading, time, traceback, types     # noqa: E401, F401

pkg = types.ModuleType("toolboxv2")              # nur tb_* laden, nicht die ganze App
pkg.__path__ = [sys.argv[1]]
sys.modules["toolboxv2"] = pkg
from toolboxv2 import tb_com, tb_logger                                                     # noqa: E402

tb_com.open                                       # laedt den Rest, oeffnet noch nichts
import toolboxv2.tb_manifest.loader                                                         # noqa: E402
import toolboxv2.tb_manifest.schema                                                         # noqa: E402

out, sys.stdout = sys.stdout, sys.stderr          # stdout gehoert der Steuerung
START = dict(globals())
PER_TEST = {("toolboxv2.tb_com.settings", "_nodes"), ("toolboxv2.tb_logger.engine", "_queue")}


def answer(d):
    out.write(json.dumps(d, default=str) + "\n")
    out.flush()


def code():
    """Alles, was ein Test in den Modulen umbiegen koennte."""
    return {(m, k): v for m, mod in list(sys.modules.items()) if m.startswith("toolboxv2.")
            for k, v in vars(mod).items() if (m, k) not in PER_TEST}


def errors_to(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(fd, 2)
    os.close(fd)


def serve(q):
    """Ein Test, von open() bis close(). Ein Fehler beim Oeffnen beendet den Prozess, wie bei jeder App."""
    errors_to(q["err"])
    os.chdir(q["cwd"])
    os.environ.clear()
    os.environ.update(q["env"])
    com, got = tb_com.open(q["app"]), []          # got: was Callbacks gesehen haben

    def rec(m):
        got.append([m.channel, m.data if not isinstance(m.data, bytes) else m.data.hex(), m.sender, m.missed])
    G = {**START, "com": com, "got": got, "rec": rec}
    answer({"v": com.address, "pid": os.getpid()})
    for line in sys.stdin:
        q = json.loads(line)
        if "again" in q:
            com.close()
            return True
        try:
            if q["x"]:
                exec(q["c"], G)
                answer({"v": None})
            else:
                answer({"v": eval(q["c"], G)})
        except Exception as e:
            answer({"e": type(e).__name__, "m": str(e), "o": getattr(e, "offset", None),
                    "com": isinstance(e, tb_com.ComError)})
    com.close()
    return False


def like_new():
    """Keine Threads, kein Logger, kein umgebogener Code vom letzten Test."""
    from toolboxv2.tb_com import settings
    settings._nodes = (None, {})
    tb_logger.engine.reset_queue_after_fork()
    end = time.monotonic() + 2
    while threading.active_count() > 1 and time.monotonic() < end:
        time.sleep(0.01)
    now = code()
    return threading.active_count() == 1 and all(now.get(k) is v for k, v in CODE.items())


CODE, ENV = code(), dict(os.environ)              # tb_logger._engine ist hier None und muss es bleiben
for first in sys.stdin:
    if not serve(json.loads(first)):
        break
    errors_to(os.devnull)
    os.chdir(tempfile.gettempdir())               # Windows: sonst laesst sich der Testordner nicht loeschen
    os.environ.clear()
    os.environ.update(ENV)
    if not like_new():
        break
    answer({"free": True})
