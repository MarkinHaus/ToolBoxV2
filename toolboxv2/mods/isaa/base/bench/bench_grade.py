"""
Laeuft IN der Sandbox, nach dem Agenten. Nur Standardbibliothek. Jeder Check bekommt einen eigenen Prozess und ein
eigenes TB_HOME: stuerzt der Code des Agenten ab oder haengt er, ist genau dieser Check rot.

checks.py einer Aufgabe:

    from bench_grade import check, equal

    @check("antwort")                  # ID wie in task.yaml
    def antwort():
        equal("56", open("antwort.txt").read().strip())     # rot = soll/ist im Bericht
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request

RESULT = "@@isaa-bench@@"
CHECKS = {}


class Red(Exception):
    def __init__(self, expected, got):
        super().__init__(f"{expected!r} != {got!r}")
        self.expected, self.got = expected, got


def _show(x):
    return (x if isinstance(x, str) else repr(x))[-1500:]


def check(name, timeout=120):
    def add(fn):
        CHECKS[name] = (fn, timeout)
        return fn
    return add


def equal(expected, got):
    if expected != got:
        raise Red(repr(expected), repr(got))


def red(expected, got):
    """Rot mit freiem Text fuer soll und ist."""
    raise Red(str(expected), str(got))


def session():
    """Nur mit `tools: web`: {"answer": Schlussantwort, "requests": [{"method", "url", "headers", "body"}, ...]}.
    Eine Suche steht als Methode SEARCH mit der Frage in `url` darin."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "session.json"), encoding="utf-8") as f:
        return json.load(f)


def run(args, timeout=60, **env):
    """Python mit diesen Argumenten im Projekt, eigenes TB_HOME. (Exit-Code, Ausgabe); None = Zeit abgelaufen."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home, tempfile.TemporaryFile() as out:
        p = subprocess.Popen([sys.executable, *args], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env={**os.environ, "TB_HOME": home, **{k: str(v) for k, v in env.items()}},
                             start_new_session=True)
        try:
            code = p.wait(timeout)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            kill(p)
        out.seek(0)
        return code, out.read().decode("utf-8", "replace")


def kill(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    p.wait()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(port, path, token=None, data=None, timeout=15, **headers):
    """(Status, Text). data: als JSON gesendet, dann POST. Status 0 = keine Antwort."""
    h = {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}}
    if token:
        h["Authorization"] = f"Bearer {token}"
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=h,
                               data=None if data is None else json.dumps(data).encode())
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=timeout) as a:
            return a.status, a.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except OSError as e:
        return 0, str(e)


class Server:
    """Ein Prozess im Projekt, der auf `port` antwortet. Als `with` oder mit stop()."""

    def __init__(self, args, port, timeout=60):
        self.port, self.log = port, tempfile.TemporaryFile()
        self.p = subprocess.Popen([sys.executable, *args], stdout=self.log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        end = time.monotonic() + timeout
        while http(port, "/", timeout=2)[0] == 0:
            if self.p.poll() is not None or time.monotonic() > end:
                why = "timeout" if self.p.poll() is None else f"exit {self.p.returncode}"
                self.stop()
                self.log.seek(0)
                red(f"http://127.0.0.1:{port}", f"{self.log.read().decode('utf-8', 'replace')[-1200:]}\n{why}")
            time.sleep(0.2)

    def stop(self):
        kill(self.p)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()


def tests_green(*node_ids, timeout=600):
    """Diese Tests waren am Start gruen und muessen es bleiben. Rot erst nach zwei roten Laeufen: ein alter Test, der
    selten von allein kippt, sagt nichts ueber den Agenten."""
    for _ in range(2):
        code, out = run(["-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "--tb=line", *node_ids], timeout)
        if code == 0:
            return
        if code is None:
            red("pytest: 0 failed", f"timeout {timeout} s")
    lines = [z for z in out.splitlines() if z.startswith(("FAILED", "ERROR", "E "))] or out.splitlines()[-8:]
    red("pytest: 0 failed", "\n".join(lines[:12]))


def _one(name, result):
    fn, _ = CHECKS[name]
    d = {"passed": True, "expected": "", "got": ""}
    try:
        fn()
    except Red as e:
        d = {"passed": False, "expected": _show(e.expected), "got": _show(e.got)}
    except BaseException as e:
        d = {"passed": False, "expected": "", "got": _show(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")}
    with open(result, "w", encoding="utf-8") as f:
        json.dump(d, f)
    sys.stdout.flush()
    os._exit(0)                        # Threads aus dem Code des Agenten halten den Prozess sonst offen


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name, (_, timeout) in CHECKS.items():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            result = os.path.join(t, "result.json")
            code, log = run([os.path.join(here, "bench_grade.py"), name, result], timeout)
            try:
                with open(result, encoding="utf-8") as f:
                    out[name] = json.load(f)
            except FileNotFoundError:
                why = f"timeout {timeout} s" if code is None else f"exit {code}"
                out[name] = {"passed": False, "expected": "", "got": _show(f"{log[-1200:]}\n{why}")}
    print(RESULT + json.dumps(out), flush=True)


if __name__ == "__main__":
    import bench_grade                 # dieselbe Instanz, in die checks.py eintraegt
    import checks  # noqa: F401
    bench_grade._one(*sys.argv[1:]) if len(sys.argv) > 1 else bench_grade.main()
