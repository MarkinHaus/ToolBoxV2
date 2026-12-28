"""Runs one background job and belongs to no CLI: `python job_runner.py <folder> <program> <args …>`.

Only the standard library until the job has ended, so that a start costs next to nothing.
Leads its own process group. Writes: out / out.old (the last 2.5 to 5 MB), end.json.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time

HALF, GRACE, MASK = 2_500_000, 4, "•••".encode()


def _pieces(stream, hide):
    """What the command writes. With secrets: whole lines, so that none is cut in two."""
    rest = b""
    while data := os.read(stream.fileno(), 1 << 16):
        if hide:
            data = rest + data
            cut = data.rfind(b"\n") + 1
            data, rest = data[:cut], data[cut:]
            for h in hide:
                data = data.replace(h, MASK)
        if data:
            yield data
    for h in hide:
        rest = rest.replace(h, MASK)
    if rest:
        yield rest


def _write(folder, stream, hide):
    path, size = os.path.join(folder, "out"), 0
    out = open(path, "wb", buffering=0)
    for data in _pieces(stream, hide):
        if size + len(data) > HALF:
            out.close()
            if os.path.exists(path + ".old"):
                open(path + ".cut", "wb").close()
            os.replace(path, path + ".old")
            out, size = open(path, "wb", buffering=0), 0
        out.write(data)
        size += len(data)
    out.close()


def _log(folder, code):
    """A failed job is an error like any other: it belongs in the log (B14)."""
    sys.path.pop(0)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    from toolboxv2 import tb_logger
    from toolboxv2.tb_core.localCLI import jobs
    job = jobs.get(os.path.basename(folder))
    tb_logger.start()
    tb_logger.get_logger().error("%s: Exit-Code %s\n%s", jobs.short(job["line"]), code, jobs.output(job["id"])[-3000:])
    tb_logger.flush(5)


def main():
    folder, argv = sys.argv[1], sys.argv[2:]
    os.umask(0o077)
    hide = [h.encode() for h in json.loads(os.environ.pop("TB_JOB_HIDE", "[]"))]
    start, stopped = time.monotonic(), threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         cwd=os.path.expanduser("~"))
    reader = threading.Thread(target=_write, args=(folder, p.stdout, hide), daemon=True)
    reader.start()
    while p.poll() is None and not stopped.wait(0.05):
        pass
    if stopped.is_set():
        try:
            p.wait(GRACE)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    reader.join(1)      # a service started by the job may keep the pipe open; the job itself is done
    end = {"code": p.returncode, "seconds": round(time.monotonic() - start, 1),
           "status": "stopped" if stopped.is_set() else "ok" if p.returncode == 0 else "error"}
    tmp = os.path.join(folder, "end.tmp")
    with open(tmp, "w") as f:
        json.dump(end, f)
    os.replace(tmp, os.path.join(folder, "end.json"))
    if end["status"] == "error":
        _log(folder, p.returncode)
    if stopped.is_set() and sys.platform != "win32":
        os.killpg(os.getpid(), signal.SIGKILL)          # what the job had started, and this process as the last


if __name__ == "__main__":
    main()
