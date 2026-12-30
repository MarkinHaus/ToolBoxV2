"""F7: localUI of another device in the browser of this one (specs.md §4, "Browser").

One `ssh` carries the tunnel and starts localUI over there (localUI/tunnel.py). It ends when this process ends, however
that happens: its stdin closes. The browser gets a name of its own per device, `http://web1.localhost:8468`. A page of
the device then is another site than localUI of this computer, which trusts every port of localhost.
"""
import json
import queue
import random
import subprocess
import sys
import threading
import urllib.error
import urllib.request

from ..cliAdapter import ToolError
from ..lang import T
from . import devices

START_S, KEY_S = 60, 15
_open, _lock = {}, threading.Lock()


def names():
    """Devices with an open tunnel."""
    return sorted(n for n, t in list(_open.items()) if t.alive())


def show(device):
    """Opens the browser. -> what to tell; ToolError with the reason."""
    import webbrowser

    from .menu import desktop
    if not desktop():
        raise ToolError(T("Hier ist kein Desktop: Der Browser lässt sich nicht öffnen"))
    with _lock:                                         # F7 twice is one tunnel
        t = _open.get(device["name"])
        if not (t and t.alive() and t.device == device):
            if t:
                t.close()
            t = _open[device["name"]] = _started(device)
        key = t.key()
    if not webbrowser.open(f"{t.url}/?key={key}"):
        raise ToolError(T("Der Browser lässt sich nicht öffnen"))
    return T("{0} im Browser geöffnet: {1}", device["name"], t.url)


def _started(device):
    from . import status
    me = status.account()
    for left in (2, 1, 0):                              # a port can be taken on either side
        t = Tunnel(device, me)
        try:
            t.ready()
            return t
        except _Taken as e:
            t.close()
            if not left:
                raise ToolError(str(e)) from None
        except BaseException:
            t.close()
            raise


class _Taken(ToolError):
    pass


class Tunnel:
    def __init__(self, device, me):
        from ..localUI.app import free_port
        from ..localUI.tunnel import name
        self.device, self.answers, self.first, self.err = device, queue.Queue(), None, b""
        port, there = free_port(8468), random.randrange(20000, 60000)
        self.url, self.port = f"http://{name(device['name'])}.localhost:{port}", port
        argv = devices.command(device, ["local-ui", "--tunnel", "--port", str(there), *([f"--account={me}"] if me else [])],
                               tty=False, ask=False, more=(
            "-S", "none", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
            "-L", f"127.0.0.1:{port}:127.0.0.1:{there}"))
        try:
            # a session or console of its own: Ctrl+C in the terminal is not meant for it
            self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      start_new_session=sys.platform != "win32",
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except FileNotFoundError:
            raise ToolError(T("Es ist kein `ssh` installiert")) from None
        self.readers = [threading.Thread(target=f, daemon=True) for f in (self._read, self._errors)]
        for r in self.readers:
            r.start()

    def _read(self):
        for line in self.p.stdout:
            try:
                got = json.loads(line)
            except ValueError:                          # whatever else is printed over there
                continue
            if isinstance(got, dict) and "tunnel" in got:
                self.answers.put(got)
        self.answers.put(None)

    def _errors(self):
        while data := self.p.stderr.read1(1 << 16):
            self.err = (self.err + data)[-8000:]

    def alive(self):
        return self.p.poll() is None

    def _answer(self, seconds):
        try:
            got = self.answers.get(timeout=seconds)
        except queue.Empty:
            raise ToolError(T("{0}: Die Oberfläche dort antwortet nicht", self.device["name"])) from None
        if got is None:
            raise self._reason()
        if got.get("error"):
            text = f"{self.device['name']}: " + "".join(c for c in str(got["error"]) if c.isprintable())[:500]
            raise _Taken(text) if got.get("again") else ToolError(text)
        return str(got.get("key", ""))

    def _reason(self):
        code = self.p.wait()
        self.readers[1].join(2)
        text = self.err.decode("utf-8", "replace")
        if "Address already in use" in text or "Could not request local forwarding" in text:
            return _Taken(T("Kein freier Port für den Tunnel"))
        if "Permission denied" in text:
            return ToolError(T("{0}: F7 braucht einen SSH-Schlüssel ohne Rückfrage (ssh-agent)", self.device["name"]))
        if known := devices.explain(code, text, self.device):
            return ToolError(known)
        return ToolError(T("{0}: ToolBox dort ist zu alt für F7 oder startet nicht (Exit-Code {1})", self.device["name"], code))

    def ready(self):
        """Its localUI has started and can be reached through the tunnel. Without the key it says 403."""
        self.first = self._answer(START_S)
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{self.port}/", timeout=10)
        except urllib.error.HTTPError as e:
            if e.code == 403:
                return
        except OSError:
            pass
        raise ToolError(T("{0}: Der SSH-Server dort lässt keinen Tunnel zu (AllowTcpForwarding)", self.device["name"]))

    def key(self):
        key, self.first = self.first, None
        if key is None:
            try:
                self.p.stdin.write(b"\n")
                self.p.stdin.flush()
            except OSError:
                raise self._reason() from None
            key = self._answer(KEY_S)
        return key

    def close(self):
        try:
            self.p.stdin.close()                        # localUI over there ends by itself
            self.p.wait(3)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()


def by_hand():
    """For someone who came here with their own `ssh`: from here nothing can be opened on their computer. -> command"""
    import getpass
    import os
    import shlex
    import shutil

    from ..localUI.app import free_port
    here = os.getenv("SSH_CONNECTION", "").split()
    address, sshd = here[2:4] if len(here) == 4 else ("<server>", "22")
    port = free_port(random.randrange(20000, 60000))    # on both sides: most likely free over there as well
    tb = [shutil.which("tb")] if shutil.which("tb") else [sys.executable, "-m", "toolboxv2"]
    env = [f"TB_HOME={os.environ['TB_HOME']}"] if os.getenv("TB_HOME") else []
    there = shlex.join([*(["env", *env] if env else []), *tb, "local-ui", "--tunnel", "--port", str(port)])
    return shlex.join(["ssh", "-t", "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", *([] if sshd == "22" else ["-p", sshd]),
                       f"{getpass.getuser()}@{address}", there])
