"""F7: localUI of another device in the browser of this one (specs.md §4, "Browser").

One `ssh` carries the tunnel and starts localUI over there (localUI/tunnel.py). It ends when this process ends, however
that happens: its stdin closes. The browser gets a name of its own per device, `http://web1.localhost:8468`. A page of
the device then is another site than localUI of this computer, which trusts every port of localhost. The device must
not be able to leave that name (a redirect to `http://localhost:8468`), so the browser talks to a Door, not to `ssh`.
"""
import errno
import json
import queue
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from ..cliAdapter import ToolError
from ..lang import T
from . import devices
from .foreground import ALONE

START_S, KEY_S = 60, 15
CONNECTIONS = 64                                    # at once; a browser uses 6 and one per WebSocket
_KEY = re.compile(r"[\w-]{43}", re.ASCII)
_open, _locks, _lock = {}, {}, threading.Lock()
# a session or console of its own: Ctrl+C in the terminal is not meant for it
_APART = {"start_new_session": sys.platform != "win32", "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


def names():
    """Devices with an open tunnel."""
    return sorted(n for n, t in list(_open.items()) if t.up and t.alive())


def show(device):
    """Opens the browser. -> what to tell; ToolError with the reason."""
    from .menu import desktop
    if not desktop():
        raise ToolError(T("Hier ist kein Desktop: Der Browser lässt sich nicht öffnen"))
    name = device["name"]
    with _lock:
        mine = _locks.setdefault(name, threading.Lock())
    with mine:                                          # F7 twice is one tunnel; other devices do not wait for it
        t, key = _open.get(name), None
        if t and t.up and t.alive() and t.device == device:
            try:
                key = t.key()
            except ToolError:                           # it hangs, or the connection is dead: a new one
                pass
        if key is None:
            end(name)
            t = _started(device)
            key = t.key()
    _browser(f"{t.url}/?key={key}")
    return T("{0} im Browser geöffnet: {1}", name, t.url)


def _browser(url):
    """In a process of its own: what the browser prints must not land on the screen."""
    p = subprocess.Popen([sys.executable, "-c", ALONE + "import webbrowser; sys.exit(not webbrowser.open(sys.stdin.read()))"],
                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_APART)
    p.stdin.write(url.encode())
    p.stdin.close()
    try:
        if p.wait(20):
            raise ToolError(T("Der Browser lässt sich nicht öffnen"))
    except subprocess.TimeoutExpired:                   # one that stays in the foreground: it is open
        pass


def _started(device):
    from . import status
    me = status.account()
    for left in (2, 1, 0):                              # the port can be taken over there
        t = _open[device["name"]] = Tunnel(device, me)
        try:
            t.ready()
            t.up = True
            return t
        except _Taken as e:
            end(device["name"])
            if not left:
                raise ToolError(str(e)) from None
        except BaseException:
            end(device["name"])
            raise


def end(name):
    if t := _open.pop(name, None):
        t.close()


class _Taken(ToolError):
    pass


class Door:
    """Lets the browser through to `ssh`, but only under the name of the device.

    A browser keeps connections apart by host name, so the first request speaks for the whole connection. What is
    behind it must not be reachable as localhost either: a socket file of this person, or on Windows, whose `ssh` has
    none, an address that nobody trusts and that shares no cookies with localhost.
    """

    def __init__(self, name):
        self.folder = None
        if sys.platform == "win32":
            self.behind = (f"127.{random.randrange(1, 255)}.{random.randrange(256)}.{random.randrange(1, 255)}",
                           random.randrange(20000, 60000))
            self.forward = "%s:%d" % self.behind
        else:
            self.folder = tempfile.mkdtemp(prefix="tb-f7-")         # 0700
            self.behind = self.forward = f"{self.folder}/s"
        self.closed, self.free = False, threading.Semaphore(CONNECTIONS)
        self.listeners, self.port = self._listen()
        self.host = f"{name}.localhost:{self.port}"
        for s in self.listeners:
            threading.Thread(target=self._accept, args=(s,), daemon=True).start()

    @staticmethod
    def _listen():
        """Browsers may try ::1 first: whoever sat there would get the key."""
        for port in range(8468, 8568):
            got = []
            try:
                for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
                    try:
                        s = socket.socket(family)
                    except OSError:                                 # no IPv6 here
                        continue
                    got.append(s)
                    if sys.platform == "win32":
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    else:
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        s.bind((address, port))
                    except OSError as e:
                        if family == socket.AF_INET6 and e.errno != errno.EADDRINUSE:       # switched off
                            got.pop().close()
                            continue
                        raise
                    s.listen(64)
                return got, port
            except OSError:
                for s in got:
                    s.close()
        raise ToolError(T("Kein freier Port für den Tunnel"))

    def _accept(self, listener):
        while not self.closed:
            self.free.acquire()
            browser = None
            try:
                browser = listener.accept()[0]
                threading.Thread(target=self._serve, args=(browser,), daemon=True).start()
            except (OSError, RuntimeError):                         # closed, or this process has no more files or threads
                self.free.release()
                if browser:
                    browser.close()
                time.sleep(0.1)

    def _serve(self, browser):
        try:
            self._pass(browser)
        finally:
            self.free.release()

    def _pass(self, browser):
        with browser:
            try:
                browser.settimeout(30)
                head = b""
                while b"\r\n\r\n" not in head:
                    data = browser.recv(1 << 16)
                    if not data or len(head) > 1 << 17:
                        return
                    head += data
                if not self.mine(head):
                    browser.sendall(b"HTTP/1.1 421 Misdirected Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    return
                with socket.socket(socket.AF_INET if self.folder is None else socket.AF_UNIX) as there:
                    there.connect(self.behind)
                    browser.settimeout(None)
                    there.sendall(head)
                    back = threading.Thread(target=_copy, args=(there, browser), daemon=True)
                    back.start()
                    _copy(browser, there)
                    back.join()
            except OSError:                                         # either side is gone
                return

    def mine(self, head):
        first, *lines = head.split(b"\r\n\r\n", 1)[0].split(b"\r\n")
        hosts = [v.strip().lower() for k, _, v in (line.partition(b":") for line in lines) if k.strip().lower() == b"host"]
        return hosts == [self.host.encode()] and first.split(b" ")[1:2] != [] and first.split(b" ")[1].startswith(b"/")

    def close(self):
        self.closed = True
        for s in self.listeners:
            try:
                s.shutdown(socket.SHUT_RDWR)                        # wakes accept()
            except OSError:
                pass
            s.close()
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)


def _copy(a, b):
    try:
        while data := a.recv(1 << 16):
            b.sendall(data)
    except OSError:
        pass
    _cut(a, b)                                                      # no half closed ones: a browser has none


def _cut(*ends):
    for s in ends:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class Tunnel:
    def __init__(self, device, me):
        from ..localUI.tunnel import name
        self.device, self.answers, self.first, self.err = device, queue.Queue(8), None, b""
        self.up = False
        there = random.randrange(20000, 60000)
        self.door = Door(name(device["name"]))
        self.url = f"http://{self.door.host}"
        argv = devices.command(device, ["local-ui", "--tunnel", "--port", str(there), *([f"--account={me}"] if me else [])],
                               tty=False, ask=False, more=(
            # a LocalForward of the ssh config may be in use already, by the CLI of the device: that is no reason to end
            "-T", "-S", "none", "-o", "ExitOnForwardFailure=no", "-o", "ServerAliveInterval=15",
            "-L", f"{self.door.forward}:127.0.0.1:{there}"))
        try:
            self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_APART)
        except FileNotFoundError:
            self.door.close()
            raise ToolError(T("Es ist kein `ssh` installiert")) from None
        self.readers = [threading.Thread(target=f, daemon=True) for f in (self._read, self._errors)]
        for r in self.readers:
            r.start()

    def _read(self):
        while line := self.p.stdout.readline(1 << 16):
            try:
                got = json.loads(line)
            except ValueError:                          # whatever else is printed over there
                continue
            if isinstance(got, dict) and "tunnel" in got:
                self.answers.put(got)                   # full: nobody asked for so many, it has to wait
        try:
            self.answers.put_nowait(None)
        except queue.Full:
            pass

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
        if not _KEY.fullmatch(str(got.get("key", ""))):
            raise ToolError(T("{0}: Die Oberfläche dort antwortet nicht", self.device["name"]))
        return got["key"]

    def _reason(self):
        try:
            code = self.p.wait(5)
        except subprocess.TimeoutExpired:               # something over there keeps the connection open
            self.p.kill()
            code = self.p.wait()
        self.readers[1].join(2)
        text = self.err.decode("utf-8", "replace")
        if code == 255 and "Permission denied" in text:
            return ToolError(T("{0}: F7 braucht einen SSH-Schlüssel ohne Rückfrage (ssh-agent)", self.device["name"]))
        if known := devices.explain(code, text, self.device):
            return ToolError(known)
        return ToolError(T("{0}: ToolBox dort ist zu alt für F7 oder startet nicht (Exit-Code {1})", self.device["name"], code))

    def ready(self):
        """Its localUI has started and can be reached through the tunnel. Without the key it says 403."""
        self.first = self._answer(START_S)
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(
                f"http://127.0.0.1:{self.door.port}/", headers={"Host": self.door.host}), timeout=10)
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
        self.door.close()
        try:
            self.p.stdin.close()                        # localUI over there ends by itself
            self.p.wait(3)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()


def close():
    """Ends all. A process that is killed instead closes the pipes, which ends them as well."""
    for name in list(_open):
        end(name)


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
