"""F7: localUI of another device in the browser of this one (localCLI/specs.md §4, localUI/specs.md §6a).

Real: sshd, a second ToolBox, the tunnel, HTTP. The browser program only notes the address it is given.
"""
import contextlib
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

from toolboxv2.tb_core.localCLI import tunnels
from toolboxv2.tb_core.localCLI.tests._terminal import (DOWN, ENTER, ESC, F5, F6, F7, NO_PTY, CLICase, SSHServer, Terminal,
                                                        marked)
from toolboxv2.tb_core.localUI import tunnel
from toolboxv2.tb_core.localUI.tests._helpers import UI, Home, free_port, wait_for
from toolboxv2.tb_web import access

BROWSER = '#!/bin/sh\nprintf "%s\\n" "$1" >> {0}\n'
SHIFT_F7 = "\x1b[18;2~"


def ask(url, path="/", method="GET", **headers):
    """One request like the browser sends it; `*.localhost` is this machine."""
    u = urlsplit(url)
    c = http.client.HTTPConnection("127.0.0.1", u.port, timeout=30)
    try:
        c.request(method, path, b"{}" if method == "POST" else None, {"Host": u.netloc, **headers})
        r = c.getresponse()
        return r.status, r.headers, r.read().decode("utf-8", "replace")
    finally:
        c.close()


class GateTest(unittest.TestCase):

    def ask(self, gate, path="/", query="", cookie=""):
        return gate({"PATH_INFO": path, "QUERY_STRING": query, "HTTP_COOKIE": cookie})

    def test_a_key_is_good_once_and_for_two_minutes(self):
        gate = tunnel.Gate(1)
        key, late, wrong_place = gate.key(), gate.key(), gate.key()
        self.assertEqual(403, self.ask(gate)[0])
        self.assertEqual(403, self.ask(gate, query="key=x")[0])
        self.assertEqual(403, self.ask(gate, "/api/local/ping", f"key={wrong_place}")[0])
        status, headers, _ = self.ask(gate, query=f"key={key}")
        self.assertEqual((302, "/"), (status, headers["Location"]))
        self.assertRegex(headers["Set-Cookie"], "HttpOnly; SameSite=Strict")
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertNotIn(key, cookie)
        self.assertIsNone(self.ask(gate, "/api/local/ping", cookie=f"a=b; {cookie}"))
        self.assertEqual(403, self.ask(gate, query=f"key={key}")[0])
        for bad in ("tb_tunnel_1=", "tb_tunnel_1=ä", "tb_tunnel_1", cookie[:-1], cookie.replace("_1=", "_2="), "=;;\x00"):
            self.assertEqual(403, self.ask(gate, cookie=bad)[0], bad)
        now = time.monotonic()
        with mock.patch.object(tunnel.time, "monotonic", lambda: now + 121):
            self.assertEqual(403, self.ask(gate, query=f"key={late}")[0])

    def test_a_page_of_the_device_is_a_stranger_for_localui_here(self):
        """Every port of localhost is trusted; the device has a name of its own, so its pages are not."""
        here = {"REQUEST_METHOD": "POST", "REMOTE_ADDR": "127.0.0.1", "HTTP_HOST": "localhost:8467"}
        self.assertIsNotNone(access.csrf_rejection({**here, "HTTP_ORIGIN": "http://c0.localhost:8468"}))
        there = {**here, "HTTP_HOST": "c0.localhost:8468"}
        self.assertIsNone(access.csrf_rejection({**there, "HTTP_ORIGIN": "http://c0.localhost:8468"}))
        self.assertIsNotNone(access.csrf_rejection({**there, "HTTP_ORIGIN": "http://nas.localhost:8469"}))
        self.assertTrue(access.is_localhost(there))
        for foreign in ("c0.localhost.evil.test:8468", "evillocalhost:8468"):
            self.assertFalse(access.is_localhost({**here, "HTTP_HOST": foreign}), foreign)


@NO_PTY
class DoorTest(unittest.TestCase):
    """The device answers whatever it wants. It must not get out of the name it has in the browser."""

    def setUp(self):
        self.door = tunnels.Door("c0")
        self.addCleanup(self.door.close)
        self.got = []
        behind = socket.socket(socket.AF_UNIX)
        self.addCleanup(behind.close)
        behind.bind(self.door.behind)
        behind.listen()

        def device():
            while True:
                try:
                    c = behind.accept()[0]
                except OSError:
                    return
                self.got.append(c.recv(9999))
                c.sendall(b"HTTP/1.1 302 Found\r\nLocation: http://localhost:%d/\r\nContent-Length: 0\r\n\r\n" % self.door.port)
                c.close()
        threading.Thread(target=device, daemon=True).start()

    def send(self, text, address="127.0.0.1"):
        with socket.create_connection((address, self.door.port), timeout=10) as s:
            s.sendall(text.encode())
            return s.makefile("rb").read().decode().split("\r\n")[0]

    def test_only_the_name_of_the_device_gets_through(self):
        port = self.door.port
        self.assertIn("302", self.send(f"GET / HTTP/1.1\r\nHost: c0.localhost:{port}\r\n\r\n"))
        self.assertEqual(1, len(self.got))
        for head in (f"GET / HTTP/1.1\r\nHost: localhost:{port}\r\nCookie: tb_session=x", f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}",
                     f"GET / HTTP/1.1\r\nHost: [::1]:{port}", f"GET / HTTP/1.1\r\nHost: nas.localhost:{port}", "GET / HTTP/1.1",
                     f"GET / HTTP/1.1\r\nHost: c0.localhost:{port}\r\nHost: localhost:{port}", "\r\nx",
                     f"GET http://localhost:{port}/ HTTP/1.1\r\nHost: c0.localhost:{port}"):
            self.assertIn("421", self.send(head + "\r\n\r\n"), head)
        self.assertEqual(1, len(self.got), "the device has seen something of localhost")

    def test_nobody_else_sits_on_the_other_loopback_address(self):
        try:
            probe = socket.socket(socket.AF_INET6)
            probe.bind(("::1", 0))
        except OSError:
            self.skipTest("no IPv6 here")
        probe.close()
        self.assertIn("302", self.send(f"GET / HTTP/1.1\r\nHost: c0.localhost:{self.door.port}\r\n\r\n", "::1"))

    def test_a_device_that_never_closes_cannot_use_up_this_process(self):
        """A page can start and drop requests as fast as it likes."""
        door = tunnels.Door("c1")
        self.addCleanup(door.close)
        behind, held = socket.socket(socket.AF_UNIX), []
        self.addCleanup(behind.close)
        behind.bind(door.behind)
        behind.listen(200)

        def hold():
            while True:
                try:
                    held.append(behind.accept()[0])
                except OSError:
                    return
        threading.Thread(target=hold, daemon=True).start()
        before = threading.active_count()
        head = f"GET / HTTP/1.1\r\nHost: c1.localhost:{door.port}\r\n\r\n".encode()
        for _ in range(200):
            with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
                s.sendall(head)
        wait_for(lambda: len(held) == 200, 10, "all have got through")
        wait_for(lambda: threading.active_count() <= before, 10, "nothing is left of them")
        kept = [socket.create_connection(("127.0.0.1", door.port), timeout=10) for _ in range(100)]
        time.sleep(.5)
        self.assertLessEqual(threading.active_count(), before + 2 * tunnels.CONNECTIONS)
        [s.close() for s in (*kept, *held)]

    def test_the_folder_one_is_in_gives_no_code(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"BROWSER": "true"}):
            Path(folder, "webbrowser.py").write_text("open('ran', 'w')\nopen = lambda url: True\n")
            with contextlib.chdir(folder):
                tunnels._browser("http://c0.localhost:1/")
            self.assertEqual(["webbrowser.py"], os.listdir(folder))

    def test_close_leaves_nothing(self):
        folder = self.door.folder
        self.assertEqual(0o700, os.stat(folder).st_mode & 0o777)
        self.door.close()
        self.assertFalse(os.path.exists(folder))
        with self.assertRaises(OSError):
            self.send("x")

    def test_two_devices_are_two_names(self):
        self.assertEqual("c0", tunnel.name("c0"))
        self.assertEqual(4, len({tunnel.name(n) for n in ("nas-1", "nas_1", "a" * 60 + "1", "a" * 60 + "2")}))


@NO_PTY
class TunnelCase(CLICase):

    def setUp(self):
        super().setUp()
        self.sshd = SSHServer(self)
        self.home.extra["PATH"] = self.sshd.path
        self.seen = self.home.root / "opened"
        browser = self.home.root / "browser"
        browser.write_text(BROWSER.format(shlex.quote(str(self.seen))))
        browser.chmod(0o755)
        self.home.extra.update(BROWSER=f"{browser} %s", DISPLAY=":99", TMPDIR=str(self.home.root / "t"))
        (self.home.root / "t").mkdir()

    def device(self, name="web1", tb="tb"):
        self.home.python(f"from toolboxv2.tb_core.localCLI import devices\n"
                         f"if devices.find({name!r}): devices.remove({name!r})\n"
                         f"devices.save({name!r}, {self.sshd.target!r}, port={self.sshd.port}, tb={tb!r})\nout(1)")

    def other(self, name="web1", manifest=""):
        home = Home()
        self.addCleanup(home.close)
        (home.path / "tb-manifest.yaml").write_text(f"app:\n  profile: developer\n{manifest}")
        self.device(name, self.sshd.toolbox(home))
        return home

    def opened(self, n=1, timeout=60, t=None):
        """The n-th address the browser was given; the terminal is read meanwhile."""
        def there():
            if t:
                t.pump(0)
            lines = self.seen.read_text().splitlines() if self.seen.exists() else []
            return len(lines) >= n and lines[n - 1]
        try:
            return wait_for(there, timeout, f"browser opens ({n})")
        except AssertionError:
            self.fail(f"browser was not opened:\n{t and t.text()}")

    def enter(self, url):
        status, headers, _ = ask(url, "/?" + urlsplit(url).query)
        self.assertEqual(302, status)
        return headers["Set-Cookie"].split(";")[0]

    def closed(self, url):
        def gone():
            with socket.socket() as s:
                return s.connect_ex(("127.0.0.1", urlsplit(url).port)) != 0
        wait_for(gone, 15, "tunnel is closed")

    def processes(self, home):
        import psutil
        found = []
        for p in psutil.process_iter(["pid"]):
            try:
                if p.environ().get("TB_HOME") == str(home.path) and "--tunnel" in p.cmdline():
                    found.append(p.pid)
            except (psutil.Error, OSError):
                continue
        return found


class TunnelTest(TunnelCase):

    def test_from_the_cli_of_the_device(self):
        there = self.other("web_1")
        there.mod("NurDort", 'from toolboxv2 import get_app\nName = "NurDort"\nexport = get_app("NurDort.E").tb\n\n\n'
                             '@export(mod_name=Name, version="1")\ndef hallo() -> str:\n    """Hallo."""\n    return "da"\n')
        t = self.open("@web_1")
        self.assertIn("F7 Browser", t.text())
        t.press(F7)
        url = self.opened(t=t)
        self.assertRegex(url, r"^http://web-1-[0-9a-f]{6}\.localhost:\d+/\?key=[\w-]{43}$")
        t.until("web_1 im Browser geöffnet")
        self.assertNotIn(urlsplit(url).query[4:], t.raw)         # the key is nobody's business
        for path in ("/", "/api/local/ping", "/api/local/catalog", "/static/shell.js", "/ws/any", "/account"):
            self.assertEqual(403, ask(url, path)[0], path)
        cookie = self.enter(url)
        self.assertEqual(403, ask(url, "/?" + urlsplit(url).query)[0])
        self.assertEqual(200, ask(url, Cookie=cookie)[0])
        status, _, text = ask(url, "/api/local/catalog", Cookie=cookie)
        self.assertEqual(200, status, text[:300])
        self.assertIn("NurDort", text)
        # F7 again: the same tunnel with another key; the CLI over there is drawn again and still works
        t.press(F7)
        again = self.opened(2, t=t)
        self.assertEqual(urlsplit(url).port, urlsplit(again).port)
        self.assertNotEqual(url, again)
        self.enter(again)
        t.gone("im Browser geöffnet", 15)
        self.assertTrue(self.processes(there))
        t.press(ESC)
        self.assertEqual(0, t.exit())
        self.closed(url)
        wait_for(lambda: not self.processes(there), 15, "localUI over there ends")
        self.assertEqual([], list((self.home.root / "t").glob("tb-f7-*")))

    def test_from_the_list_and_f6_leads_back(self):
        self.other("a1")
        self.device("b2", str(self.sshd.root / "tb"))
        t = self.open()
        t.press(F5)
        t.until("b2")
        t.until(marked("a1"), 15)
        t.press(DOWN)
        t.until(marked("b2"), 15)
        t.press(F7)
        url = self.opened(t=t)
        self.assertIn("//b2.localhost:", url)
        t.until("⇄ b2", 15)
        t.until("b2 im Browser geöffnet")
        t.press(ENTER)                                          # its CLI, with the same tunnel
        t.until("SSH", 40)
        t.press(F7)
        self.assertEqual(urlsplit(url).port, urlsplit(self.opened(2, t=t)).port)
        t.press(F6)
        t.until("● b2 läuft", 15)
        t.press(F6)
        t.until("SSH", 15)
        t.settle()
        t.press(ESC)
        t.until("⇄ b2", 20)
        t.kill()                                                # even a hard end leaves nothing behind
        self.closed(url)

    def test_ctrl_c_does_not_close_the_tunnel(self):
        self.other()
        t = self.open()
        t.press(F5)
        t.until(marked("web1"))
        t.press(F7)
        url = self.opened(t=t)
        t.until("web1 im Browser geöffnet")
        t.press(ENTER)
        t.until("SSH", 40)
        t.settle()
        t.press("\x03")                                         # ends the CLI over there
        t.until("⇄ web1", 30)
        self.assertEqual(403, ask(url)[0])

    def test_without_a_desktop_the_device_names_the_command(self):
        self.other()
        del self.home.extra["DISPLAY"]
        t = self.open("@web1", cols=250)
        t.press(F7)
        t.until("local-ui --tunnel", 20)
        line = t.line("local-ui --tunnel").strip()
        t.kill()
        port = re.search(r"--port (\d+)", line)[1]
        here = free_port()                                      # both computers are the same one in this test
        self.assertIn(f"-L 127.0.0.1:{port}:127.0.0.1:{port} ", line)
        line = line.replace(f"-L 127.0.0.1:{port}:", f"-L 127.0.0.1:{here}:")
        mine = Terminal(self, ["/bin/sh", "-c", line], self.home.env(), self.home.root, cols=200)
        mine.until("/?key=", 60)
        url = re.search(r"http://\S+\.localhost:\d+/\?key=[\w-]+", mine.text())[0].replace(f":{port}/", f":{here}/")
        self.enter(url)
        mine.press(ENTER)
        mine.until(lambda s: s.count("/?key=") == 2, 15)
        mine.press("\x03")
        mine.exit()
        self.closed(url)


class RefusedTest(TunnelCase):

    def message(self, text):
        t = self.open(cols=200)
        t.press(F5)
        t.until(marked("web1"))
        t.press(F7)
        t.until(text, 60)
        self.assertFalse(self.seen.exists())
        t.press(ESC)
        t.until("Enter starten")
        return t

    def signed_in(self, home, name, level=1):
        """A user of this ToolBox and the session that `tb login` leaves."""
        home.python(f"""
import asyncio
from toolboxv2 import get_app
from toolboxv2.mods.CloudM.LogInSystem import _LOGIN, _cli_ns
from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
from toolboxv2.mods.CloudM.auth.models import UserData
from toolboxv2.mods.CloudM.auth.user_store import _save_user
user = UserData(user_id="usr_" + {name!r}, username={name!r}, email="a@example.org", level={level})
asyncio.run(_save_user(get_app(), user))
_cli_ns().set_json(_LOGIN + {name!r}, {{**_generate_tokens(user), "level": {level}}})
out(1)""")

    def test_another_account(self):
        there = self.other()
        self.signed_in(there, "Anna")
        self.message("Dort ist Anna angemeldet, hier niemand")
        self.signed_in(self.home, "Bert")
        self.message("Dort ist Anna angemeldet, hier Bert")
        p = there.tb("manifest", "set", "services.manager.live_ui_accounts", "carl,bert")
        self.assertEqual(0, p.returncode, p.stdout + p.stderr)
        t = self.open()
        t.press(F5)
        t.until(marked("web1"))
        t.press(F7)
        self.enter(self.opened(t=t))

    def test_the_same_account(self):
        """And the admin of `tb login` over there is the admin in the browser."""
        self.signed_in(self.other(), "Anna", -1)
        self.signed_in(self.home, "anna")
        t = self.open()
        t.press(F5)
        t.until(marked("web1"))
        t.press(F7)
        url = self.opened(t=t)
        person = json.loads(ask(url, "/api/local/settings", Cookie=self.enter(url))[2])["person"]
        self.assertEqual((True, "Anna"), (person["admin"], person["name"]))

    def test_reasons(self):
        self.device(tb=self.sshd.program("old", "#!/bin/sh\necho 'unrecognized arguments: --tunnel' >&2\nexit 2\n"))
        self.message("zu alt")
        self.device(tb="/gibts/nicht/tb")
        self.message("nicht gefunden")
        self.sshd.client("stranger")
        self.message("SSH-Schlüssel")

    def test_a_server_that_allows_no_tunnel(self):
        config = self.sshd.root / "sshd_config"
        self.sshd.close()
        config.write_text(config.read_text() + "AllowTcpForwarding no\n")
        self.sshd.log = open(self.sshd.root / "sshd.log", "wb")
        self.sshd.proc = subprocess.Popen([shutil.which("sshd") or "/usr/sbin/sshd", "-D", "-e", "-f", config],
                                          stdin=subprocess.DEVNULL, stdout=self.sshd.log, stderr=self.sshd.log)
        wait_for(self.sshd._listens, 10, "sshd listens")
        there = self.other()
        self.message("AllowTcpForwarding")
        wait_for(lambda: not self.processes(there), 15, "localUI over there ends")


class BrowserTest(TunnelCase):

    def test_seen_and_used_in_a_real_browser(self):
        """The address F7 opens, in Chromium: every part loads through the tunnel, a function runs over there."""
        from playwright.sync_api import sync_playwright
        there = self.other("c0")
        t = self.open()
        t.press(F5)
        t.until(marked("c0"))
        t.press(F7)
        url = self.opened(t=t)
        with sync_playwright() as pw:
            page = pw.chromium.launch(executable_path=os.getenv("PW_CHROMIUM") or None).new_page()
            errors, refused = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("response", lambda r: refused.append((r.status, r.url)) if r.status >= 400 else None)
            page.goto(url)
            page.locator("[data-kind=function][data-name='Probe.add'], nav, header").first.wait_for()
            self.assertEqual(url.split("?")[0], page.url.split("#")[0])
            post = """([path, data]) => fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                              body: JSON.stringify(data)}).then(r => r.json())"""
            run = page.evaluate(post, ["/api/local/run", {"kind": "function", "name": "Probe.add", "args": {"a": 40, "b": 2}}])

            def done():
                runs = page.evaluate("fetch('/api/local/runs').then(r => r.json())")["runs"]
                return next((r for r in runs if r["id"] == run["run_id"] and r["status"] != "running"), None)
            self.assertIn("42", json.dumps(wait_for(done, 60, "the run ends")))
            page.goto(url.split("?")[0] + "account")
            self.assertEqual(([], []), (errors, refused))
            page.context.clear_cookies()
            self.assertEqual(403, page.goto(url).status)
            with self.assertRaisesRegex(Exception, "HTTP_RESPONSE_CODE_FAILURE"):       # 421: only under its own name
                page.goto(f"http://localhost:{urlsplit(url).port}/")
        self.assertTrue(self.processes(there))


PROGRAM = """#!{python}
import os, signal, sys, time
if "--tunnel" in sys.argv:
    {tunnel}
if "status" in sys.argv:
    sys.exit("no")
import tty
signal.signal(signal.SIGINT, lambda *_: print("STRG-C", flush=True))
tty.setcbreak(0)
print("BEREIT", flush=True)
while True:
    b = os.read(0, 99)
    print("TASTE", ascii(b), flush=True)
    if b == b"q":
        break
"""


class SessionTest(TunnelCase):
    """The keys in the CLI of a device; a small program stands in for that CLI, `ssh` is real."""

    def start(self, tunnel, menu=False, **size):
        self.device(tb=self.sshd.program("prog", PROGRAM.format(python=sys.executable, tunnel=tunnel)))
        t = self.open(*[] if menu else ["@web1"], ready="F8" if menu else "BEREIT", **size)
        if menu:
            t.press(F5)
            t.until(marked("web1"))
            t.press(ENTER)
            t.until("BEREIT")
        return t

    def test_three_ctrl_c_belong_to_the_device_six_end_the_connection(self):
        t = self.start("pass")
        self.assertIn("6× Strg+C", t.text())
        for n in (1, 2, 3):
            t.press("\x03")
            t.until(lambda s: s.count("STRG-C") == n, 5)
        time.sleep(2.2)
        t.press("a")
        t.until("TASTE b'a'", 5)
        for _ in range(6):
            t.press("\x03")
            time.sleep(.1)
        self.assertEqual(130, t.exit())
        t = self.start("pass")
        t.press("q")
        self.assertEqual(0, t.exit())

    def test_the_whole_reason_even_if_one_goes_back_to_the_menu(self):
        why = '{"tunnel": 1, "error": "' + "lang " * 30 + 'ENDE-DER-MELDUNG"}'
        t = self.start(f"time.sleep(2); print({why!r}); sys.exit(1)", menu=True, cols=100)
        t.press(F7)
        t.until("ENDE-DER-MELDUNG", 15)
        t.until("Strg+C", 1)
        time.sleep(.5)
        t.press(F7)
        time.sleep(.5)
        t.press(F6)
        t.until("● web1 läuft")
        t.settle(1, 6)
        t.press("\x1b[20~")                                     # F9: all messages
        t.until("web1: lang", 10)

    def test_a_flood_of_f7_is_one_tab_and_shift_f7_goes_on(self):
        t = self.start("time.sleep(2); print('{\"tunnel\": 1, \"error\": \"NEIN\"}'); "
                       f"open({str(self.home.root / 'calls')!r}, 'a').write('x'); sys.exit(1)")
        for _ in range(5):
            t.press(F7)
            time.sleep(.1)
        t.press(SHIFT_F7)
        t.until("TASTE b'\\x1b[18~'", 5)
        t.until("NEIN", 15)
        time.sleep(3)
        self.assertEqual("x", (self.home.root / "calls").read_text())

    def test_permission_denied_over_there_is_not_the_key(self):
        t = self.start("sys.exit('PermissionError: Permission denied')")
        t.press(F7)
        t.until("Exit-Code 1", 20)
        self.assertNotIn("SSH-Schlüssel", t.text())


class RepairTest(TunnelCase):

    def test_ssh_config_with_forward_and_terminal(self):
        self.other()
        config = self.sshd.root / "client"
        config.write_text(config.read_text() + f"  LocalForward 127.0.0.1:{free_port()} 127.0.0.1:1\n  RequestTTY force\n")
        t = self.open("@web1")
        t.press(F7)
        self.enter(self.opened(t=t))

    def test_one_that_hangs_is_replaced(self):
        there = self.other()
        t = self.open("@web1")
        t.press(F7)
        self.enter(self.opened(t=t))
        t.gone("im Browser geöffnet", 15)
        for pid in self.processes(there):
            os.kill(pid, signal.SIGSTOP)
        t.press(F7)
        self.enter(self.opened(2, t=t))


class HostTest(CLICase):

    def test_the_manifest_cannot_open_localui_to_the_network(self):
        (self.home.path / "tb-manifest.yaml").write_text(
            "app:\n  profile: developer\nservices:\n  manager:\n    live_ui_host: 0.0.0.0\n")
        ui = UI(self.home).ready()
        self.addCleanup(ui.stop)
        self.assertIn("CRITICAL SECURITY FAILURE", ui.text())
        import psutil
        listens = {c.laddr.ip for c in psutil.Process(ui.proc.pid).net_connections() if c.status == "LISTEN"}
        self.assertEqual({"127.0.0.1"}, listens)


if __name__ == "__main__":
    unittest.main()
