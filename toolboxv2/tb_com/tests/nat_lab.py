"""Ablauf im NAT-Nachbau (test_link.NatTest). Laeuft im isolierten Netz, druckt eine JSON-Zeile."""
import json
import subprocess
import sys
import time

from . import test_link
from ._helpers import TB_PKG_DIR, ComCase, node


def ns(name):
    return ("ip", "netns", "exec", name)


# Relay hinter einem Mitschnitt im selben Netz-Namensraum: 9010 -> 9011
_TAP = """
import socket, threading, sys
seen = [0, 0]
def copy(x, y):
    tail = b""
    try:
        while d := x.recv(1 << 18):
            seen[0] += len(d); seen[1] += (tail + d).count(b"GEHEIMES-WORT"); tail = d[-12:]; y.sendall(d)
    except OSError: pass
    for s in (x, y):
        try: s.shutdown(2)
        except OSError: pass
def count():
    for _ in sys.stdin: print(*seen, flush=True)
threading.Thread(target=count, daemon=True).start()
"""


class Lab(ComCase):

    def runTest(self):
        hr = self.home("relay")
        env = {**self.env, "TB_HOME": str(hr)}
        # Das Relay muss die echten Absender sehen, darum zaehlt der Mitschnitt im Relay-Prozess selbst.
        code = _TAP + test_link._RELAY.replace("sys.exit(", """
from toolboxv2.tb_com import relay
class Counting(socket.socket): pass
def splice(a, b):
    t = threading.Thread(target=copy, args=(a, b), daemon=True); t.start(); copy(b, a); t.join(); a.close(); b.close()
relay.splice = splice
sys.exit(""")
        rel = subprocess.Popen([*ns("r"), sys.executable, "-I", "-c", code, str(TB_PKG_DIR)], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(self.tmp))
        self.addCleanup(rel.kill)
        rel.stdout.readline()
        cfg = {"relay": "203.0.113.1:9010", "listen": "lan", "dead_s": 5}
        a = self.spawn(self.home("ha", **cfg), "a", wrap=ns("a"))[0]
        b = self.spawn(self.home("hb", **cfg), "b", wrap=ns("b"))[0]
        port = b("com.status()['port']")
        a.do(f"""
            import socket
            s = socket.socket(); s.settimeout(1)
            r = s.connect_ex(("203.0.113.20", {port})) == 0 or s.connect_ex(("192.168.2.2", {port})) == 0
        """)
        out = {"reachable_without_help": a("r")}
        r = subprocess.run([*ns("r"), sys.executable, "-I", "-c", test_link._RELAY, str(TB_PKG_DIR), "allow",
                            node(a)], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        every = "run=['*'], channel=['*'], stream=['*']"
        text = a(f"com.invite({every})")
        name_a = b(f"com.join({text!r}, {every})", 60)
        out["first_way"] = self.linked(b, a)
        a("com.register('g', lambda x: x, reach='global')")
        a("com.register('n', lambda: 1, reach='netzwerk')")
        a("com.on_stream('d', lambda s: got.append(len(s.readall())), reach='global')")
        out["result"] = b(f"com.run('g', 'GEHEIMES-WORT', to={name_a!r}).result(10)")
        try:
            b(f"com.run('n', to={name_a!r}).result(10)")
            out["netzwerk"] = "lief"
        except Exception as e:
            out["netzwerk"] = e.type
        end = time.monotonic() + 12
        while time.monotonic() < end and self.linked(b, a) != "direkt":
            time.sleep(0.2)
        out["way"] = self.linked(b, a)
        out["stream"] = b(f"com.send_stream({name_a!r}, 'd', io.BytesIO((b'GEHEIMES-WORT' * 1700000)[:20 << 20]))", 60)
        rel.stdin.write("?\n")
        rel.stdin.flush()
        out["relay_bytes"], out["plain_on_relay"] = map(int, rel.stdout.readline().split())
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    lab = Lab()
    import unittest
    res = unittest.TextTestRunner(stream=sys.stderr).run(lab)
    sys.exit(not res.wasSuccessful())
