"""specs.md §8: Wege zwischen Nodes. LAN, eigenes Relay, direkt durch NAT.

RelayTest laeuft ueberall: Zwei Nodes auf einem Rechner, die einander nur ueber das Relay kennen.
NatTest baut unter Linux zwei Router nach und braucht dafuer Rechte; sonst sichtbar uebersprungen.
"""
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from ._helpers import TB_PKG_DIR, ComCase, kill, node

_RELAY = """
import sys, types
pkg = types.ModuleType("toolboxv2"); pkg.__path__ = [sys.argv[1]]; sys.modules["toolboxv2"] = pkg
from toolboxv2.tb_com import cli
sys.exit(cli.main(["relay", *sys.argv[2:]]))
"""


def elsewhere(text: str) -> str:
    """Dieselbe Einladung, gelesen auf einem Rechner, fuer den die Adressen nicht gelten."""
    raw = text.removeprefix("tbc1-")
    d = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
    d["addrs"] = []
    return "tbc1-" + base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")


class LanTest(ComCase):

    def setUp(self):
        super().setUp()
        self.a = self.spawn(self.home("ha", listen="lan", dead_s=2), "a")[0]
        self.b = self.spawn(self.home("hb", dead_s=2), "b")[0]
        self.name_b, self.name_a = self.pair(self.a, self.b, {"run": ["*"], "channel": ["*"], "stream": ["*"]},
                                             {"run": ["*"], "channel": ["*"], "stream": ["*"]})

    def test_way_and_connect(self):
        self.assertEqual(self.linked(self.a, self.b), "lan")
        self.b(f"com.connect({self.name_a!r})")
        self.b(f"com.connect('tb://{node(self.a)}')")
        self.fails("NotReachable", self.b, "com.connect('fremd')")

    def test_level_netzwerk(self):
        """`lokal` bleibt hier, `netzwerk` erreicht einen Node im selben Netz (E22)."""
        self.a("com.register('l', lambda: 1)")
        self.a("com.register('n', lambda: 2, reach='netzwerk')")
        self.until(lambda: self._offers("n"))
        self.assertEqual(self.b("com.run('n', reach='netzwerk').result(5)"), 2)
        self.fails("NoWorker", self.b, "com.run('l', reach='global')")
        self.fails("NoWorker", self.b, "com.run('n', reach='lokal')")

    def _offers(self, name):
        try:
            self.b(f"com.run({name!r}, reach='global').result(5)")
            return True
        except Exception as e:
            self.assertEqual(e.type, "NoWorker")

    def test_near_before_far(self):
        """Gleichstand: der eigene Rechner kommt zuerst dran."""
        for p in (self.a, self.b):
            p(f"com.register('f', lambda: {p.app!r}, reach='global')")
        self.until(lambda: self.b("com.run('f', to=%r).result(5)" % self.name_a) == "a")
        self.assertEqual(self.b("[com.run('f', reach='global').result(5) for _ in range(5)]"), ["b"] * 5)

    def test_node_dies(self):
        """Der ganze Node ist weg: NodeLost nach dead_s, nicht sofort und nicht nie."""
        self.a("com.register('f', lambda: time.sleep(60), reach='global')")
        self.b.do(f"t = com.run('f', to={self.name_a!r}); ev = []; com.on_node(lambda *a: ev.append(a))")
        self.until(lambda: self.a("com.status()['processes'][0]['tasks']") == 1)
        self.a.kill()
        t = time.monotonic()
        e = self.fails("NodeLost", self.b, "t.result(20)")
        self.assertGreater(time.monotonic() - t, 0.5)
        self.assertLess(time.monotonic() - t, 5)
        self.assertIn("com.task", e.text)
        self.until(lambda: self.b("ev") == [[f"tb://{node(self.a)}", False]], 2, "on_node meldet es")
        self.fails("NotReachable", self.b, f"com.run('f', to={self.name_a!r})")

    def test_process_dies_on_the_other_node(self):
        """Nur der Prozess ist tot, der Node lebt: ProcessLost."""
        c, = self.spawn(self.a.home, "c")
        c("com.register('f', lambda: time.sleep(60), reach='global')")
        self.b.do(f"t = com.run('f', to={self.name_a!r})")
        self.until(lambda: c("[p['tasks'] for p in com.status()['processes'] if p['app'] == 'c']") == [1])
        c.kill()
        self.fails("ProcessLost", self.b, "t.result(20)")

    def test_short_break_is_no_error(self):
        """Vermittler drueben faellt aus, der Prozess mit der Aufgabe lebt: Ergebnis kommt."""
        c, = self.spawn(self.a.home, "c")
        c("com.register('f', lambda: (got.append(1), time.sleep(1.5), 'da')[2], reach='global')")
        self.b.do(f"t = com.run('f', to={self.name_a!r})")
        self.until(lambda: c("got"))
        self.a.kill()
        self.assertEqual(self.b("t.result(20)"), "da")
        self.assertEqual(c("got"), [1], "genau ein Lauf")

    def test_look_again_after_node_lost(self):
        """Verbindung lange weg -> NodeLost; kommt sie wieder, liefert com.task(id) das Ergebnis."""
        c, = self.spawn(self.a.home, "c")
        c("com.register('f', lambda: (got.append(1), time.sleep(0.5), 'da')[2], reach='global')")
        self.b.do(f"t = com.run('f', to={self.name_a!r})")
        self.until(lambda: c("got"))
        for p in (self.a, c):                       # eingefroren: wie Netz weg, aber nichts verloren
            os.kill(p.pid, 19)
        try:
            self.fails("NodeLost", self.b, "t.result(20)")
        finally:
            for p in (self.a, c):
                os.kill(p.pid, 18)
        self.linked(self.b, self.a)
        self.assertEqual(self.b("com.task(t.id).result(10)"), "da")
        self.assertEqual(c("got"), [1])
        self.fails("KeyError", self.b, "com.task('gibtsnicht')")

    test_look_again_after_node_lost = unittest.skipIf(
        sys.platform == "win32", "Prozesse einfrieren geht so nur unter Linux/macOS")(test_look_again_after_node_lost)

    def test_stream_breaks_with_node_and_continues(self):
        """§15: Unterbrechung nach der Haelfte, dann Fortsetzen; Pruefsumme stimmt."""
        import hashlib
        data = os.urandom(1 << 20) * 30
        src, dst = self.tmp / "src", self.tmp / "dst"
        src.write_bytes(data)
        code = f"""
            def save(s):
                with open({str(dst)!r}, "r+b" if s.offset else "wb") as f:
                    f.seek(s.offset)
                    while d := s.read(1 << 20): f.write(d); f.flush(); got.append(s.offset); time.sleep(60 if len(got) == 15 and s.offset == 15 << 20 else 0)
            com.on_stream("d", save, reach="global")
        """
        self.a.do(code)
        call = f"com.send_stream({self.name_a!r}, 'd', open({str(src)!r}, 'rb'), offset={{}})"
        self.b.begin(call.format(0))
        self.until(lambda: self.a("len(got)") >= 15)     # haelt dort an; 14 Teile sind bestaetigt
        self.a("com.status()")                           # gleicher Weg wie die Bestaetigungen, hinter ihnen
        time.sleep(0.2)
        self.a.kill()
        with self.assertRaises(Exception) as cm:
            self.b._answer(20)
        e = cm.exception
        self.assertEqual(e.type, "StreamBroken")
        self.assertGreaterEqual(e.offset, 14 << 20)
        self.a, = self.spawn(self.a.home, "a2")
        self.linked(self.b, self.a)
        self.a.do(code)
        self.assertEqual(self.b(call.format(e.offset)), len(data))
        self.assertEqual(hashlib.sha256(dst.read_bytes()).digest(), hashlib.sha256(data).digest())

    def test_both_restart(self):
        """Beide neu gestartet: sie finden sich ohne Zutun wieder."""
        for p in (self.a, self.b):
            p.end()
        self.a, = self.spawn(self.a.home, "a")
        self.b, = self.spawn(self.b.home, "b")
        self.linked(self.a, self.b)
        self.linked(self.b, self.a)


class Tap:
    """Leitung mit Mitschnitt vor dem Relay."""

    def __init__(self, port: int):
        self.seen, self.target = bytearray(), port
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            try:
                u = socket.create_connection(("127.0.0.1", self.target))
            except OSError:                         # Relay gerade weg
                c.close()
                continue
            for x, y in ((c, u), (u, c)):
                threading.Thread(target=self._copy, args=(x, y), daemon=True).start()

    def _copy(self, x, y):
        try:
            while data := x.recv(1 << 16):
                self.seen.extend(data)
                y.sendall(data)
        except OSError:
            pass                                    # Verbindung beendet
        finally:
            for s in (x, y):
                try:
                    s.shutdown(socket.SHUT_RDWR)    # close() allein beendet ein laufendes recv nicht
                except OSError:
                    pass                            # schon zu
                s.close()


class RelayTest(ComCase):

    def setUp(self):
        super().setUp()
        self.hr = self.home("relay")
        self.port = self._relay_start()
        self.tap = Tap(self.port)
        self.addCleanup(self.tap.srv.close)
        relay = f"127.0.0.1:{self.tap.port}"
        self.a = self.spawn(self.home("ha", relay=relay, dead_s=3), "a")[0]
        self.b = self.spawn(self.home("hb", relay=relay, dead_s=3), "b")[0]

    def _relay_start(self, port=0):
        self.relay = subprocess.Popen(
            [sys.executable, "-I", "-c", _RELAY, str(TB_PKG_DIR), "--port", str(port)],
            env={**self.env, "TB_HOME": str(self.hr)}, stdout=subprocess.PIPE, text=True, cwd=str(self.tmp))
        self.addCleanup(self._relay_stop, self.relay)
        return int(self.relay.stdout.readline().split("port ")[1].split(",")[0])

    @staticmethod
    def _relay_stop(r):
        kill(r)
        r.stdout.close()

    def _allow(self, p):
        r = subprocess.run([sys.executable, "-I", "-c", _RELAY, str(TB_PKG_DIR), "allow", node(p)],
                           env={**self.env, "TB_HOME": str(self.hr)}, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)

    def _pair_over_relay(self):
        self._allow(self.a)
        text = self.a("com.invite(run=['*'], channel=['*'], stream=['*'])")     # gilt sofort
        name_a = self.b(f"com.join({elsewhere(text)!r}, channel=['*'], run=['*'], stream=['*'])", 40)
        self.linked(self.b, self.a)
        return name_a

    def test_pair_and_work_without_common_network(self):
        name_a = self._pair_over_relay()
        self.a("com.register('n', lambda: 1, reach='netzwerk')")
        self.a("com.register('g', lambda x: x, reach='global')")
        self.assertEqual(self.b(f"com.run('g', 'GEHEIMES-WORT', to={name_a!r}).result(10)"), "GEHEIMES-WORT")
        if self.linked(self.b, self.a) != "lan":
            self.fails("NoWorker", self.b, f"com.run('n', to={name_a!r}).result(10)")   # E22

    def test_relay_sees_no_content(self):
        """Mitschnitt vor dem Relay: 5 MiB gehen durch, das Wort ist nicht dabei."""
        name_a = self._pair_over_relay()
        self.a("com.on_stream('d', lambda s: got.append(len(s.readall())), reach='global')")
        before = len(self.tap.seen)
        self.b(f"com.send_stream({name_a!r}, 'd', io.BytesIO(b'GEHEIMES-WORT' * 400_000))", 60)
        self.assertEqual(self.a("got"), [13 * 400_000])
        if len(self.tap.seen) - before < 5_000_000:
            self.skipTest("ging schon direkt; Relay-Weg prueft NatTest")
        self.assertNotIn(b"GEHEIMES-WORT", bytes(self.tap.seen))

    def test_relay_only_for_known_nodes(self):
        e = self.fails("NotReachable", self.a, "com.invite()")
        self.assertIn(f"tb com relay allow {node(self.a)}", e.text)

    def test_ticket_is_for_one_call(self):
        """Eine Einladung oeffnet das Relay genau einmal; danach zaehlt der eingetragene Schluessel."""
        self._pair_over_relay()
        allowed = json.loads((self.hr / ".info" / "tb_com_relay.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(allowed), sorted([node(self.a), node(self.b)]))

    def test_forged_node_key_is_refused(self):
        """Wer nur den oeffentlichen Schluessel kennt, kommt am Relay nicht als dieser Node herein."""
        self._allow(self.a)
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            f = s.makefile("rw")
            json.loads(f.readline())
            f.write(json.dumps({"key": node(self.a), "mac": "0" * 64, "op": "wait"}) + "\n")
            f.flush()
            self.assertFalse(json.loads(f.readline())["ok"])

    def test_relay_restart(self):
        """Relay neu gestartet: Nodes kommen von selbst zurueck."""
        name_a = self._pair_over_relay()
        self._relay_stop(self.relay)
        self.port = self.tap.target = self._relay_start(self.port)
        self.a("com.register('g', lambda: 'da', reach='global')")

        def works():
            try:
                return self.b(f"com.run('g', to={name_a!r}).result(5)") == "da"
            except Exception as e:
                self.assertIn(e.type, ("NotReachable", "NodeLost", "TimeoutError"))
        self.until(works, 30, "wieder verbunden")


# ---------------------------------------------------------------------- NAT-Nachbau

_LAB = r"""
set -e
mount -t tmpfs none /run; mkdir -p /run/netns
for n in r na nb a b; do ip netns add $n; ip -n $n link set lo up; done
ip link add br0 type bridge; ip link set br0 up
wan() { ip link add $1w type veth peer name w netns $1; ip link set $1w master br0 up
        ip -n $1 addr add $2/24 dev w; ip -n $1 link set w up; }
wan r 203.0.113.1; wan na 203.0.113.10; wan nb 203.0.113.20
i=1
for x in a b; do
  ip -n n$x link add lan0 type veth peer name eth0 netns $x
  ip -n n$x addr add 192.168.$i.1/24 dev lan0; ip -n n$x link set lan0 up
  ip -n $x addr add 192.168.$i.2/24 dev eth0; ip -n $x link set eth0 up
  ip -n $x route add default via 192.168.$i.1
  E="ip netns exec n$x"; $E sysctl -qw net.ipv4.ip_forward=1
  $E iptables -t nat -A POSTROUTING -o w -p tcp -j MASQUERADE $NAT_RANDOM
  $E iptables -P FORWARD DROP; $E iptables -A FORWARD -i lan0 -j ACCEPT
  $E iptables -A FORWARD -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
  $E iptables -A INPUT -i w -j DROP
  i=2
done
echo LAB
exec "$@"
"""


def _lab_possible() -> str:
    if sys.platform != "linux":
        return "NAT-Nachbau gibt es nur unter Linux"
    missing = [t for t in ("unshare", "ip", "iptables", "sysctl") if not shutil.which(t)]
    if missing:
        return f"fuer den NAT-Nachbau fehlt: {', '.join(missing)}"
    if subprocess.run(["unshare", "-nm", "true"], capture_output=True).returncode:
        return "NAT-Nachbau braucht root (unshare -nm)"
    return ""


_WHY = _lab_possible()


@unittest.skipIf(_WHY, _WHY)
class NatTest(unittest.TestCase):
    """Zwei Nodes hinter je einem eigenen Router, eingehend gesperrt, Relay in der Mitte."""

    def _run_lab(self, random_ports: bool) -> dict:
        r = subprocess.run(
            ["unshare", "-nm", "bash", "-c", _LAB, "lab", sys.executable, "-m",
             "toolboxv2.tb_com.tests.nat_lab"], capture_output=True, text=True, timeout=110,
            cwd=str(TB_PKG_DIR.parent), env={**os.environ, "NAT_RANDOM": "--random-fully" if random_ports else ""})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def _common(self, d):
        self.assertFalse(d["reachable_without_help"], "Gegenprobe: der Router sperrt wirklich")
        self.assertEqual(d["result"], "GEHEIMES-WORT")
        self.assertEqual(d["stream"], 20 << 20)
        self.assertEqual(d["netzwerk"], "NoWorker")

    def test_normal_nat_ends_up_direct(self):
        d = self._run_lab(False)
        self._common(d)
        self.assertEqual(d["way"], "direkt")

    def test_hard_nat_stays_on_the_relay(self):
        """Zufaellige Ports: direkt unmoeglich, das Relay traegt, ohne den Inhalt zu sehen."""
        d = self._run_lab(True)
        self._common(d)
        self.assertEqual(d["first_way"], "relay")
        self.assertEqual(d["way"], "relay")
        self.assertGreater(d["relay_bytes"], 20 << 20)
        self.assertEqual(d["plain_on_relay"], 0)


if __name__ == "__main__":
    unittest.main()
