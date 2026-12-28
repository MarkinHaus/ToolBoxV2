"""specs.md §7: Schluessel, Einladung, Rechte, Sperren. Jede Zeile mit Gegenprobe."""
import json
import os
import socket
import stat
import threading
import time
import unittest

import zmq
from zmq.utils import z85

from ._helpers import HELLO, ComCase, audit, handshake, knock, node


class LocalBusTest(ComCase):
    """F4, F13: nur eigene Prozesse, also nur wer die Schluesseldatei lesen darf."""

    def setUp(self):
        super().setUp()
        self.h = self.home()
        self.a, = self.spawn(self.h, "a")
        self.port = self.a("com.status()['port']")
        self.own = tuple((self.h / ".info" / "tb_com.key").read_bytes().split())

    def test_key_file(self):
        f = self.h / ".info" / "tb_com.key"
        if os.name != "nt":
            self.a("com.invite()")
            for name in ("tb_com.key", "tb_com.json", "tb_com.port"):
                self.assertEqual(stat.S_IMODE((self.h / ".info" / name).stat().st_mode), 0o600, name)
        self.assertEqual(self.a("com.address").split("/")[2], node(self.a))
        old = f.read_bytes()
        self.a.end()
        b, = self.spawn(self.h, "b")
        self.assertEqual(f.read_bytes(), old, "einmal erzeugt, dann fest")
        self.assertEqual(node(b), node(self.a))

    def test_own_key_gets_in_everybody_else_not(self):
        self.assertEqual(knock(self.port, self.own, self.own[0], [HELLO])[0]["k"], "welcome")
        self.assertEqual(knock(self.port, zmq.curve_keypair(), self.own[0], [HELLO]), [])
        self.assertEqual(knock(self.port, None, None, [HELLO]), [], "ohne CURVE")
        self.assertTrue(handshake(self.port, self.own, self.own[0]))
        self.assertFalse(handshake(self.port, zmq.curve_keypair(), self.own[0]), "schon die Tuer bleibt zu")
        self.assertEqual(self.a("com.send('x', 1)"), 0)

    def test_rejected_key_is_in_the_audit(self):
        self.a.do("from toolboxv2 import tb_logger; tb_logger.start()")
        pub, sec = zmq.curve_keypair()
        for _ in range(3):
            knock(self.port, (pub, sec), self.own[0], [HELLO], 300)
        self.a.do("tb_logger.flush(2)")
        rows = [r for r in audit(self.h) if "node.rejected" in json.dumps(r)]
        self.assertEqual(len(rows), 1, "je Schluessel hoechstens einmal je Minute")

    def test_garbage_does_not_stop_the_bus(self):
        with socket.create_connection(("127.0.0.1", self.port)) as s:
            s.sendall(os.urandom(5000))
        knock(self.port, self.own, self.own[0], [HELLO, {"k": "pub"}, {"k": "dir", "x": "run"}, {}], 300)
        self.a("com.openchannel('y', rec)")
        self.assertEqual(self.a("com.send('y', 1)"), 1)

    def test_nothing_readable_on_the_wire(self):
        """Mitschnitt zwischen Prozess und Vermittler: kein Klartext. Gegenprobe: ohne CURVE schon."""
        seen, mark = bytearray(), b"GEHEIMER-INHALT"
        srv = socket.create_server(("127.0.0.1", 0))

        def tap():
            c, _ = srv.accept()
            u = socket.create_connection(("127.0.0.1", self.port))

            def copy(x, y):
                while data := x.recv(65536):
                    seen.extend(data)
                    y.sendall(data)
            for x, y in ((c, u), (u, c)):
                threading.Thread(target=copy, args=(x, y), daemon=True).start()
        threading.Thread(target=tap, daemon=True).start()
        self.a("com.openchannel('x', rec)")
        msg = {"k": "pub", "c": "x", "r": 1, "q": 1, "j": True, "i": "1", "extra": mark.decode()}
        got = knock(srv.getsockname()[1], self.own, self.own[0], [HELLO, msg])
        self.assertEqual([m["k"] for m in got if m["k"] in ("welcome", "re")], ["welcome", "re"])
        self.assertGreater(len(seen), 500)
        self.assertNotIn(mark, bytes(seen))
        self.assertIn(mark, json.dumps(msg).encode(), "Gegenprobe: im Klartext stuende es da")


class KeyFileTest(ComCase):

    def _start_fails(self, h, *needs):
        with self.assertRaises(AssertionError) as cm:
            self.spawn(h, "z")
        for n in ("ComKeyError", *needs):
            self.assertIn(n, str(cm.exception))

    def test_broken_or_open_key_file_is_loud(self):
        h = self.home()
        a, = self.spawn(h, "a")
        a.end()
        f = h / ".info" / "tb_com.key"
        good = f.read_text(encoding="utf-8")
        for bad in ("", "Unsinn", good.split()[0] + "\n" + zmq.curve_keypair()[1].decode()):
            f.write_text(bad, encoding="utf-8")
            self._start_fails(h, "tb com invite")
            self.assertEqual(f.read_text(encoding="utf-8"), bad, "nie still neu erzeugt")
        f.write_text(good, encoding="utf-8")
        if os.name != "nt":
            f.chmod(0o644)
            self._start_fails(h, "chmod 600")
            f.chmod(0o600)
        self.spawn(h, "ok")

    def test_missing_key_with_paired_nodes_is_loud(self):
        h = self.home(nodes={"alt": {"key": "A" * 43}})
        self._start_fails(h, "com.nodes")


class PairTest(ComCase):

    def setUp(self):
        super().setUp()
        self.ha, self.hb = self.home("ha"), self.home("hb")
        self.a, self.b = self.spawn(self.ha, "a")[0], self.spawn(self.hb, "b")[0]

    def test_invite_and_join_write_the_manifest(self):
        name_b, name_a = self.pair(self.a, self.b, {"run": ["add"], "channel": ["chat.*"]})
        self.assertEqual(self.nodes_of(self.ha)[name_b],
                         {"key": node(self.b), "blocked": False, "run": ["add"], "channel": ["chat.*"], "stream": []})
        self.assertEqual(self.nodes_of(self.hb)[name_a],
                         {"key": node(self.a), "blocked": False, "run": [], "channel": [], "stream": []},
                         "Rechte nur in eine Richtung")

    def test_invitation_carries_no_rights(self):
        import base64
        text = self.a("com.invite(run=['rechnen'])")
        raw = text.removeprefix("tbc1-")
        d = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        self.assertNotIn("rechnen", json.dumps(d))
        d["rights"] = {"run": ["*"], "channel": ["*"], "stream": ["*"]}
        d["run"] = ["*"]
        fake = "tbc1-" + base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
        self.b(f"com.join({fake!r})")
        (entry,) = self.nodes_of(self.ha).values()
        self.assertEqual((entry["run"], entry["stream"]), (["rechnen"], []))

    def test_works_only_once(self):
        text = self.a("com.invite()")
        self.b(f"com.join({text!r})")
        c, = self.spawn(self.home("hc"), "c")
        self.fails("InviteError", c, f"com.join({text!r})")
        self.fails("InviteError", self.b, f"com.join({text!r})")
        self.assertEqual(len(self.nodes_of(self.ha)), 1)

    def test_expired(self):
        """Ablauf wird beim Einladenden geprueft, nicht (nur) im Text."""
        import base64
        text = self.a("com.invite()")
        raw = text.removeprefix("tbc1-")
        d = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        self.assertAlmostEqual(d["until"] - time.time(), 600, delta=10)
        self.a.end()
        f = self.ha / ".info" / "tb_com.json"
        state = json.loads(f.read_text(encoding="utf-8"))
        for i in state["invites"].values():
            i["until"] = time.time() - 1                # 10 Minuten spaeter
        f.write_text(json.dumps(state), encoding="utf-8")
        self.a, = self.spawn(self.ha, "a")
        self.fails("InviteError", self.b, f"com.join({text!r})")
        self.a("com.invite()")                              # auch nicht im Windschatten einer gueltigen
        self.fails("InviteError", self.b, f"com.join({text!r})")
        self.assertEqual(self.nodes_of(self.ha), {})

    def test_invitation_survives_a_restart(self):
        text = self.a("com.invite(run=['f'])")
        self.a.kill()
        self.a, = self.spawn(self.ha, "a2")
        self.b(f"com.join({text!r})")
        self.linked(self.a, self.b)

    def test_broken_text(self):
        text = self.a("com.invite()")
        for bad in ("", "hallo", text[:-20], text[5:]):
            self.fails("InviteError", self.b, f"com.join({bad!r})")

    def test_own_invitation(self):
        self.fails("NotAllowed", self.a, "com.join(com.invite())")

    def test_without_invitation_no_entry(self):
        """b traegt a von Hand ein, a kennt b nicht: keine Verbindung."""
        pa, pb = self.a("com.status()['port']"), self.b("com.status()['port']")
        self.manifest(self.hb, {"port": pb, "nodes": {"a": {"key": node(self.a), "address": f"127.0.0.1:{pa}"}}})
        self.until(lambda: self.b("com.status()['nodes']"))
        self.fails("NotReachable", self.b, "com.connect('a')")

    def test_rights_by_manifest(self):
        """E26: Koppeln und Rechte nur ueber das Manifest, ohne Einladung, im laufenden Betrieb."""
        self.a("com.register('f', lambda: 'lief', reach='global')")
        pa, pb = self.a("com.status()['port']"), self.b("com.status()['port']")
        self.manifest(self.ha, {"port": pa, "nodes": {"b": {"key": node(self.b), "run": ["f"]}}})
        self.manifest(self.hb, {"port": pb, "nodes": {"a": {"key": node(self.a), "address": f"127.0.0.1:{pa}"}}})
        self.linked(self.b, self.a)
        self.until(lambda: self.b("com.run('f', reach='global').result(5)") == "lief")
        self.manifest(self.ha, {"port": pa, "nodes": {"b": {"key": node(self.b)}}})
        time.sleep(0.6)
        self.fails("NotAllowed", self.b, "com.run('f', to='a').result(5)")

    def test_default_rights_from_manifest(self):
        """com.allow gilt fuer neue Nodes, wenn die Einladung nichts anderes sagt."""
        c, = self.spawn(self.home("hc", allow={"run": ["std"]}), "c")
        self.b(f"com.join({c('com.invite()')!r})")
        self.assertEqual(self.nodes_of(self.tmp / "hc").popitem()[1]["run"], ["std"])
        d, = self.spawn(self.home("hd"), "d")
        d(f"com.join({c('com.invite(channel=[' + repr('x') + '])')!r})")
        entry = next(v for v in self.nodes_of(self.tmp / "hc").values() if v["key"] == node(d))
        self.assertEqual((entry["run"], entry["channel"]), ([], ["x"]))

    def test_audit(self):
        self.a.do("from toolboxv2 import tb_logger; tb_logger.start()")
        text = self.a("com.invite(run=['f'])")
        self.b(f"com.join({text!r})")
        name, = self.nodes_of(self.ha)
        self.linked(self.b, self.a)
        self.fails("NotAllowed", self.b, "com.run('verboten', to=com.status()['nodes'][0]['name']).result(5)")
        self.a(f"com.block({name!r})")
        self.a.do("tb_logger.flush(2)")
        rows = json.dumps(audit(self.ha))
        for what in ("node.invite", "node.join", "node.denied", "node.block"):
            self.assertIn(what, rows)
        self.assertNotIn(text, rows)
        state = json.loads((self.ha / ".info" / "tb_com.json").read_text(encoding="utf-8"))
        self.assertNotIn(text[5:40], json.dumps(state))


class RightsTest(ComCase):

    def setUp(self):
        super().setUp()
        self.a, self.b = self.spawn(self.home("ha"), "a")[0], self.spawn(self.home("hb"), "b")[0]
        self.name_b, self.name_a = self.pair(
            self.a, self.b, {"run": ["ok", "bild.*"], "channel": ["chat"], "stream": ["datei"]},
            {"channel": ["chat"]})
        self.a.do("""
            for n in ("ok", "bild.klein", "nein"):
                com.register(n, lambda n=n: got.append("lief"), reach="global")
            com.register("nur.lokal", lambda: got.append("lief"))
            for n in ("chat", "privat"):
                com.openchannel(n, rec, reach="global")
            for n in ("datei", "akte"):
                com.on_stream(n, lambda s: got.append(s.readall().hex()), reach="global")
        """)

    def test_run(self):
        self.b(f"com.run('ok', to={self.name_a!r}).result(5)")
        self.b(f"com.run('bild.klein', to={self.name_a!r}).result(5)")
        self.assertEqual(self.a("got"), ["lief"] * 2)
        e = self.fails("NotAllowed", self.b, f"com.run('nein', to={self.name_a!r}).result(5)")
        self.assertIn("tb com allow", e.text)
        self.fails("NoWorker", self.b, "com.run('nein', reach='global')")
        self.assertEqual(self.a("got"), ["lief"] * 2, "lief nicht")

    def test_right_does_not_widen_the_reach_of_a_function(self):
        self.a(f"com.allow({self.name_b!r}, run=['*'])")
        self.fails("NoWorker", self.b, f"com.run('nur.lokal', to={self.name_a!r}).result(5)")
        self.assertEqual(self.a("got"), [])
        self.b(f"com.run('nein', to={self.name_a!r}).result(5)")

    def test_channel(self):
        self.until(lambda: self.b("com.send('chat', 1, reach='global')") == 1)
        self.b(f"com.send('chat', 2, to={self.name_a!r})")
        self.assertEqual(self.b("com.send('privat', 3, reach='global')"), 0)
        self.fails("NotAllowed", self.b, f"com.send('privat', 4, to={self.name_a!r})")
        time.sleep(0.2)
        self.assertEqual([g[1] for g in self.a("got")], [1, 2])

    def test_channel_right_also_covers_listening(self):
        """Ein Node hoert nur Kanaele, die ihm der Absender erlaubt."""
        for n in ("chat", "privat"):
            self.b(f"com.openchannel({n!r}, rec, reach='global')")
        self.until(lambda: self.a("com.send('chat', 1, reach='global')") == 2)
        self.assertEqual(self.a("com.send('privat', 2, reach='global')"), 1)
        time.sleep(0.2)
        self.assertEqual([g[1] for g in self.b("got")], [1])

    def test_broadcast_only_to_nodes_the_sender_allows(self):
        """`global` heisst: an alle gekoppelten Nodes, denen ICH den Kanal erlaube."""
        self.until(lambda: self.b("com.send('chat', 1, reach='global')") == 1)
        self.b(f"com.allow({self.name_a!r}, channel=[])")
        self.assertEqual(self.b("com.send('chat', 2, reach='global')"), 0)
        self.b(f"com.send('chat', 3, to={self.name_a!r})")          # ausdruecklich genannt: geht
        time.sleep(0.2)
        self.assertEqual([g[1] for g in self.a("got")], [1, 3])

    def test_stream(self):
        self.assertEqual(self.b(f"com.send_stream({self.name_a!r}, 'datei', io.BytesIO(b'abc'))"), 3)
        self.fails("NotAllowed", self.b, f"com.send_stream({self.name_a!r}, 'akte', io.BytesIO(b'abc'))")
        self.assertEqual(self.a("got"), [b"abc".hex()])

    def test_names_of_forbidden_things_are_not_shown(self):
        self.until(lambda: self.b(f"com.list_channels({self.name_a!r})") == ["chat"])
        self.assertNotIn("privat", self.b("com.list_channels()"))

    def test_nothing_leaves_the_machine_by_default(self):
        """Standard-Ebene ist ueberall `lokal`."""
        self.until(lambda: self.b("com.send('chat', 0, reach='global')") == 1)
        self.assertEqual(self.b("com.send('chat', 1)"), 0)
        self.fails("NoWorker", self.b, "com.run('ok')")

    def test_error_text_hides_local_paths(self):
        self.a.do("""
            def f(): raise OSError("kaputt: /home/geheim/plan.txt")
            com.register("bild.x", f, reach="global")
        """)
        e = self.fails("TaskFailed", self.b, f"com.run('bild.x', to={self.name_a!r}).result(5)")
        self.assertIn("OSError", e.text)
        self.assertNotIn("geheim", e.text)

    def test_sender_cannot_be_forged(self):
        """b behauptet, ein Prozess von a zu sein: a sieht trotzdem b."""
        key = tuple((self.b.home / ".info" / "tb_com.key").read_bytes().split())
        port = self.a("com.status()['port']")
        hello = {"k": "hello", "way": "lan", "addrs": []}
        lie = {"k": "dir", "x": "msg", "t": self.a.address, "f": self.a.address, "n": "chat", "i": "1", "j": True}
        ctx = zmq.Context()
        s = ctx.socket(zmq.DEALER)
        s.linger = 0
        s.curve_publickey, s.curve_secretkey = key
        s.curve_serverkey = z85.encode(__import__("base64").urlsafe_b64decode(node(self.a) + "="))
        s.connect(f"tcp://127.0.0.1:{port}")
        for m in (hello, lie):
            s.send_multipart([json.dumps(m).encode(), b'"luege"'])
        self.until(lambda: self.a("got"))
        ctx.destroy(0)
        self.assertTrue(self.a("got[0][2]").startswith(f"tb://{node(self.b)}/"), self.a("got"))

    def test_block(self):
        """Sperren: Link zu, laufende Aufgabe abgebrochen, bleibt gesperrt, auch nach Neustart."""
        self.a.do("""
            async def lang():
                try: await asyncio.sleep(30)
                except asyncio.CancelledError: got.append("weg"); raise
            com.register("bild.lang", lang, reach="global")
        """)
        self.b.do(f"t = com.run('bild.lang', to={self.name_a!r})")
        self.until(lambda: self.a("com.status()['processes'][0]['tasks']") == 1)
        self.a(f"com.block({self.name_b!r})")
        self.until(lambda: self.a("got") == ["weg"], 3)
        self.assertEqual([n["way"] for n in self.a("com.status()['nodes']")], [None])
        time.sleep(1.5)                                 # b versucht es wieder
        self.assertEqual([n["way"] for n in self.a("com.status()['nodes']")], [None])
        text = self.a("com.invite(run=['*'])")          # offene Einladung oeffnet keine Hintertuer
        with self.assertRaises(Exception) as cm:
            self.b(f"com.join({text!r})")
        self.assertEqual(cm.exception.type, "InviteError")
        self.assertTrue(self.nodes_of(self.a.home)[self.name_b]["blocked"])


if __name__ == "__main__":
    unittest.main()
