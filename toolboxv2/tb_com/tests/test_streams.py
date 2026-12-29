"""specs.md §5: Stroeme. Vollstaendig, in Reihenfolge, fortsetzbar, ohne alles im RAM."""
import hashlib
import secrets
import sys
import unittest

from ._helpers import HELLO, ComCase, knock

SAVE = """
    def save(s):
        h, n = hashlib.sha256(), 0
        while data := s.read(1 << 20):
            h.update(data); n += len(data)
        got.append([s.stream_name, s.sender, n, h.hexdigest()])
    com.on_stream("datei", save)
"""


class StreamTest(ComCase):

    def setUp(self):
        super().setUp()
        self.a, self.b = self.spawn(self.home(), "a", "b")
        self.src = self.tmp / "daten.bin"

    def _file(self, mib: int) -> str:
        block = bytes(range(256)) * 4096
        h = hashlib.sha256()
        with self.src.open("wb") as f:
            for i in range(mib):
                data = i.to_bytes(8, "big") + block[8:]
                f.write(data)
                h.update(data)
        return h.hexdigest()

    def test_file_arrives_complete(self):
        self.b.do(SAVE)
        sha = self._file(20)
        n = self.a(f"com.send_stream({self.b.address!r}, 'datei', open({str(self.src)!r}, 'rb'))")
        self.assertEqual(n, 20 << 20)
        self.assertEqual(self.b("got"), [["datei", self.a.address, 20 << 20, sha]],
                         "fertig heisst: der Empfaenger hat alles verarbeitet")

    def test_small_empty_and_odd_sizes(self):
        self.b.do(SAVE)
        for n in (0, 1, (1 << 20) - 1, 1 << 20, (1 << 20) + 1):
            self.assertEqual(self.a(f"com.send_stream({self.b.address!r}, 'datei', io.BytesIO(b'z' * {n}))"), n)
            self.assertEqual(self.b("got.pop()")[2:], [n, hashlib.sha256(b"z" * n).hexdigest()])

    def test_reads_from_a_pipe(self):
        """Quelle ohne seek, die kleckerweise liefert."""
        self.b.do(SAVE)
        self.a.do(f"""
            r, w = os.pipe()
            def feed():
                with os.fdopen(w, "wb") as f:
                    for i in range(300): f.write(b"y" * 7000); f.flush()
            threading.Thread(target=feed).start()
            n = com.send_stream({self.b.address!r}, "datei", os.fdopen(r, "rb", 0))
        """)
        self.assertEqual(self.a("n"), 2_100_000)
        self.assertEqual(self.b("got")[0][3], hashlib.sha256(b"y" * 2_100_000).hexdigest())

    def test_wrong_checksum_is_an_error_on_both_sides(self):
        """Was ankommt, passt nicht zur Pruefsumme: der Leser bekommt StreamBroken, der Sender ein Nein."""
        self.b.do("""
            def cb(s):
                try: s.readall(); got.append("angenommen")
                except tb_com.StreamBroken as e: got.append("abgelehnt"); raise
            com.on_stream("roh", cb)
        """)
        key = tuple((self.b.home / ".info" / "tb_com.key").read_bytes().split())
        port = self.b("com.status()['port']")
        for sha, want, end in ((hashlib.sha256(b"abc").hexdigest(), "angenommen", "fin"),
                               ("0" * 64, "abgelehnt", "stop")):
            sid = secrets.token_hex(8)
            chunk = {"k": "dir", "x": "chunk", "t": self.b.address, "i": sid}
            back = knock(port, key, key[0], [
                HELLO, {"k": "dir", "x": "open", "t": self.b.address, "n": "roh", "i": "1", "s": sid, "o": 0},
                ({**chunk, "n": 0}, b"abc"), {**chunk, "n": 1, "sha": sha}])
            self.assertEqual(self.b("got.pop()"), want)
            self.assertEqual(back[-1]["x"], end)

    def test_nobody_takes_it(self):
        self.fails("NotReachable", self.a, f"com.send_stream({self.b.address!r}, 'nix', io.BytesIO(b'x'))")

    def test_receiver_killed_then_continue(self):
        """Abbruch nach der Haelfte -> StreamBroken nennt die Stelle, ab dort geht es weiter."""
        sha, part = self._file(40), self.tmp / "ziel.bin"
        recv = f"""
            def save(s):
                with open({str(part)!r}, "r+b" if s.offset else "wb") as f:
                    f.seek(s.offset)
                    while data := s.read(1 << 20):
                        f.write(data); f.flush()
                        got.append(s.offset)
                        if STOP and s.offset >= 20 << 20: os.kill(os.getpid(), 9)
            com.on_stream("datei", save)
        """
        self.b.do("import os\nSTOP = True")
        self.b.do(recv)
        call = "com.send_stream({!r}, 'datei', open({!r}, 'rb'), offset={})"
        e = self.fails("StreamBroken", self.a, call.format(self.b.address, str(self.src), 0))
        self.assertGreater(e.offset, 10 << 20)
        self.assertLessEqual(e.offset, 20 << 20, "nicht weiter, als der Empfaenger war")
        c, = self.spawn(self.b.home, "c")
        c.do("STOP = False")
        c.do(recv)
        self.assertEqual(self.a(call.format(c.address, str(self.src), e.offset)), 40 << 20)
        self.assertEqual(hashlib.sha256(part.read_bytes()).hexdigest(), sha)
        self.assertGreater(c("got[0]"), e.offset, "nicht von vorn")

    def test_hub_killed_breaks_the_stream_loudly(self):
        """Wechsel des Vermittlers mitten im Strom: beide Seiten erfahren es."""
        b, c = self.b, self.spawn(self.a.home, "c")[0]
        c.do("""
            def slow(s):
                try:
                    while s.read(1 << 20): got.append(1); time.sleep(0.05)
                except tb_com.StreamBroken as e: got.append("broken"); raise
            com.on_stream("datei", slow)
        """)
        b.begin(f"com.send_stream({c.address!r}, 'datei', io.BytesIO(b'x' * (100 << 20)))")
        self.until(lambda: c("len(got)") > 3)
        self.a.kill()
        with self.assertRaises(Exception) as cm:
            b._answer(10)
        self.assertEqual(cm.exception.type, "StreamBroken")
        self.until(lambda: c("got[-1]") == "broken", 5)

    def test_receiver_fails(self):
        """Fehler im Empfaenger ist kein Erfolg beim Absender."""
        self.b.do("""
            def bad(s):
                s.read(10); raise RuntimeError("Platte voll")
            com.on_stream("datei", bad)
            com.on_stream("faul", lambda s: s.read(10))
        """)
        for name in ("datei", "faul"):
            self.fails("StreamBroken", self.a,
                       f"com.send_stream({self.b.address!r}, {name!r}, io.BytesIO(b'x' * (3 << 20)))")

    def test_sender_fails(self):
        """Bricht die Quelle ab, haelt der Empfaenger die Daten nicht fuer vollstaendig."""
        self.b.do("""
            def save(s):
                try:
                    while s.read(1 << 20): pass
                    got.append("vollstaendig")
                except tb_com.StreamBroken: got.append("abgebrochen")
            com.on_stream("datei", save)
        """)
        self.a.do("""
            class Bad:
                n = 0
                def read(self, k):
                    self.n += 1
                    if self.n > 3: raise OSError("Quelle weg")
                    return b"x" * k
        """)
        self.fails("OSError", self.a, f"com.send_stream({self.b.address!r}, 'datei', Bad())")
        self.until(lambda: self.b("got") == ["abgebrochen"])

    def test_two_streams_and_messages_at_once(self):
        """Ein grosser Strom haelt kleine Nachrichten nicht auf."""
        self.b.do(SAVE)
        self.b("com.openchannel('x', rec)")
        self.a.do(f"""
            res = []
            ts = [threading.Thread(target=lambda: res.append(com.send_stream({self.b.address!r},
                  "datei", io.BytesIO(b"x" * (60 << 20))))) for _ in range(2)]
            [t.start() for t in ts]; lat = []
            while any(t.is_alive() for t in ts):
                z = time.perf_counter(); com.send("x", 1); lat.append(time.perf_counter() - z)
        """)
        self.assertEqual(self.a("res"), [60 << 20] * 2)
        self.assertLess(self.a("max(lat)"), 0.5)

    def test_one_gib_fast_and_small_memory(self):
        """§15: >= 200 MiB/s, Speicherzuwachs <= 64 MiB je Prozess (auch im Vermittler)."""
        home = self.home("frisch")                     # der Hoechststand gilt ab Prozessstart: neue Prozesse
        self.a, self.b, c = self.spawn(home, "a", "b", "c", fresh=True)
        c.do(SAVE)
        peak = ("__import__('psutil').Process().memory_info().peak_wset // 1024" if sys.platform == "win32" else
                "__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss")
        self.b.do("""
            class Zeros:
                left = 1 << 30
                def read(self, n):
                    n = min(n, self.left); self.left -= n
                    return bytes(n)
        """)
        ps = (self.a, self.b, c)                       # a vermittelt
        before = [p(peak) for p in ps]
        self.b.do(f"z = time.perf_counter(); com.send_stream({c.address!r}, 'datei', Zeros()); "
                  "z = time.perf_counter() - z", timeout=60)
        self.assertGreaterEqual(1024 / self.b("z"), 200, "MiB/s")
        for p, old in zip(ps, before):
            self.assertLessEqual((p(peak) - old) / 1024, 64, f"{p.app}: MiB")


if __name__ == "__main__":
    unittest.main()
