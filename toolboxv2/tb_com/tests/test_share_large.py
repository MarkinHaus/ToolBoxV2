"""specs.md §17 „share und große Pakete“: Der Sender hält das Paket nicht im RAM (§15: <= 64 MiB)."""
import sys
import unittest

from .test_share import OPEN
from ._helpers import ComCase

RIGHTS = {"channel": ["share.notiz"], "stream": ["share.notiz"]}
PEAK = ("__import__('psutil').Process().memory_info().peak_wset // 1024" if sys.platform == "win32" else
        "__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss")


class LargeShareTest(ComCase):

    def test_large_file_does_not_fill_the_ram(self):
        a, = self.spawn(self.home("ha"), "a", fresh=True)    # der Hoechststand gilt ab Prozessstart
        b, = self.spawn(self.home("hb"), "b", fresh=True)
        name_b, name_a = self.pair(a, b, RIGHTS, RIGHTS)
        for p in (a, b):
            p.do(OPEN)
        a.do("""
            import hashlib
            part, want = os.urandom(1 << 20), hashlib.sha256()
            with ns.open_writer("film") as f:
                for _ in range(200):
                    f.write(part); want.update(part)
        """)
        b.do(f"sh = tb_com.share(com, store, 'notiz', [{name_a!r}])")
        before = [p(PEAK) for p in (a, b)]
        a.do(f"sh = tb_com.share(com, store, 'notiz', [{name_b!r}])")
        self.until(lambda: b("ns.exists('film')"), 60)
        for p, old in zip((a, b), before):
            self.assertLessEqual((p(PEAK) - old) / 1024, 64, f"{p.app}: MiB")
        b.do("""
            import hashlib
            got = hashlib.sha256()
            with ns.open_reader("film") as f:
                while part := f.read(1 << 20):
                    got.update(part)
        """)
        self.assertEqual(b("got.hexdigest()"), a("want.hexdigest()"))
        self.until(lambda: not a("[p.name for p in store.blob_dir.glob('*.tmp')]"), 10)

    def test_the_second_to_share_brings_what_it_already_holds(self):
        """Fund 2026-12-29: Wer seine alten Daten als Zweiter teilt, sagte es niemandem."""
        a, = self.spawn(self.home("ha"), "a")
        b, = self.spawn(self.home("hb"), "b")
        name_b, name_a = self.pair(a, b, RIGHTS, RIGHTS)
        for p in (a, b):
            p.do(OPEN)
        a("ns.set_json('alt', 1)")
        b.do(f"sh = tb_com.share(com, store, 'notiz', [{name_a!r}])")
        a.do(f"sh = tb_com.share(com, store, 'notiz', [{name_b!r}])")
        self.until(lambda: b("ns.get_json('alt')") == 1, 5)


if __name__ == "__main__":
    unittest.main()
