"""specs.md §9 Fall C: ein tb_data-Namensraum, zwei Nodes. tb_data entscheidet, tb_com transportiert."""
import time
import unittest

from ._helpers import ComCase

OPEN = """
    from toolboxv2 import tb_data
    store = tb_data.open_store("app")
    ns = store.namespace("notiz")
"""


class ShareTest(ComCase):

    def setUp(self):
        super().setUp()
        self.a = self.spawn(self.home("ha", dead_s=2), "a")[0]
        self.b = self.spawn(self.home("hb", dead_s=2), "b")[0]
        rights = {"channel": ["share.notiz"], "stream": ["share.notiz"]}
        self.name_b, self.name_a = self.pair(self.a, self.b, rights, rights)
        for p in (self.a, self.b):
            p.do(OPEN)

    def _share(self, p, name):
        p.do(f"sh = tb_com.share(com, store, 'notiz', [{name!r}])")

    def _both(self):
        self._share(self.a, self.name_b)
        self._share(self.b, self.name_a)

    def _has(self, p, key, value, timeout=10.0):
        return self.until(lambda: p(f"ns.get_json({key!r})") == value, timeout, f"{p.app}: {key}={value!r}")

    def test_old_and_new_changes_both_ways(self):
        self.a("ns.set_json('alt', 1)")
        self._both()
        self._has(self.b, "alt", 1)
        self.a("ns.set_json('x', 'von a')")
        self._has(self.b, "x", "von a")
        self.b("ns.set_json('y', 'von b')")
        self._has(self.a, "y", "von b")
        self.b("ns.delete('x')")
        self._has(self.a, "x", None)

    def test_visible_within_a_second(self):
        self._both()
        self.a("ns.set_json('warm', 1)")
        self._has(self.b, "warm", 1)
        for i in range(5):
            t = time.monotonic()
            self.a(f"ns.set_json('k', {i})")
            self._has(self.b, "k", i, 5)
            self.assertLess(time.monotonic() - t, 1.0)

    def test_other_namespaces_stay_here(self):
        self._both()
        self.a("store.namespace('privat').set_json('geheim', 1)")
        self.a("ns.set_json('x', 1)")
        self._has(self.b, "x", 1)
        self.assertNotIn("privat", self.b("store.status()['namespaces']"))

    def test_second_namespace_with_same_node_is_complete(self):
        """Der Merker fuer einen Namensraum darf keine aelteren Aenderungen eines anderen verdecken."""
        self.a("store.namespace('zwei').set_json('alt', 1)")
        self._both()
        self.a("ns.set_json('spaeter', 1)")
        self._has(self.b, "spaeter", 1)
        both = "channel=['share.*'], stream=['share.*']"
        self.a(f"com.allow({self.name_b!r}, {both})")
        self.b(f"com.allow({self.name_a!r}, {both})")
        self.a.do(f"s2 = tb_com.share(com, store, 'zwei', [{self.name_b!r}])")
        self.b.do(f"s2 = tb_com.share(com, store, 'zwei', [{self.name_a!r}])")
        self.until(lambda: self.b("store.namespace('zwei').get_json('alt')") == 1)

    def test_same_key_changed_on_both_sides(self):
        """Gleichzeitig geaendert: beide Seiten enden gleich, der Verlierer bleibt als Kopie."""
        self._both()
        self.a("ns.set_json('k', 0)")
        self._has(self.b, "k", 0)
        self.a.begin("ns.set_json('k', 'a')")
        self.b.begin("ns.set_json('k', 'b')")
        self.a._answer(5)
        self.b._answer(5)

        def same():
            sides = [{k: p(f"ns.get_json({k!r})") for k in p("ns.list()")} for p in (self.a, self.b)]
            return sides[0] if sides[0] == sides[1] and len(sides[0]) == 2 else None
        end = self.until(same, what="beide gleich, mit Kopie")
        self.assertEqual(set(end.values()), {"a", "b"}, "nichts verloren")

    def test_changes_while_the_other_was_away(self):
        """E21: verpasste Meldungen verfallen, nach dem Verbinden wird abgeglichen."""
        self._both()
        self.a("ns.set_json('x', 1)")
        self._has(self.b, "x", 1)
        self.b.kill()
        for i in range(3):
            self.a(f"ns.set_json('weg{i}', {i})")
        time.sleep(1.5)
        self.b, = self.spawn(self.b.home, "b2")
        self.b.do(OPEN)
        self.b("ns.set_json('offline', 'b')")
        self._share(self.b, self.name_a)
        for i in range(3):
            self._has(self.b, f"weg{i}", i)
        self._has(self.a, "offline", "b")

    def test_no_echo(self):
        """Ein Import loest keine neue Runde aus: der Empfaenger holt einmal ab, danach ist Ruhe."""
        self._both()
        self.a("ns.set_json('x', 1)")
        self._has(self.b, "x", 1)
        time.sleep(0.5)
        for p in (self.a, self.b):
            p.do("sent = []; o = com.send; com.send = lambda *a, **k: (sent.append(a), o(*a, **k))[1]")
        self.a("ns.set_json('x', 2)")
        self._has(self.b, "x", 2)
        time.sleep(1.0)
        self.assertEqual((self.a("len(sent)"), self.b("len(sent)")), (1, 1), "eine Meldung, eine Abholung")

    def test_without_right_nothing_comes(self):
        self._both()
        self.a("ns.set_json('x', 1)")
        self._has(self.b, "x", 1)
        self.b(f"com.allow({self.name_a!r}, channel=[], stream=[])")
        self.a("ns.set_json('x', 2)")
        time.sleep(1.0)
        self.assertEqual(self.b("ns.get_json('x')"), 1)

    def test_close(self):
        self._both()
        self.a("ns.set_json('x', 1)")
        self._has(self.b, "x", 1)
        self.b("sh.close()")
        self.a("ns.set_json('x', 2)")
        time.sleep(0.8)
        self.assertEqual(self.b("ns.get_json('x')"), 1)
        self._share(self.b, self.name_a)
        self._has(self.b, "x", 2)


if __name__ == "__main__":
    unittest.main()
