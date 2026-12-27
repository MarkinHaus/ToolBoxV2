"""A long or noisy command must never freeze the surface. Real server, real processes, real browser."""
import sqlite3
import threading
import time
import unittest

from toolboxv2.tb_core.localUI.outbox import LIMIT, SKIPPED, Outbox
from toolboxv2.tests.test_localui.test_ui_more import Browser

NOISY = '''"""Writes a lot."""
import time
from toolboxv2 import get_app
Name = "Noisy"
version = "0.0.1"
export = get_app("Noisy.Export").tb


@export(mod_name=Name, version=version)
def flood(seconds: int = 6) -> str:
    """Thousands of lines a second."""
    end, n = time.time() + int(seconds), 0
    while time.time() < end:
        for _ in range(100):
            n += 1
            print(f"{n} INFO a line about as long as a real one in a log file {n * 7}", flush=True)
        time.sleep(.02)
    return "letzte Zeile"
'''


class OutboxTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.box = Outbox(self.sent.append)

    def test_many_lines_become_one_message_per_run(self):
        for n in range(1000):
            self.box.add("a", f"{n}\n")
        self.box.add("b", "x")
        self.assertEqual([], self.sent)
        self.box.flush()
        self.assertEqual([("a", "".join(f"{n}\n" for n in range(1000))), ("b", "x")], [(m["run_id"], m["text"]) for m in self.sent])
        self.box.flush()
        self.assertEqual(2, len(self.sent))

    def test_too_much_keeps_the_newest_and_says_so(self):
        for n in range(LIMIT):
            self.box.add("a", f"{n}\n")
        self.box.flush("a")
        text = self.sent[0]["text"]
        self.assertTrue(text.startswith(SKIPPED))
        self.assertTrue(text.endswith(f"\n{LIMIT - 1}\n"))
        self.assertLessEqual(len(text), LIMIT + len(SKIPPED))


class LongRunTest(Browser):

    @classmethod
    def prepare(cls):
        (cls.home.path / "mods" / "Noisy.py").write_text(NOISY, encoding="utf-8")

    def test_page_stays_usable_while_a_command_floods(self):
        page = self.page()
        page.get_by_role("tab", name="CLI-Studio").click()
        page.get_by_label("Befehle durchsuchen").fill("Noisy.flood")
        page.locator("[data-fn='Noisy.flood']").click()
        page.locator(".preview .line", has_text="flood").wait_for()
        page.evaluate("""() => { window.worst = 0; let last = performance.now();
            const tick = () => { const now = performance.now(); worst = Math.max(worst, now - last); last = now; setTimeout(tick, 10) }; tick() }""")
        page.locator("#cli").get_by_role("button", name="Ausführen").click()
        page.locator("[data-run] pre", has_text="INFO").first.wait_for()
        search = page.get_by_label("Ausgabe filtern")
        search.press_sequentially("INFO", delay=150)
        self.assertEqual("INFO", search.input_value(), "typing goes on while lines arrive")
        self.assertTrue(search.evaluate("e => e === document.activeElement"))
        page.get_by_role("tab", name="Übersicht").click()
        page.get_by_role("tab", name="CLI-Studio").click()
        page.wait_for_timeout(1500)
        page.get_by_role("button", name="Stoppen").click()
        page.locator("[data-status]:not([data-status=running])").wait_for()
        self.assertLess(page.evaluate("worst"), 1000, "ms the page did not react")

    def test_server_answers_while_the_store_is_busy(self):
        """A command that writes for long holds the store; only what needs the store may wait."""
        store = next(self.home.root.rglob("tb_data.db"))
        lock = sqlite3.connect(store, isolation_level=None)
        self.addCleanup(lock.close)
        lock.execute("BEGIN IMMEDIATE")
        writers = [threading.Thread(target=self.ui.post, args=("state",), kwargs={"settings": {"advanced": "on"}}) for _ in range(6)]
        for w in writers:
            w.start()
        time.sleep(.3)
        start = time.monotonic()
        self.ui.get("ping")
        self.ui.get("catalog")
        took = time.monotonic() - start
        lock.execute("ROLLBACK")
        for w in writers:
            w.join(20)
        self.assertLess(took, 3)

    def test_list_of_runs_stays_small_and_the_whole_output_is_one_call_away(self):
        run = self.ui.post("run", kind="function", name="Noisy.flood", args={"seconds": 1})["run_id"]
        self.ui.wait(run)
        brief = next(r for r in self.ui.get("runs?brief=1")["runs"] if r["id"] == run)
        whole = self.ui.get("result?id=" + run)
        self.assertEqual("ok", whole["status"])
        self.assertIn("letzte Zeile", str(whole))
        self.assertLess(len(str(brief)), 5000)


if __name__ == "__main__":
    unittest.main()
