"""Tool `com`: page „Nodes“ (tb_com/specs.md §12) with a second real machine, and by hand in a terminal."""
import re
import unittest

from toolboxv2.tb_com.tests._helpers import ComCase, node
from toolboxv2.tb_core import cliAdapter as A
from toolboxv2.tb_core.cliAdapter import guard
from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, ESC, NO_PTY, CLICase, marked

from ._helpers import HomeCase


class ComToolTest(HomeCase, ComCase):
    """This process is one machine, `b` the other."""

    def setUp(self):
        ComCase.setUp(self)
        HomeCase.setUp(self)
        from toolboxv2 import tb_com
        (self.root / "tb-manifest.yaml").write_text("com:\n  listen: lan\n", encoding="utf-8")
        self.addCleanup(lambda: self.com.close())
        self.com = tb_com.open("localCLI")
        self.t = self.tool("com")
        self.b = self.spawn(self.home("hb"), "b")[0]

    def test_rights_and_block(self):
        self.assertIn("Noch kein Rechner", self.everything(self.page(self.t)))
        self.b(f"com.join({self.com.invite(run=['render'])!r})")
        name, = [r.id for r in self.page(self.t).rows]
        self.until(lambda: self.row(self.page(self.t), name).state == "ok", 10)
        self.assertEqual("render", self.row(self.page(self.t), name).cells[2])
        form = next(a for a in self.t.actions(()) if a.key == "e").values((), name)
        self.assertEqual({"run": "render", "channel": "", "stream": ""}, form)
        self.act(self.t, [], "e", name, run="render bild.*", channel=" news ", stream="")
        rights = self.nodes_of(self.root)[name]
        self.assertEqual((["render", "bild.*"], ["news"], []), (rights["run"], rights["channel"], rights["stream"]))
        with self.assertRaises(A.ToolError):
            self.act(self.t, [], "b", name)                         # not without the typed name
        self.act(self.t, [], "b", name, confirm=name)
        self.assertEqual("gesperrt", self.row(self.page(self.t), name).cells[1])
        self.assertTrue(self.nodes_of(self.root)[name]["blocked"])

    def test_join(self):
        with self.assertRaises(A.ToolError):
            self.act(self.t, [], "j", invitation="tbc1-quatsch")
        self.assertIn("Gekoppelt", self.act(self.t, [], "j", invitation=self.b("com.invite()") + "\n"))
        self.assertEqual([node(self.b)], [n["key"] for n in self.nodes_of(self.root).values()])

    def test_invitation_only_in_the_terminal(self):
        got = self.act(self.t, [], "n", run="a b", channel="", stream=None)
        self.assertEqual(("com", "invite", "--run", "a", "b", "--channel", "--stream"), got.argv)
        self.assertTrue(guard.terminal_only(got.argv))

    def test_node_that_is_gone(self):
        with self.assertRaises(A.ToolError):
            self.act(self.t, [], "e", "gibtsnicht", run="a")


@NO_PTY
class ComPageTest(CLICase):

    def test_invite_and_join_by_hand(self):
        """`tb com` on both machines: n on the one, j on the other."""
        (self.home.path / "tb-manifest.yaml").write_text("app:\n  profile: server\ncom:\n  listen: lan\n", encoding="utf-8")
        one = self.open("com", ready="Noch kein Rechner")
        one.press("n")
        one.until("Funktionen", 10)
        one.settle()
        one.press("render" + ENTER)
        one.until("Waiting up to", 30)
        text = re.search(r"tbc1-[\w-]+", one.screen.text().replace("\n", ""))[0].partition("Run")[0]
        other = CLICase("open")
        CLICase.setUp(other)
        self.addCleanup(other.doCleanups)
        two = other.open("com", ready="Noch kein Rechner")
        two.press("j")
        two.until("Einladung", 10)
        two.settle()
        two.press(text + ENTER)
        two.until("Gekoppelt mit", 15)
        two.until("Netzwerk", 15)
        one.until("paired with", 15)
        one.settle()
        one.press(ENTER)
        one.until("render", 15)
        one.until(marked("render"), 15)
        two.press(ESC)
        two.until("F8")
        two.settle()
        two.press(ESC)
        self.assertEqual(0, two.exit())


if __name__ == "__main__":
    unittest.main()
