"""One check for all tools and jobs: rights, confirmation, secrets (cliAdapter/specs.md §4; D8, D9)."""
import unittest

from toolboxv2.tb_core import cliAdapter as A
from toolboxv2.tb_core.cliAdapter import guard


class Tool(A.Tool):
    title, group = "Lager", "Weitere"

    def __init__(self):
        self.done = []

    def actions(self, path):
        def run(path, row_id, **values):
            self.done.append((path, row_id, values))
            return "erledigt"
        fields = ({"dest": "zahl", "kind": "int", "required": True}, {"dest": "art", "choices": ["a", "b"]})
        return (A.Action("l", "leeren", run, admin=True, needs_row=False),
                A.Action("d", "löschen", run, admin=True, confirm="{id}"),
                A.Action("f", "festes Wort", run, confirm="LEEREN", needs_row=False),
                A.Action("s", "setzen", run, fields=fields),
                A.Action("k", "kaputt", lambda path, row_id: 1 / 0, needs_row=False))


class RightsTest(unittest.TestCase):

    def setUp(self):
        self.tool = Tool()

    def run_(self, key, row=None, admin=False, confirm=None, **values):
        return guard.run(self.tool, (), key, row, values, admin=admin, confirm=confirm)

    def refused(self, *a, **k):
        with self.assertRaises(A.ToolError) as e:
            self.run_(*a, **k)
        self.assertEqual([], self.tool.done)
        return str(e.exception)

    def test_admin_is_checked_before_the_tool(self):
        self.assertIn("Admin", self.refused("l"))
        self.assertEqual("erledigt", self.run_("l", admin=True))

    def test_the_word_to_type(self):
        self.refused("d", "apfel", admin=True)
        self.refused("d", "apfel", admin=True, confirm="birne")
        self.refused("d", "apfel", admin=False, confirm="apfel")
        self.assertIn("LEEREN", self.refused("f"))
        self.refused("f", confirm="leeren")
        self.assertEqual("erledigt", self.run_("d", "apfel", admin=True, confirm="apfel"))
        self.assertEqual("erledigt", self.run_("f", confirm="LEEREN"))

    def test_a_needed_row_and_unknown_keys(self):
        self.refused("s", None, zahl="1")
        self.refused("q")

    def test_fields_are_checked(self):
        self.assertIn("zahl", self.refused("s", "a"))
        self.assertIn("zahl", self.refused("s", "a", zahl="drei"))
        self.assertIn("art", self.refused("s", "a", zahl="3", art="c"))
        self.run_("s", "a", zahl="3", art="b")
        self.assertEqual("b", self.tool.done[0][2]["art"])

    def test_a_crash_of_a_tool_stays_a_crash(self):
        """Not dressed up as something expected: localCLI shows and logs it (§2 "Fehler")."""
        with self.assertRaises(ZeroDivisionError):
            self.run_("k")


class SecretTest(unittest.TestCase):

    def test_names_of_secrets(self):
        for name in ("session.cookie_secret", "remote.access_code", "observability.salt", "live_dashboard_key",
                     "TB_JWT_SECRET", "password", "llm.api_key", "bot_token", "apiKey", "comm-tok~~x_token"):
            with self.subTest(name):
                self.assertTrue(guard.is_secret(name))
        for name in ("max_tokens", "app.name", "keyboard", "monkey", "session_count", "secretary", "salted_fish",
                     "autostart.services"):
            with self.subTest(name):
                self.assertFalse(guard.is_secret(name))

    def test_commands_that_print_a_secret_need_the_terminal(self):
        for argv in ("data export x.tar", "data export -", "data rekey", "manifest show", "manifest show --json",
                     "session generate-secret", "user rotate-minio", "manifest get session.cookie_secret",
                     "-c Mod get_token", "--debug data export x"):
            with self.subTest(argv):
                self.assertTrue(guard.terminal_only(argv.split()))
        for argv in ("data status", "data conflicts list", "manifest validate", "manifest get app.name", "logs status",
                     "workers status", "-c Probe add --kwargs a=1", "-c TokenStats add", "", "status"):
            with self.subTest(argv):
                self.assertFalse(guard.terminal_only(argv.split()))

    def test_the_tools_name_their_own(self):
        """Level 2 is exact: the tool says it, the word list is only for commands without a tool."""
        self.assertIn("export", A.load("data").secret_output)
        self.assertIn("show", A.load("manifest").secret_output)


if __name__ == "__main__":
    unittest.main()
