"""Aufgaben pruefen und die zwei Prompts (Specs S10, S26, S27)."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import Umgebung  # noqa: E402

import toolboxv2.mods.isaa.base.bench as bench  # noqa: E402
from toolboxv2.mods.isaa.base.bench.loader import DuplicateTaskId, load_tasks_checked  # noqa: E402
from toolboxv2.mods.isaa.base.bench.validate import validate_dir  # noqa: E402

PKG = Path(bench.__file__).parent
OK = [{"type": "contains", "value": "4"}]


class AufgabenPruefungTest(unittest.TestCase):

    def setUp(self):
        self.u = Umgebung().use(self)

    def fehler(self):
        return "\n".join(validate_dir(self.u.tasks))

    def test_mitgelieferte_aufgaben_sind_sauber(self):
        self.assertEqual([], validate_dir(PKG / "tasks"))

    def test_doppelte_id_nennt_beide_dateien(self):
        self.u.task("a", "p", OK)
        (self.u.tasks / "b.yaml").write_text((self.u.tasks / "a.yaml").read_text())
        for text in (self.fehler(), str(self._raises())):
            self.assertIn("a.yaml", text)
            self.assertIn("b.yaml", text)

    def _raises(self):
        with self.assertRaises(DuplicateTaskId) as cm:
            load_tasks_checked(self.u.tasks)
        return cm.exception

    def test_unbekannter_check_und_fehlender_parameter(self):
        self.u.task("a", "p", [{"type": "gibtsnicht"}])
        self.u.task("b", "p", [{"type": "contains"}])
        self.u.task("c", "p", [])
        f = self.fehler()
        self.assertIn("gibtsnicht", f)
        self.assertRegex(f, r"b\.yaml.*value")
        self.assertRegex(f, r"c\.yaml.*[Cc]heck")

    def test_loesung_die_den_eigenen_check_nicht_besteht(self):
        self.u.task("a", "p", OK, ground_truth="fuenf")
        self.assertRegex(self.fehler(), r"a\.yaml.*ground_truth")

    def test_kaputtes_yaml_wird_gemeldet(self):
        (self.u.tasks / "x.yaml").write_text("id: [")
        self.assertIn("x.yaml", self.fehler())

    def test_cli_meldet_mit_exit_code(self):
        self.u.task("a", "p", OK)
        r = self.u.cli("validate", "--task-dir", self.u.tasks)
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        self.u.task("b", "p", [{"type": "gibtsnicht"}])
        r = self.u.cli("validate", "--task-dir", self.u.tasks)
        self.assertEqual(1, r.returncode)
        self.assertIn("gibtsnicht", r.stdout)


class PromptBeispieleTest(unittest.TestCase):
    """Wer den Prompts folgt, bekommt Aufgaben, die der Bench auch annimmt."""

    def test_beispielaufgaben_bestehen_die_pruefung(self):
        u = Umgebung().use(self)
        text = (PKG / "prompts" / "02_fragen_bauen.md").read_text(encoding="utf-8")
        bloecke = [b for b in re.findall(r"```yaml\n(.*?)```", text, re.S) if re.search(r"^id:", b, re.M)]
        self.assertGreaterEqual(len(bloecke), 2)
        for i, b in enumerate(bloecke):
            (u.tasks / f"b{i}.yaml").write_text(b, encoding="utf-8")
        self.assertEqual([], validate_dir(u.tasks))

    def test_cli_gibt_beide_prompts_aus(self):
        u = Umgebung().use(self)
        for nr, wort in (("1", "task_map"), ("2", "source")):
            r = u.cli("prompt", nr)
            self.assertEqual(0, r.returncode, r.stderr)
            self.assertIn(wort, r.stdout)


if __name__ == "__main__":
    unittest.main()
