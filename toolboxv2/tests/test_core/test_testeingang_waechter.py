"""OODA 5 Testeingang: Waechter fuer die Fixes B1 und B2 (OODA5_bericht.md §2).

EINGEFROREN (Owner-Freigabe OODA 5, E24). Aendern nur mit OK des Owners.

Jeder Test ist die Handpruefung aus dem Bericht, automatisiert (testing_guide Regel 13): derselbe
Eingang wie `tb --test` (`run_test_command(argv, repo)` in einem eigenen Prozess, nur das Repo ist
ein kleiner Fake-Baum im Temp-Ordner), dasselbe Beobachten von aussen (Exit-Code, Ausgabe,
laufende Prozesse). Kein Mock. Reines unittest.
"""
import os
import re
import signal
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT_CONFTEST = REPO / "conftest.py"

# genau der Aufruf aus main_runner (`tb --test …`), nur mit frei waehlbarem Repo
TB_TEST = ("import sys; from pathlib import Path; from toolboxv2.__main__ import run_test_command; "
           "sys.exit(run_test_command(sys.argv[2:], Path(sys.argv[1])))")


def _fake_repo(tables, files):
    root = Path(tempfile.mkdtemp(prefix="tb_waechter_"))
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "conftest.py").write_text(ROOT_CONFTEST.read_text(encoding="utf-8")
                                      + "\n\n# --- Test-Tabellen ---\n" + textwrap.dedent(tables),
                                      encoding="utf-8")
    for rel, body in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(body), encoding="utf-8")
    return root


def _env():
    return {k: v for k, v in os.environ.items()
            if k not in ("PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT", "PYTEST_ADDOPTS")}


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@unittest.skipUnless(os.name == "posix", "Abbruch unter Windows ungeprueft (OODA5_bericht §4)")
class TestAbbruchOhneWaisen(unittest.TestCase):
    """B1. Handpruefung: `tb --test` laeuft mit 2 Workern, SIGTERM nur an `tb`
    -> Exit 130, Zusammenfassung sichtbar, kein pytest-Prozess bleibt uebrig."""

    def test_sigterm_an_tb(self):
        marks = Path(tempfile.mkdtemp(prefix="tb_waechter_pids_"))
        repo = _fake_repo('''
            AREAS = {"alpha": ("alpha",)}
            OWN_RUN = {}
            OWN_PROCESS = ()
            SLOW = frozenset({"alpha/test_lang.py::TestLang::test_a", "alpha/test_lang.py::TestLang::test_b",
                              "alpha/test_lang2.py::TestLang2::test_c"})
            ONLINE = frozenset()
            EXCLUDED = {}
        ''', {
            "alpha/test_lang.py": f"""
                import os, time, unittest
                def _mark(name):
                    open(os.path.join({str(marks)!r}, name), "w").write(f"{{os.getpid()}} {{os.getppid()}}")
                class TestLang(unittest.TestCase):
                    def test_a(self): _mark("a"); time.sleep(120)
                    def test_b(self): _mark("b"); time.sleep(120)
            """,
            "alpha/test_lang2.py": f"""
                import os, time, unittest
                class TestLang2(unittest.TestCase):
                    def test_c(self):
                        open(os.path.join({str(marks)!r}, "c"), "w").write(f"{{os.getpid()}} {{os.getppid()}}")
                        time.sleep(120)
            """,
        })
        tb = subprocess.Popen([sys.executable, "-c", TB_TEST, str(repo), "alpha", "--", "-n", "2"],
                              cwd=repo, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)
        self.addCleanup(lambda: tb.poll() is None and tb.kill())
        deadline = time.time() + 90
        while len(list(marks.iterdir())) < 2 and time.time() < deadline and tb.poll() is None:
            time.sleep(0.2)
        pids = set()
        for f in marks.iterdir():
            pids.update(int(x) for x in f.read_text().split())    # Worker + pytest-Controller
        self.assertEqual(len(list(marks.iterdir())), 2, "zwei Worker sollten laufen")

        tb.send_signal(signal.SIGTERM)
        out, _ = tb.communicate(timeout=60)

        self.assertEqual(tb.returncode, 130, out)
        self.assertIn("── tb --test ──", out)                       # nichts verschluckt
        deadline = time.time() + 10
        while any(_alive(p) for p in pids) and time.time() < deadline:
            time.sleep(0.2)
        self.assertEqual({p for p in pids if _alive(p)}, set(), "pytest-Prozesse blieben uebrig")


class TestEigeneVenvSammeltEigenenBaum(unittest.TestCase):
    """B2. Handpruefung: Bereich mit eigener venv (OWN_RUN) in einem Ordner mit eigener
    pyproject.toml -> dessen Tests werden gesammelt und laufen (vorher: 0 gesammelt, Exit 5 -> gruen)."""

    def test_eigener_baum(self):
        repo = _fake_repo('''
            AREAS = {"alpha": ("alpha",), "eigen": ("eigen/tests",)}
            OWN_RUN = {"eigen": ("eigen", "eigen/.venv")}
            OWN_PROCESS = ()
            SLOW = frozenset()
            ONLINE = frozenset()
            EXCLUDED = {}
        ''', {
            "alpha/test_alpha.py": """
                import unittest
                class TestAlpha(unittest.TestCase):
                    def test_alpha(self): pass
            """,
            # wie llm-gateway: pyproject.toml OHNE pytest-Abschnitt. Ohne Fix sucht pytest dann
            # weiter oben, findet die Repo-Wurzel und deren conftest.py verwirft alles (B2).
            "eigen/pyproject.toml": """
                [project]
                name = "eigen"
                version = "0.1.0"
            """,
            "eigen/tests/test_eigen.py": """
                def test_eigen_laeuft():
                    assert True
            """,
        })
        # echte venv; sie sieht die Pakete dieses Interpreters (pytest) ueber eine .pth-Datei
        venv = repo / "eigen" / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, timeout=120)
        vpy = subprocess.run([str(venv / ("Scripts" if os.name == "nt" else "bin") / Path(sys.executable).name),
                              "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                             capture_output=True, text=True, check=True, timeout=60).stdout.strip()
        here = {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
        Path(vpy, "tb_waechter.pth").write_text("\n".join(sorted(here)) + "\n", encoding="utf-8")

        r = subprocess.run([sys.executable, "-c", TB_TEST, str(repo), "eigen"], cwd=repo, env=_env(),
                           capture_output=True, text=True, timeout=180)
        out = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)    # Farben (--color=yes)
        self.assertEqual(r.returncode, 0, out)
        self.assertIn("eigen · eigene venv", out)
        self.assertRegex(out, r"\b1 passed\b", "Test im eigenen Baum nicht gelaufen")
        self.assertNotIn("collected 0 items", out)


if __name__ == "__main__":
    unittest.main()
