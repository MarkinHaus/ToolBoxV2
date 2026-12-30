"""OODA 3 Testeingang: prueft docs/devdocs/tb_way/testen/specs.md (T1-T12).

EINGEFROREN (Owner-Freigabe OODA 3, mit E20: Bereich `kurse`). Aendern nur mit OK des Owners. Reines unittest (konvention.md §3).
Echte pytest-Laeufe nur auf einem kleinen Fake-Baum in einem Temp-Ordner:
dessen conftest.py ist die echte Wurzel-conftest.py, am Ende mit Test-Tabellen
ueberschrieben (die Hooks lesen die Tabellen zur Laufzeit).
"""
import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT_CONFTEST = REPO / "conftest.py"

ALL_AREAS = {
    "core", "mini", "web", "isaa", "clis", "exotic", "manifest", "tb_logger",
    "container", "isaa_ui", "isaa_loop", "videoflow", "desktop", "repo", "kurse", "localui", "data", "com", "registry", "llm_gateway",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", "target", "dist", "build"}


def _load_root_conftest():
    """Laedt die Wurzel-conftest.py als eigenes Modul. Sie darf beim Import Envs setzen
    (TB_HOME-Isolation); fuer diesen Prozess wird os.environ danach exakt zurueckgesetzt."""
    saved = dict(os.environ)
    try:
        spec = importlib.util.spec_from_file_location("tb_root_conftest_under_test", ROOT_CONFTEST)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _main():
    import toolboxv2.__main__ as m
    return m


def _repo_test_files():
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".venv")]
        for name in filenames:
            if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
                yield Path(dirpath, name).relative_to(REPO).as_posix()


def _excluded(rel, excluded):
    return any(rel == e or rel.startswith(e.rstrip("/") + "/") for e in excluded)


# ── Fake-Baum ────────────────────────────────────────────────────────────────

FAKE_TABLES = '''
AREAS = {
    "alpha": ("alpha",),
    "beta": ("beta", "alpha/test_beta_extra.py"),
}
OWN_RUN = {}
SLOW = frozenset({"alpha/test_a.py::TestA::test_slow"})
ONLINE = frozenset({"alpha/test_a.py::TestA::test_online", "beta/test_b.py::TestB::test_both"})
EXCLUDED = {"beta/test_broken.py": "Sammelfehler (Test)"}
'''

FAKE_FILES = {
    "alpha/test_a.py": """
        import time, unittest
        class TestA(unittest.TestCase):
            def test_fast(self): pass
            def test_slow(self): time.sleep(0.3)
            def test_online(self): pass
            def test_unmarked_long(self): time.sleep(0.3)
    """,
    "alpha/test_beta_extra.py": """
        import unittest
        class TestExtra(unittest.TestCase):
            def test_extra(self): pass
    """,
    "beta/test_b.py": """
        import unittest
        class TestB(unittest.TestCase):
            def test_b(self): pass
            def test_both(self): pass
    """,
    "beta/test_broken.py": "import modul_das_es_nicht_gibt_xyz\n",
    "outside/test_none.py": """
        import unittest
        class TestNone(unittest.TestCase):
            def test_none(self): pass
    """,
}

FAKE_EXTRA_TABLES = '''
SLOW = frozenset(set(SLOW) | {"beta/test_b.py::TestB::test_both"})
'''


class _FakeTree:
    def __init__(self, files=None, tables=FAKE_TABLES):
        self.root = Path(tempfile.mkdtemp(prefix="tb_testeingang_"))
        (self.root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        src = ROOT_CONFTEST.read_text(encoding="utf-8")
        (self.root / "conftest.py").write_text(src + "\n\n# --- Test-Tabellen ---\n" + tables,
                                               encoding="utf-8")
        for rel, body in (files or FAKE_FILES).items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(textwrap.dedent(body), encoding="utf-8")

    def pytest(self, *args, env=None, timeout=120):
        e = {k: v for k, v in os.environ.items()
             if k not in ("PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT", "PYTEST_ADDOPTS")}
        e.update(env or {})
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
            cwd=self.root, capture_output=True, text=True, timeout=timeout, env=e,
        )

    def collected(self, *args):
        r = self.pytest("--collect-only", "-q", *args)
        ids = {ln.strip() for ln in r.stdout.splitlines() if "::" in ln and not ln.startswith(" ")}
        return r, ids


A = "alpha/test_a.py::TestA::"
EXTRA = "alpha/test_beta_extra.py::TestExtra::test_extra"
B = "beta/test_b.py::TestB::"


# ── T1/T2: Namespace-Funktionen ──────────────────────────────────────────────

class TestNamespaceFunctions(unittest.TestCase):
    """T1, T2: area_of / tier_of (specs §2, §3, §9)."""

    @classmethod
    def setUpClass(cls):
        cls.ns = _load_root_conftest()
        cls.areas = {"core": ("t/core", "t/top.py"), "manifest": ("t/man", "t/core/test_m.py")}

    def test_longest_path_wins_extra_file_goes_to_manifest(self):
        self.assertEqual(self.ns.area_of("t/core/test_m.py", self.areas), "manifest")

    def test_folder_member(self):
        self.assertEqual(self.ns.area_of("t/core/test_x.py", self.areas), "core")
        self.assertEqual(self.ns.area_of("t/man/sub/test_y.py", self.areas), "manifest")
        self.assertEqual(self.ns.area_of("t/top.py", self.areas), "core")

    def test_outside_is_none(self):
        self.assertIsNone(self.ns.area_of("t/other/test_z.py", self.areas))
        # Gegenprobe Praefix-Grenze: "t/core2" ist nicht "t/core"
        self.assertIsNone(self.ns.area_of("t/core2/test_z.py", self.areas))

    def test_tier_default_fast(self):
        self.assertEqual(self.ns.tier_of("a/test_a.py::T::t", frozenset(), frozenset()), "fast")

    def test_tier_prefixes(self):
        slow = frozenset({"a/test_a.py::T::t_slow", "a/slowdir"})
        online = frozenset({"a/test_o.py"})
        self.assertEqual(self.ns.tier_of("a/test_a.py::T::t_slow", slow, online), "slow")
        self.assertEqual(self.ns.tier_of("a/slowdir/test_s.py::T::t", slow, online), "slow")
        self.assertEqual(self.ns.tier_of("a/test_o.py::T::t", slow, online), "online")
        # Gegenprobe Praefix-Grenze: t_slow_other ist ein anderer Test
        self.assertEqual(self.ns.tier_of("a/test_a.py::T::t_slow_other", slow, online), "fast")

    def test_online_beats_slow(self):
        both = frozenset({"a/test_a.py::T::t"})
        self.assertEqual(self.ns.tier_of("a/test_a.py::T::t", both, both), "online")

    def test_slow_limit_is_2s(self):
        self.assertEqual(self.ns.SLOW_LIMIT_S, 2.0)


# ── T11: echte Tabelle ───────────────────────────────────────────────────────

class TestRealNamespaceTable(unittest.TestCase):
    """T11 + E11/E17: echte Tabelle in der Wurzel-conftest.py."""

    @classmethod
    def setUpClass(cls):
        cls.ns = _load_root_conftest()

    def test_area_names(self):
        self.assertEqual(set(self.ns.AREAS), ALL_AREAS)

    def test_own_run_areas(self):
        self.assertEqual(set(self.ns.OWN_RUN), {"registry", "llm_gateway"})

    def test_area_paths_exist(self):
        for area, paths in self.ns.AREAS.items():
            for p in paths:
                if area in self.ns.OWN_RUN and not (REPO / self.ns.OWN_RUN[area][0]).is_dir():
                    continue  # Checkout fehlt: Bereich wird uebersprungen (E13)
                with self.subTest(area=area, path=p):
                    self.assertTrue((REPO / p).exists(), p)

    def test_list_entries_point_to_existing_files(self):
        for name in ("SLOW", "ONLINE", "EXCLUDED"):
            for entry in getattr(self.ns, name):
                path = entry.split("::", 1)[0]
                with self.subTest(list=name, entry=entry):
                    self.assertTrue((REPO / path).exists(), entry)

    def test_excluded_have_reason(self):
        for path, reason in self.ns.EXCLUDED.items():
            with self.subTest(path=path):
                self.assertTrue(str(reason).strip())

    def test_every_test_file_has_exactly_one_home(self):
        homeless, double = [], []
        for rel in _repo_test_files():
            area = self.ns.area_of(rel)
            excl = _excluded(rel, self.ns.EXCLUDED)
            if area is None and not excl:
                homeless.append(rel)
            if area is not None and excl:
                double.append(rel)
        self.assertEqual(homeless, [], "Testdateien ohne Bereich und nicht ausgeschlossen")
        self.assertEqual(double, [], "Testdateien in einem Bereich UND ausgeschlossen")


# ── T1/T3/T10/T9/T8: echte pytest-Laeufe auf dem Fake-Baum ───────────────────

class TestConftestSelection(unittest.TestCase):
    """T1, T3, T10: Auswahl Bereich x Stufe durch die Wurzel-conftest.py."""

    @classmethod
    def setUpClass(cls):
        cls.tree = _FakeTree()

    def test_default_all_areas_fast_and_slow(self):
        r, ids = self.tree.collected()
        self.assertEqual(ids, {A + "test_fast", A + "test_slow", A + "test_unmarked_long",
                               EXTRA, B + "test_b"}, r.stdout + r.stderr)

    def test_area_alpha_only(self):
        r, ids = self.tree.collected("--tb-areas=alpha")
        self.assertEqual(ids, {A + "test_fast", A + "test_slow", A + "test_unmarked_long"},
                         r.stdout + r.stderr)

    def test_extra_file_belongs_to_beta(self):
        r, ids = self.tree.collected("--tb-areas=beta", "--tb-tiers=fast")
        self.assertEqual(ids, {EXTRA, B + "test_b"}, r.stdout + r.stderr)

    def test_tier_fast_only(self):
        r, ids = self.tree.collected("--tb-tiers=fast")
        self.assertNotIn(A + "test_slow", ids)
        self.assertIn(A + "test_fast", ids)

    def test_tier_online_only(self):
        r, ids = self.tree.collected("--tb-tiers=online")
        self.assertEqual(ids, {A + "test_online", B + "test_both"}, r.stdout + r.stderr)

    def test_markers_set_by_conftest(self):
        r, ids = self.tree.collected("--tb-tiers=fast,slow", "-m", "slow")
        self.assertEqual(ids, {A + "test_slow"}, r.stdout + r.stderr)
        r, ids = self.tree.collected("--tb-tiers=fast,slow,online", "-m", "area_beta")
        self.assertEqual(ids, {EXTRA, B + "test_b", B + "test_both"}, r.stdout + r.stderr)

    def test_outside_any_area_not_collected(self):
        r, ids = self.tree.collected("--tb-tiers=fast,slow,online", "outside", "alpha")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(A + "test_fast", ids)  # Gegenprobe: der Lauf sammelt ueberhaupt
        self.assertFalse(any(i.startswith("outside/") for i in ids), ids)

    def test_excluded_not_collected_and_counted(self):
        r = self.tree.pytest("-q")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("modul_das_es_nicht_gibt_xyz", r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"ausgeschlossen: 1 Datei")

    def test_unknown_area_option_is_usage_error(self):
        ok = self.tree.pytest("--collect-only", "-q", "--tb-areas=alpha")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)  # Gegenprobe: Option bekannt
        r = self.tree.pytest("--collect-only", "-q", "--tb-areas=gamma")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)  # pytest-Bedienfehler
        msg = r.stdout + r.stderr
        for name in ("gamma", "alpha", "beta"):
            self.assertIn(name, msg)


class TestConftestOnlineWinsInTable(unittest.TestCase):
    """T1 Gegenprobe: steht ein Test in SLOW und ONLINE, gilt online (specs §2)."""

    def test_both_lists(self):
        tree = _FakeTree(tables=FAKE_TABLES + FAKE_EXTRA_TABLES)
        _, ids = tree.collected("--tb-tiers=fast,slow")
        self.assertNotIn(B + "test_both", ids)
        _, ids = tree.collected("--tb-tiers=online")
        self.assertIn(B + "test_both", ids)


class TestSlowWatcher(unittest.TestCase):
    """T9 + E16: unmarkierter Test ueber der Grenze wird gemeldet, Lauf bleibt gruen."""

    def test_reported_not_red(self):
        tree = _FakeTree()
        r = tree.pytest("-q", "--tb-areas=alpha", "--tb-slow-limit=0.2")
        out = r.stdout
        self.assertEqual(r.returncode, 0, out + r.stderr)
        self.assertIn("zu langsam für fast:", out)
        block = out.split("zu langsam für fast:", 1)[1]
        self.assertIn(A + "test_unmarked_long", block)
        # Gegenprobe: test_slow steht in SLOW und wird nicht gemeldet
        self.assertNotIn(A + "test_slow", block)

    def test_no_block_when_all_fast(self):
        tree = _FakeTree()
        r = tree.pytest("-q", "--tb-areas=beta")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("zu langsam für fast:", r.stdout)


class TestTbHomePerWorker(unittest.TestCase):
    """T8 + F3/F7: eigenes TB_HOME je Worker, auch ausserhalb von toolboxv2/tests."""

    def test_two_workers_two_homes(self):
        out_dir = Path(tempfile.mkdtemp(prefix="tb_home_probe_"))
        probe = """
            import os, unittest
            class TestHome(unittest.TestCase):
                def test_home(self):
                    path = os.path.join({out!r}, os.path.basename(__file__) + ".txt")
                    with open(path, "w") as f:
                        f.write(os.environ["TB_HOME"])
        """.replace("{out!r}", repr(str(out_dir)))
        files = {"alpha/test_h1.py": probe, "alpha/test_h2.py": probe}
        tree = _FakeTree(files=files, tables='AREAS = {"alpha": ("alpha",)}\nOWN_RUN = {}\n'
                                             'SLOW = frozenset()\nONLINE = frozenset()\nEXCLUDED = {}\n')
        r = tree.pytest("-q", "-n", "2", "--dist", "loadfile",
                        env={"TB_HOME": "/gibt/es/nicht/sentinel"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        homes = [(out_dir / f"test_h{i}.py.txt").read_text() for i in (1, 2)]
        self.assertNotEqual(homes[0], homes[1])
        self.assertEqual(Path(homes[0]).parent, Path(homes[1]).parent)
        for h in homes:
            self.assertNotEqual(h, "/gibt/es/nicht/sentinel")
            self.assertTrue(Path(h).is_dir(), h)


# ── T4/T5/T6: CLI-Teil in __main__.py ────────────────────────────────────────

class TestParseTestArgv(unittest.TestCase):
    """T3, T4 + specs §1."""

    AREAS = ("core", "manifest", "tb_logger", "registry")

    @classmethod
    def setUpClass(cls):
        cls.m = _main()

    def parse(self, *argv):
        return self.m.parse_test_argv(list(argv), self.AREAS)

    def test_default(self):
        r = self.parse()
        self.assertEqual(r.areas, self.AREAS)
        self.assertEqual(r.tiers, ("fast", "slow"))
        self.assertEqual(r.pytest_args, ())

    def test_areas_in_table_order_and_tier(self):
        r = self.parse("tb_logger", "manifest", "--fast")
        self.assertEqual(r.areas, ("manifest", "tb_logger"))
        self.assertEqual(r.tiers, ("fast",))

    def test_tiers_combine_in_fixed_order(self):
        self.assertEqual(self.parse("--online", "--fast").tiers, ("fast", "online"))

    def test_pytest_args_after_double_dash(self):
        r = self.parse("manifest", "--", "-x", "-k", "loader", "--fast")
        self.assertEqual(r.areas, ("manifest",))
        self.assertEqual(r.tiers, ("fast", "slow"))  # --fast nach -- gehoert pytest
        self.assertEqual(r.pytest_args, ("-x", "-k", "loader", "--fast"))

    def test_unknown_area(self):
        with self.assertRaises(self.m.TbTestUsageError) as cm:
            self.parse("nosuch")
        msg = str(cm.exception)
        self.assertIn("nosuch", msg)
        for a in self.AREAS:
            self.assertIn(a, msg)

    def test_old_kwargs_form(self):
        with self.assertRaises(self.m.TbTestUsageError) as cm:
            self.parse("--kwargs", "registry")
        self.assertIn("tb --test registry", str(cm.exception))

    def test_tb_option_before_double_dash(self):
        for opt in ("-n", "-x", "--name"):
            with self.subTest(opt=opt), self.assertRaises(self.m.TbTestUsageError):
                self.parse(opt, "test")


class TestBuildTestRuns(unittest.TestCase):
    """T3, T4, T6 + specs §4, §9."""

    @classmethod
    def setUpClass(cls):
        cls.m = _main()

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp(prefix="tb_repo_"))
        self.ns = types.SimpleNamespace(
            AREAS={"core": ("t/core",), "manifest": ("t/man", "t/core/test_m.py"),
                   "registry": ("reg/tests",)},
            OWN_RUN={"registry": ("reg", "reg/.venv")},
        )

    def req(self, areas=("core", "manifest", "registry"), tiers=("fast", "slow"), args=()):
        return self.m.TbTestRequest(areas=tuple(areas), tiers=tuple(tiers), pytest_args=tuple(args))

    def make_registry(self, with_venv=True):
        (self.repo / "reg" / "tests").mkdir(parents=True)
        if with_venv:
            bindir = self.repo / "reg" / ".venv" / ("Scripts" if os.name == "nt" else "bin")
            bindir.mkdir(parents=True)
            (bindir / Path(sys.executable).name).write_text("")

    def build(self, request):
        return self.m.build_test_runs(request, self.repo, self.ns, python="PY")

    def test_main_run_cmd(self):
        runs, _ = self.build(self.req(areas=("core", "manifest"), args=("-x", "-k", "loader")))
        self.assertEqual(len(runs), 1)
        cmd = runs[0].cmd
        self.assertEqual(cmd[:3], ["PY", "-m", "pytest"])
        self.assertIn("--tb-areas=core,manifest", cmd)
        self.assertIn("--tb-tiers=fast,slow", cmd)
        self.assertIn("-n", cmd)
        self.assertEqual(cmd[cmd.index("-n") + 1], "auto")
        self.assertEqual(cmd[cmd.index("--dist") + 1], "loadfile")
        self.assertEqual(cmd[-3:], ["-x", "-k", "loader"])
        self.assertEqual(Path(runs[0].cwd), self.repo)

    def test_paths_deduplicated_under_selected_folder(self):
        runs, _ = self.build(self.req(areas=("core", "manifest")))
        paths = [c for c in runs[0].cmd if c.startswith("t/")]
        self.assertEqual(paths, ["t/core", "t/man"])

    def test_only_manifest_paths(self):
        runs, _ = self.build(self.req(areas=("manifest",)))
        paths = [c for c in runs[0].cmd if c.startswith("t/")]
        self.assertEqual(paths, ["t/man", "t/core/test_m.py"])

    def test_online_is_own_serial_run(self):
        runs, _ = self.build(self.req(areas=("core",), tiers=("fast", "slow", "online")))
        self.assertEqual(len(runs), 2)
        tiers = [next(c for c in r.cmd if c.startswith("--tb-tiers=")) for r in runs]
        self.assertEqual(tiers, ["--tb-tiers=fast,slow", "--tb-tiers=online"])
        self.assertIn("-n", runs[0].cmd)
        self.assertNotIn("-n", runs[1].cmd)

    def test_online_only(self):
        runs, _ = self.build(self.req(areas=("core",), tiers=("online",)))
        self.assertEqual(len(runs), 1)
        self.assertNotIn("-n", runs[0].cmd)

    def test_registry_missing_checkout_is_skipped_with_notice(self):
        runs, notices = self.build(self.req())
        self.assertEqual(len(runs), 1)
        self.assertTrue(any(n.startswith("registry übersprungen") for n in notices), notices)

    def test_registry_missing_venv_is_skipped_with_notice(self):
        self.make_registry(with_venv=False)
        runs, notices = self.build(self.req())
        self.assertEqual(len(runs), 1)
        self.assertTrue(any(n.startswith("registry übersprungen") for n in notices), notices)

    def test_registry_own_run(self):
        self.make_registry()
        runs, notices = self.build(self.req(args=("-x",)))
        self.assertEqual(len(runs), 2, notices)
        reg = runs[1]
        self.assertEqual(Path(reg.cwd), self.repo / "reg")
        self.assertTrue(str(reg.cmd[0]).startswith(str(self.repo / "reg" / ".venv")))
        self.assertEqual(reg.cmd[1:3], ["-m", "pytest"])
        self.assertEqual(reg.cmd[-1], "-x")
        self.assertNotIn("reg/tests", runs[0].cmd)

    def test_registry_not_run_for_online_only(self):
        self.make_registry()
        runs, _ = self.build(self.req(areas=("registry",), tiers=("online",)))
        self.assertEqual(runs, [])


class TestExitCodes(unittest.TestCase):
    """T5 + specs §5."""

    @classmethod
    def setUpClass(cls):
        cls.m = _main()

    def test_combine(self):
        c = self.m.combine_exit_codes
        self.assertEqual(c([]), 0)
        self.assertEqual(c([0, 0]), 0)
        self.assertEqual(c([0, 1]), 1)
        self.assertEqual(c([1, 2]), 2)
        self.assertEqual(c([2, 130, 1]), 130)

    def test_pytest_specific_codes_count_as_red(self):
        # pytest: 2 abgebrochen, 3 interner Fehler -> rot (1); 4 Bedienfehler -> 2;
        # 5 "nichts gesammelt" -> gruen (0)
        c = self.m.combine_exit_codes
        self.assertEqual(c([3]), 1)
        self.assertEqual(c([4]), 2)
        self.assertEqual(c([5]), 0)
        self.assertEqual(c([5, 3]), 1)


class _TimedOut(io.TextIOBase):
    def __init__(self):
        self.chunks = []

    def write(self, s):
        self.chunks.append((time.monotonic(), s))
        return len(s)

    def text(self):
        return "".join(s for _, s in self.chunks)

    def first_time(self, needle):
        acc = ""
        for t, s in self.chunks:
            acc += s
            if needle in acc:
                return t
        raise AssertionError(f"{needle!r} nicht in der Ausgabe: {acc!r}")


class TestRunTestRuns(unittest.TestCase):
    """T5, T6, T7 + specs §4, §5."""

    @classmethod
    def setUpClass(cls):
        cls.m = _main()

    def run_(self, code, label="lauf", notices=()):
        out = _TimedOut()
        run = self.m.TbTestRun(label=label, cmd=[sys.executable, "-c", code],
                               cwd=Path(tempfile.gettempdir()), env={})
        rc = self.m.run_test_runs([run], list(notices), out=out)
        return rc, out

    def test_live_output(self):
        # Marker zusammengesetzt: die Kopfzeile zeigt den Befehl, dort duerfen sie nicht stehen
        # (Owner-OK OODA 4, Fehler im eingefrorenen Test).
        rc, out = self.run_("import time; print('ers'+'te', flush=True); time.sleep(1.0); print('zwe'+'ite')")
        self.assertEqual(rc, 0, out.text())
        self.assertGreater(out.first_time("zweite") - out.first_time("erste"), 0.5)

    def test_header_before_child_output(self):
        rc, out = self.run_("print('kind')", label="core fast+slow")
        text = out.text()
        self.assertLess(text.index("core fast+slow"), text.index("kind"))

    def test_exit_code_of_child(self):
        rc, _ = self.run_("raise SystemExit(1)")
        self.assertEqual(rc, 1)

    def test_highest_code_over_runs(self):
        mk = lambda code: self.m.TbTestRun(label="x", cmd=[sys.executable, "-c", code],
                                           cwd=Path(tempfile.gettempdir()), env={})
        rc = self.m.run_test_runs([mk("raise SystemExit(1)"), mk("pass")], [], out=_TimedOut())
        self.assertEqual(rc, 1)

    def test_notices_printed_and_green(self):
        rc, out = self.run_("pass", notices=["registry übersprungen: kein Checkout unter /x"])
        self.assertEqual(rc, 0)
        self.assertIn("registry übersprungen: kein Checkout unter /x", out.text())

    def test_no_runs_is_green(self):
        out = _TimedOut()
        self.assertEqual(self.m.run_test_runs([], ["registry übersprungen: …"], out=out), 0)


class TestRunTestCommand(unittest.TestCase):
    """E18, specs §5: Bedienfehler -> Exit 2, Meldung auf stderr, kein pytest."""

    @classmethod
    def setUpClass(cls):
        cls.m = _main()

    def call(self, argv, repo):
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = self.m.run_test_command(argv, repo, out=out)
        return rc, out.getvalue(), err.getvalue()

    def test_no_checkout(self):
        rc, out, err = self.call([], Path(tempfile.mkdtemp(prefix="tb_no_checkout_")))
        self.assertEqual(rc, 2)
        self.assertIn("Checkout", err)

    def test_unknown_area_real_repo(self):
        rc, out, err = self.call(["nosuch"], REPO)
        self.assertEqual(rc, 2)
        self.assertIn("nosuch", err)
        self.assertNotIn("pytest", out)

    def test_load_namespace_without_areas(self):
        repo = Path(tempfile.mkdtemp(prefix="tb_conftest_ohne_areas_"))
        (repo / "conftest.py").write_text("X = 1\n", encoding="utf-8")
        with self.assertRaises(self.m.TbTestUsageError):
            self.m.load_test_namespace(repo)


class TestTbEntryPoint(unittest.TestCase):
    """E1/E9 von aussen: `python -m toolboxv2 --test …` (= `tb --test …`)."""

    def tb(self, *args):
        return subprocess.run([sys.executable, "-m", "toolboxv2", "--test", *args],
                              cwd=REPO, capture_output=True, text=True, timeout=60)

    def test_unknown_area_exit_2(self):
        r = self.tb("nosuch")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("nosuch", r.stderr)
        self.assertIn("manifest", r.stderr)

    def test_registry_is_area_not_runner(self):
        # `registry` ist auch ein Runner-Name; nach --test ist es ein Bereich
        r = self.tb("registry", "--online")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("Unknown command", r.stdout + r.stderr)

    def test_old_kwargs_exit_2(self):
        r = self.tb("--kwargs", "registry")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)


# ── T12: CI ──────────────────────────────────────────────────────────────────

class TestCiUsesTbTest(unittest.TestCase):
    """T12 + E14."""

    @classmethod
    def setUpClass(cls):
        cls.text = (REPO / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")

    def test_no_dead_integration_step(self):
        self.assertNotIn("tests/integration", self.text)

    def test_no_direct_pytest(self):
        hits = [ln.strip() for ln in self.text.splitlines()
                if re.search(r"python -m pytest\b|(^|run:|[;&|])\s*pytest\s", ln.strip())
                and not ln.strip().startswith("#")]
        self.assertEqual(hits, [])

    def test_fast_slow_and_online_steps(self):
        self.assertRegex(self.text, r"tb --test(\s|$)")
        self.assertIn("tb --test --online", self.text)


if __name__ == "__main__":
    unittest.main()
