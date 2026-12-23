"""specs.md §12 (E36, E38, E42): `tb data migrate` gegen Fixtures, die mit dem echten Altcode
erzeugt wurden (fixtures/make_legacy_fixtures.py).

Owner-Entscheidungen 2026-12-21 (Phase 5, im Bericht P-Nummern):
- MiniDictDB / CB: Keys unverändert, Wert = UTF-8-JSON des alten Werts. Namensraum nach der
  Präfix-Tabelle specs.md §17 P1 (Test-Review 2026-12-21: volle Tabelle nach §14); Rest → legacy.db
- FileHandler: `.config/<Mod>/_main.json` → fh.<mod klein>.config, `.data/<Mod>/_main.json`
  → fh.<mod klein>.data; Key = Key aus _main.json, Wert = JSON
- BlobStorage: blob.<blob_id klein>, Key = Ordner/…/Datei (`|` → `/`), Wert = Bytes der Datei
- CLI: `--app-id` (Default wie die App)
"""
import base64
import os
import shutil
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

from ._helpers import FIXTURES, REPO_ROOT, DataCase, tree_snapshot, wait_until

# specs.md §17 P1: Präfix -> Namensraum (erste Zeile, die passt), sonst legacy.db
PREFIX_NS = (
    (("AUTH_", "USER::", "CLERK_USER::", "invitation::"), "cloudm.auth"),
    (("User::Instance::", "CLI::Session::", "user_instances::"), "cloudm.userinstances"),
    (("Session::", "email_waiting_list"), "cloudm.dashboard"),
    (("CONTAINER",), "containermanager"),
    (("LIVE_UI::",), "tray_api"),
    (("verification_",), "codeverification"),
)
MARKERS = {"migrated_minidictdb", "migrated_filehandler", "migrated_blobstorage", "migrated_cb_offline"}


def target_ns(key: str) -> str:
    for prefixes, ns in PREFIX_NS:
        if key.startswith(prefixes):
            return ns
    return "legacy.db"


class MigrateCase(DataCase):

    def setUp(self):
        super().setUp()
        self.exp = self.expected_legacy()
        self.app = self.exp["app_id"]
        self.install_legacy()

    def migrate(self, *args):
        return self.cli("migrate", "--app-id", self.app, *args)

    def store(self):
        return self.open(self.app)

    def legacy_files(self):
        return {**{f"home/{k}": v for k, v in tree_snapshot(self.home).items()},
                **{f"userhome/{k}": v for k, v in tree_snapshot(self.userhome).items()}}

    def assert_minidict(self):
        s = self.store()
        for key, value in self.exp["minidict"].items():
            self.assertEqual(s.namespace(target_ns(key)).get_json(key), value, key)

    def assert_cb(self):
        s = self.store()
        for key, value in self.exp["cb"].items():
            self.assertEqual(s.namespace(target_ns(key)).get_json(key), value, key)

    def assert_fh(self):
        s = self.store()
        for mod, d in self.exp["fh"].items():
            ns = s.namespace(f"fh.{mod.lower()}.{d['kind']}")
            self.assertEqual(sorted(ns.list()), sorted(d["values"]), mod)
            for k, v in d["values"].items():
                self.assertEqual(ns.get_json(k), v, (mod, k))

    def assert_blobs(self, expected=None):
        s = self.store()
        for path, b64 in (expected or self.exp["blobs"]).items():
            parts = path.split("/")
            ns = s.namespace(f"blob.{parts[0].lower()}")
            self.assertEqual(ns.get("/".join(parts[1:])), base64.b64decode(b64), path)


class SourcesTest(MigrateCase):

    def test_every_source_migrated_old_files_stay(self):
        """§12 jede Quelle; Altdateien bleiben liegen (byte-gleich)."""
        before = {k: v for k, v in self.legacy_files().items()}
        code, out, err = self.migrate()
        self.assertEqual(code, 0, err)
        self.assert_minidict()
        self.assert_cb()
        self.assert_fh()
        self.assert_blobs()
        after = self.legacy_files()
        for rel, digest in before.items():
            self.assertEqual(after.get(rel), digest, f"legacy file changed or removed: {rel}")

    def test_cb_keys_come_back_with_double_colon(self):
        """CB speichert `::` als `/` im Pfad; die Keys kommen aus der Manifest-Tabelle zurück."""
        self.assertEqual(self.migrate()[0], 0)
        auth = self.store().namespace("cloudm.auth")
        self.assertIn("AUTH_USER::bob", auth.list())
        self.assertNotIn("AUTH_USER/bob", auth.list())
        self.assertIsNone(self.store().namespace("legacy.db").get("_manifest"))

    def test_markers_set_and_second_run_does_not_repeat(self):
        """Marker meta.migrated_<quelle> verhindert eine Wiederholung."""
        self.assertEqual(self.migrate()[0], 0)
        meta = {k for (k,) in self.sql("SELECT k FROM meta WHERE k LIKE 'migrated_%'", app=self.app)}
        self.assertEqual(meta, MARKERS)
        auth = self.store().namespace("cloudm.auth")
        auth.set_json("AUTH_USER::alice", "changed after migration")
        self.store().close()
        code, out, err = self.migrate()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.store().namespace("cloudm.auth").get_json("AUTH_USER::alice"),
                         "changed after migration")

    def test_dry_run_changes_nothing_and_shows_sources(self):
        before = self.legacy_files()
        code, out, err = self.migrate("--dry-run")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.legacy_files(), before, "dry-run wrote something")
        self.assertFalse(self.db_path(self.app).exists())
        for name in ("MiniDictDB.json", "offline.db", "blobs.db", "_main.json"):
            self.assertIn(name, out)

    def test_tb_r_key_wrong_encrypted_sources_fail_loud_plain_ones_migrate(self):
        """E18: Altdaten nur mit dem aktuellen TB_R_KEY; nicht lesbar → laut, die anderen laufen."""
        os.environ["TB_R_KEY"] = "wrong"
        code, out, err = self.migrate()
        self.assertNotEqual(code, 0)
        self.assertIn("TB_R_KEY", err)
        self.assertIn("MiniDictDB.json", err)
        self.assert_cb()                                            # Klartext
        ns = self.store().namespace("fh.mymod-sub.data")            # unverschlüsselt
        self.assertEqual(ns.get_json("count"), 3)
        self.assertIsNone(self.store().namespace("cloudm.auth").get("AUTH_USER::alice"))
        meta = {k for (k,) in self.sql("SELECT k FROM meta WHERE k LIKE 'migrated_%'", app=self.app)}
        self.assertNotIn("migrated_minidictdb", meta)

    def test_unreadable_source_loud_others_continue_and_retry_later(self):
        mdb = self.home / ".data" / self.app / "MiniDictDB.json"
        good = mdb.read_bytes()
        mdb.write_text('{"data": "kaputt"}', encoding="utf-8")
        code, out, err = self.migrate()
        self.assertNotEqual(code, 0)
        self.assertIn("MiniDictDB.json", err)
        self.assert_cb()
        self.assert_fh()
        self.assert_blobs()
        self.store().close()
        mdb.write_bytes(good)                                       # Behebung, dann erneut
        code, out, err = self.migrate()
        self.assertEqual(code, 0, err)
        self.assert_minidict()


class PickleTest(MigrateCase):

    def test_malicious_pickle_rejected_other_blobs_and_sources_migrate(self):
        """§12: Unpickler lehnt jede Klasse ab; __reduce__ → os.system läuft nicht."""
        shutil.copyfile(FIXTURES / "evil" / "blobs.db", self.home / ".data" / "blob_cache" / "blobs.db")
        pwned = self.home / "PWNED_by_pickle"
        code, out, err = self.migrate()
        self.assertFalse(pwned.exists(), "pickle payload was executed")
        self.assertNotEqual(code, 0)
        self.assertIn("evil", err)
        self.assert_blobs(self.exp["evil_good"])
        self.assertEqual(self.store().namespace("blob.evil").list(), [])
        self.assert_minidict()


class EvalTest(MigrateCase):

    def test_minidictdb_python_expression_not_evaluated(self):
        """§13: MiniDictDB mit `ast.literal_eval`, nie eval (der Altcode evaluiert, local_instance.py:27)."""
        shutil.copyfile(FIXTURES / "evil" / "MiniDictDB.json",
                        self.home / ".data" / self.app / "MiniDictDB.json")
        pwned = self.home / "PWNED_by_eval"
        code, out, err = self.migrate()
        self.assertFalse(pwned.exists(), "MiniDictDB text was evaluated")
        self.assertNotEqual(code, 0)
        self.assertIn("MiniDictDB.json", err)
        self.assertIsNone(self.store().namespace("legacy.db").get("k"))
        self.assert_cb()


class StartNoticeTest(MigrateCase):

    _OPEN_TWICE = r"""
from toolboxv2 import tb_data
s = tb_data.open_store(ARGS[0]); s.close()
s = tb_data.open_store(ARGS[0]); s.namespace("t").set("k", b"v"); s.close()
print("ok")
"""

    def notices(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [l for l in proc.stderr.splitlines() if "tb data migrate" in l]

    def test_notice_once_per_start_until_migrated(self):
        """E38: Altdaten ohne Marker → der Start meldet einmal `tb data migrate`, kein Import."""
        self.assertEqual(len(self.notices(self.child(self._OPEN_TWICE, self.app))), 1)
        self.assertIsNone(self.store().namespace("cloudm.auth").get("AUTH_USER::alice"))
        self.store().close()
        self.assertEqual(self.migrate()[0], 0)
        self.store().close()
        self.assertEqual(self.notices(self.child(self._OPEN_TWICE, self.app)), [])

    def test_no_notice_without_legacy_data(self):
        for d in (self.home, self.userhome):
            shutil.rmtree(d)
            d.mkdir()
        self.assertEqual(self.notices(self.child(self._OPEN_TWICE, "fresh-app")), [])


_OLD_MANIFEST = """\
manifest_version: '1.0.0'
external_key_mode: strict
app: {name: Keep, instance_id: tbv2_keep}
database:
  mode: CB
  inline_max_kb: 2048
  local: {path: ./x}
  redis: {url: "redis://localhost"}
  minio: {endpoint: "127.0.0.1:9000"}
observability:
  terminal_level: CRITICAL
  sync: {enabled: true}
"""


class ManifestTest(DataCase):

    def setUp(self):
        super().setUp()
        self.path = self.home / "tb-manifest.yaml"
        self.path.write_text(_OLD_MANIFEST, encoding="utf-8")

    def test_manifest_removes_old_keys_with_bak(self):
        """E42: entfernt database.mode/local/redis/minio und observability.sync, legt .bak an,
        liest rohes YAML (das alte Manifest ist mit strict ungültig)."""
        import yaml
        code, out, err = self.cli("migrate", "--manifest")
        self.assertEqual(code, 0, err)
        self.assertEqual((self.home / "tb-manifest.yaml.bak").read_text(encoding="utf-8"), _OLD_MANIFEST)
        new = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.assertEqual(new["database"], {"inline_max_kb": 2048})
        self.assertNotIn("sync", new["observability"])
        self.assertEqual(new["observability"]["terminal_level"], "CRITICAL")
        self.assertEqual(new["app"]["name"], "Keep")
        self.assertEqual(new["external_key_mode"], "strict")
        from toolboxv2 import tb_manifest as tm
        m = tm.get_manifest(reload=True)                      # now valid with strict
        ok, msgs = tm.validate(m)
        self.assertTrue(ok, msgs)

    def test_manifest_dry_run_changes_nothing(self):
        code, out, err = self.cli("migrate", "--manifest", "--dry-run")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.path.read_text(encoding="utf-8"), _OLD_MANIFEST)
        self.assertFalse((self.home / "tb-manifest.yaml.bak").exists())
        self.assertIn("database.mode", out)


# --------------------------------------------------------------------------- online
_MINIO_GEN = r"""
import os, sys, types
sys.path.insert(0, sys.argv[1])
pkg = types.ModuleType("toolboxv2.mods.DB"); pkg.__path__ = [os.path.join(sys.argv[1], "toolboxv2", "mods", "DB")]
import toolboxv2  # real package (legacy code needs it)
sys.modules["toolboxv2.mods.DB"] = pkg
from toolboxv2.mods.DB.blob_instance import BlobDB
db = BlobDB()
assert db.initialize().is_ok()
assert db._local_minio is not None, "legacy BlobDB did not use MinIO"
for k, v in {"AUTH_USER::m1": {"name": "m1"}, "CONTAINER::m2": {"port": 1}, "misc::m3": [1]}.items():
    assert db.set(k, v).is_ok(), k
db.exit()
print("ok")
"""


def _minio_binary():
    for cand in (os.environ.get("TB_TEST_MINIO_BIN"), shutil.which("minio"),
                 str(Path.home() / "go" / "bin" / "minio")):
        if cand and Path(cand).is_file():
            return cand
    return None


class MinioTest(DataCase):
    """online (conftest ONLINE): echter lokaler MinIO, Daten mit dem echten Alt-BlobDB (CB) geschrieben."""

    def setUp(self):
        real_home = os.environ.get("HOME", "")
        super().setUp()
        binary = _minio_binary() or (str(Path(real_home) / "go" / "bin" / "minio") if real_home else None)
        if not binary or not Path(binary).is_file():
            self.fail("MinIO binary not found (TB_TEST_MINIO_BIN, PATH, ~/go/bin/minio); "
                      "build: go install github.com/minio/minio@latest")
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        env = dict(os.environ, MINIO_ROOT_USER="tbtestadmin", MINIO_ROOT_PASSWORD="tbtestsecret123")
        self.proc = subprocess.Popen([binary, "server", str(self.tmp / "minio"),
                                      "--address", f"127.0.0.1:{self.port}", "--console-address",
                                      "127.0.0.1:0"], env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        self.addCleanup(self._stop)

        def up():
            with socket.socket() as c:
                return c.connect_ex(("127.0.0.1", self.port)) == 0
        wait_until(up, timeout=30, what="minio listening")
        time.sleep(1.0)
        self.minio_env = {"MINIO_ENDPOINT": f"127.0.0.1:{self.port}", "MINIO_ACCESS_KEY": "tbtestadmin",
                          "MINIO_SECRET_KEY": "tbtestsecret123", "MINIO_SECURE": "false",
                          "SERVER_ID": "srvm", "IS_OFFLINE_DB": "false"}

    def _stop(self):
        self.proc.terminate()
        self.proc.wait(20)

    def test_from_minio(self):
        """§12: --from-minio liest den CB-Bucket tb-servers mit den alten MINIO_*."""
        env = dict(os.environ, **self.minio_env)
        gen = subprocess.run([sys.executable, "-c", _MINIO_GEN, str(REPO_ROOT)], env=env,
                             capture_output=True, text=True, timeout=180, cwd=str(self.tmp))
        self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
        os.environ.update(self.minio_env)
        code, out, err = self.cli("migrate", "--app-id", "app-m", "--from-minio")
        self.assertEqual(code, 0, err)
        s = self.open("app-m")
        self.assertEqual(s.namespace("cloudm.auth").get_json("AUTH_USER::m1"), {"name": "m1"})
        self.assertEqual(s.namespace("containermanager").get_json("CONTAINER::m2"), {"port": 1})
        self.assertEqual(s.namespace("legacy.db").get_json("misc::m3"), [1])
        meta = {k for (k,) in self.sql("SELECT k FROM meta WHERE k LIKE 'migrated_%'", app="app-m")}
        self.assertIn("migrated_minio", meta)


if __name__ == "__main__":
    unittest.main()
