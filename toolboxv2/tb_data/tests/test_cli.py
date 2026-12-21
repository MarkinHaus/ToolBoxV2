"""specs.md §13: `tb data …` über den echten Eingang (Unterprozess `python -m toolboxv2 data …`).

P (Exit-Codes): 0 = ok, 1 = DataError (Meldung auf stderr), 2 = Bedienfehler.
P: jeder Befehl nimmt `--app-id`; ohne sie dieselbe ID wie die App:
   `<Inhalt von data_root()/last-app-prefix.txt>-<platform.node()>`.
P: `export -` schreibt den tar-Strom auf stdout, den Paket-Key auf stderr; `export <datei>`
   schreibt den Paket-Key auf stdout.
"""
import io
import json
import os
import platform
import tarfile
import unittest
import uuid

from ._helpers import APP, PACKAGE_KEY_RE, DataCase


class CliCase(DataCase):
    manifest_db = {"inline_max_kb": 4, "chunk_kb": 4}

    def ok(self, *argv, **kw):
        p = self.tb(*argv, **kw)
        self.assertEqual(p.returncode, 0, (argv, p.stdout[-2000:], p.stderr[-2000:]))
        return p

    def text(self, p):
        return p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


class StatusTest(CliCase):

    def test_status_shows_path_and_seq(self):
        s = self.open()
        s.namespace("t").set("k", b"v")
        s.close()
        out, err = self.text(self.ok("status", "--app-id", APP))
        self.assertIn(str(self.db_path()), out)
        self.assertIn("seq", out.lower())

    def test_status_fix_removes_orphan_blob_files_only(self):
        """§5.2: verwaiste Dateien räumt `tb data status --fix` auf."""
        ns = self.ns()
        ns.set("big", os.urandom(20 * 1024))
        self.open().close()
        kept = self.sql("SELECT blob FROM kv WHERE key='big'")[0][0]
        orphan = self.blobs_dir() / str(uuid.uuid4())
        orphan.write_bytes(b"\x02junk")
        self.ok("status", "--app-id", APP)
        self.assertTrue(orphan.exists(), "status without --fix must not delete")
        self.ok("status", "--fix", "--app-id", APP)
        self.assertFalse(orphan.exists())
        self.assertTrue((self.blobs_dir() / kept).exists())
        self.assertEqual(len(self.ns().get("big")), 20 * 1024)

    def test_default_app_id_like_the_app(self):
        (self.home / ".data").mkdir(parents=True, exist_ok=True)
        (self.home / ".data" / "last-app-prefix.txt").write_text("xyz", encoding="utf-8")
        app_id = f"xyz-{platform.node()}"
        s = self.open(app_id)
        s.namespace("t").set("k", b"v")
        s.close()
        out, _ = self.text(self.ok("status"))
        self.assertIn(str(self.db_path(app_id)), out)

    def test_usage_error_exit_2(self):
        self.assertEqual(self.tb("frobnicate").returncode, 2)
        self.assertEqual(self.tb("import", "x.tar").returncode, 2)       # --key fehlt

    def test_device_key_error_exit_1_names_fix(self):
        self.ns().set("k", b"v")
        self.open().close()
        self.key_file().unlink()
        p = self.tb("status", "--app-id", APP)
        self.assertEqual(p.returncode, 1)
        self.assertIn("tb_data.key", p.stderr.decode())


class RekeyCliTest(CliCase):

    def test_rekey_wraps_key_file(self):
        self.ns().set("k", b"v")
        self.open().close()
        self.ok("rekey", env={"TB_DATA_KEY": "cli-secret"})
        self.assertIs(json.loads(self.key_file().read_text())["wrapped"], True)
        p = self.tb("status", "--app-id", APP)
        self.assertEqual(p.returncode, 1)
        self.assertIn("tb data rekey --old-key-env", p.stderr.decode())
        self.ok("rekey", "--old-key-env", "OLDK", env={"OLDK": "cli-secret", "TB_DATA_KEY": "new"})
        self.ok("status", "--app-id", APP, env={"TB_DATA_KEY": "new"})


class ExportImportCliTest(CliCase):

    def setUp(self):
        super().setUp()
        t = self.ns()
        t.set("USER::u1::a", b"1")
        t.set("OTHER::b", b"2")
        self.ns("x").set("k", b"3")
        self.open().close()
        self.home_b = self.tmp / "home_b"
        self.home_b.mkdir()
        self.write_manifest(self.manifest_db, home=self.home_b)

    def b(self, *argv, **kw):
        env = {"TB_HOME": str(self.home_b)}
        env.update(kw.pop("env", {}))
        return self.tb(*argv, env=env, **kw)

    def b_store(self):
        self.use_home(self.home_b)
        return self.open()

    def test_export_file_prints_key_import_file(self):
        out_file = self.tmp / "pkg.tar"
        out, err = self.text(self.ok("export", str(out_file), "--app-id", APP))
        keys = PACKAGE_KEY_RE.findall(out)
        self.assertEqual(len(keys), 1, out)
        self.assertTrue(tarfile.is_tarfile(out_file))
        self.assertNotIn(keys[0].encode(), out_file.read_bytes())
        p = self.b("import", str(out_file), "--key", keys[0], "--app-id", APP)
        self.assertEqual(p.returncode, 0, p.stderr)
        b = self.b_store()
        self.assertEqual(b.namespace("t").get("USER::u1::a"), b"1")
        self.assertEqual(b.namespace("x").get("k"), b"3")

    def test_export_stdout_import_stdin(self):
        p = self.ok("export", "-", "--app-id", APP)
        keys = PACKAGE_KEY_RE.findall(p.stderr.decode())
        self.assertEqual(len(keys), 1, p.stderr)
        with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r|") as t:
            self.assertEqual(next(iter(t)).name, "manifest.json")
        q = self.b("import", "-", "--key", keys[0], "--app-id", APP, input_bytes=p.stdout)
        self.assertEqual(q.returncode, 0, q.stderr)
        self.assertEqual(self.b_store().namespace("t").get("OTHER::b"), b"2")

    def test_export_selection_ns_prefix_since(self):
        p = self.ok("export", "-", "--app-id", APP, "--ns", "t", "--prefix", "USER::")
        key = PACKAGE_KEY_RE.findall(p.stderr.decode())[0]
        self.assertEqual(self.b("import", "-", "--key", key, "--app-id", APP,
                                input_bytes=p.stdout).returncode, 0)
        b = self.b_store()
        self.assertEqual(b.namespace("t").list(), ["USER::u1::a"])
        self.assertEqual(b.namespace("x").list(), [])
        b.close()
        self.use_home(self.home)
        s = self.open()
        seq = s.status()["seq"]
        s.namespace("t").set("NEW", b"n")
        s.close()
        p = self.ok("export", "-", "--app-id", APP, "--since", str(seq))
        rows = [m.name for m in tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r|")
                if m.name.startswith("r/")]
        self.assertEqual(rows, [f"r/{seq + 1}.json"])

    def test_import_wrong_key_exit_1_nothing_written(self):
        out_file = self.tmp / "pkg.tar"
        self.ok("export", str(out_file), "--app-id", APP)
        p = self.b("import", str(out_file), "--key", "tbd1-" + "A" * 43, "--app-id", APP)
        self.assertEqual(p.returncode, 1)
        self.assertTrue(p.stderr.strip())
        self.assertEqual(self.b_store().namespace("t").list(), [])


class ConflictsCliTest(CliCase):

    def test_conflicts_list_and_drop(self):
        self.fix_clock()
        a = self.open()
        home_b = self.tmp / "home_b"
        self.use_home(home_b)
        b = self.open()
        a.namespace("t").set("k", b"base")
        buf = io.BytesIO()
        info = a.export(buf)
        b.import_(io.BytesIO(buf.getvalue()), info.package_key)
        self.advance(1)
        b.namespace("t").set("k", b"b")
        self.advance(1)
        a.namespace("t").set("k", b"a")
        buf = io.BytesIO()
        info = a.export(buf, since=b.peer_since(a.status()["device_id"]))
        b.import_(io.BytesIO(buf.getvalue()), info.package_key)
        copy_key = b.conflicts()[0]["copy_key"]
        a.close()
        b.close()
        env = {"TB_HOME": str(home_b)}
        out = self.ok("conflicts", "list", "--app-id", APP, env=env).stdout.decode()
        self.assertIn(copy_key, out)
        self.ok("conflicts", "drop", "--ns", "t", "--app-id", APP, env=env)
        out = self.ok("conflicts", "list", "--app-id", APP, env=env).stdout.decode()
        self.assertNotIn(copy_key, out)
        self.assertEqual(self.open().conflicts(), [])


class MigrateCliTest(CliCase):

    def test_migrate_dry_run_and_run(self):
        self.install_legacy()
        app = self.expected_legacy()["app_id"]
        env = {"TB_R_KEY": os.environ["TB_R_KEY"]}
        self.ok("migrate", "--dry-run", "--app-id", app, env=env)
        self.assertFalse(self.db_path(app).exists())
        self.ok("migrate", "--app-id", app, env=env)
        self.assertEqual(self.open(app).namespace("cloudm.auth").get_json("invitation::abc"), "pending")


if __name__ == "__main__":
    unittest.main()
