"""tb_data Phase 9 Schritt 5 (E34): BlobFile und FileHandler als dünne Adapter auf tb_data.

BlobFile("<blob_id>/<pfad>") liegt in Namensraum blob.<blob_id klein>, Key = <pfad>;
FileHandler in fh.<mod klein>.config bzw. .data. Geschrieben über die alte API, gelesen nach
Neustart (neuer Prozess), verschlüsselt auf Platte; migrierte Altdaten werden gefunden.
"""
import base64
import textwrap

import unittest
from importlib.util import find_spec

from ._base import UmstellungCase

BF = "from toolboxv2.utils.extras.blobs import BlobFile\n"


class BlobFileTest(UmstellungCase):

    def bf(self, body):
        return self.app_py(BF + textwrap.dedent(body))

    def raw(self, ns, key):
        out = self.app_py(f"""
            from toolboxv2 import tb_data
            import base64
            v = tb_data.open_store(app.id).namespace({ns!r}).get({key!r})
            out = v and base64.b64encode(v).decode()
        """)
        return out and base64.b64decode(out)

    def test_write_read_survives_restart_encrypted(self):
        self.bf("""
            with BlobFile("MyBlob/sub/dir/f.json", "w") as f:
                f.write_json({"geheim": "blobwert-4711"})
            with BlobFile("MyBlob/plain.txt", "w") as f:
                f.write("teil1-")
                f.write(b"teil2")
        """)
        self.assertEqual(self.raw("blob.myblob", "sub/dir/f.json"), b'{"geheim": "blobwert-4711"}')
        self.assert_not_plain("blobwert-4711", "teil1-teil2")
        out = self.bf("""
            with BlobFile("MyBlob/sub/dir/f.json", "r") as f:
                a = f.read_json()
            with BlobFile("MyBlob/plain.txt", "r") as f:
                b = f.read().decode()
            with BlobFile("MyBlob/missing.json", "r") as f:
                c = [f.read_json(), f.read()]
            out = [a, b, c, BlobFile("MyBlob/plain.txt").exists(), BlobFile("MyBlob/nope").exists()]
        """)
        self.assertEqual(out, [{"geheim": "blobwert-4711"}, "teil1-teil2", [{}, "b''"], True, False])

    def test_custom_key_layer(self):
        out = self.bf("""
            from toolboxv2.utils.security.cryp import Code
            k = Code.generate_symmetric_key()
            with BlobFile("cli/secret.c", "w", key=k) as f:
                f.write(b"mit-schluessel")
            with BlobFile("cli/secret.c", "r", key=k) as f:
                ok = f.read()
            try:
                with BlobFile("cli/secret.c", "r", key=Code.generate_symmetric_key()) as f:
                    bad = f.read()
            except ValueError:
                bad = "ValueError"
            out = [ok.decode(), bad]
        """)
        self.assertEqual(out, ["mit-schluessel", "ValueError"])
        self.assertNotEqual(self.raw("blob.cli", "secret.c"), b"mit-schluessel")

    def test_mode_rules(self):
        out = self.bf("""
            res = []
            for mode, op in (("r", lambda f: f.write("x")), ("w", lambda f: f.read())):
                try:
                    with BlobFile("m/x.txt", mode) as f:
                        op(f)
                    res.append("ok")
                except OSError:
                    res.append("OSError")
            try:
                BlobFile("nurid")
            except ValueError:
                res.append("ValueError")
            out = res
        """)
        self.assertEqual(out, ["OSError", "OSError", "ValueError"])

    def test_migrated_blobs_are_found(self):
        exp = self.install_legacy_and_migrate()
        out = self.bf("""
            with BlobFile("cli/macros.json", "r") as f:
                a = f.read_json()
            with BlobFile("Users/x/y/board.bin", "r") as f:
                b = len(f.read())
            out = [a, b]
        """)
        self.assertEqual(out, [{"m1": "echo hi"}, len(base64.b64decode(exp["blobs"]["Users/x/y/board.bin"]))])


class CliSessionTest(UmstellungCase):
    """cli_sessions: Session (utils) und LogInSystem (CloudM) über tb_data; alte Sessions werden
    bewusst nicht übernommen (neu anmelden, UPGRADE.md)."""

    def test_session_and_login_survive_restart_encrypted(self):
        self.app_py("""
            import asyncio
            from toolboxv2.utils.system.session import Session
            from toolboxv2.mods.CloudM import LogInSystem as li
            s = Session()                      # Singleton, schon von der App angelegt
            s.username = "kim"
            assert s._save_session_token("at-geheim-1", "rt-2", "u_k")
            assert asyncio.run(li._save_cli_token(app, "kim", {"access_token": "at-login-3",
                                                                "user_id": "u_k"}))
        """)
        self.assertEqual(self.stored("cli_sessions", "kim")["access_token"], "at-geheim-1")
        self.assertEqual(self.keys("cli_sessions"), ["kim", "login/kim"])
        self.assert_not_plain("at-geheim-1", "at-login-3")
        out = self.app_py("""
            import asyncio
            from toolboxv2.utils.system.session import Session
            from toolboxv2.mods.CloudM import LogInSystem as li
            s = Session()
            s.username = "kim"
            found = li._find_cli_session(app)
            out = [s._load_session_token()["user_id"], found["username"],
                   found["session_data"]["access_token"],
                   asyncio.run(li._clear_cli_token(app, "kim")), li._find_cli_session(app)]
        """)
        self.assertEqual(out, ["u_k", "kim", "at-login-3", True, None])


FH = "from toolboxv2.utils.system.file_handler import FileHandler\n"


class FileHandlerTest(UmstellungCase):

    def fh(self, body):
        return self.app_py(FH + textwrap.dedent(body))

    def test_config_and_data_survive_restart_encrypted(self):
        self.fh("""
            c = FileHandler("x.config", "My.Mod", keys={"tok": "token-key"}, defaults={"tok": "d"})
            c.load_file_handler()
            c.add_to_save_file_handler("tok", "fh-geheim-77")
            c.save_file_handler()
            d = FileHandler("anything.data", "My.Mod")
            d.set("n", [1, 2])
            d.set("weg", 1)
            d.save()
            d.delete("weg")
            d.save()
        """)
        self.assertEqual(self.stored("fh.my-mod.config", "token-key"), "fh-geheim-77")
        self.assertEqual(self.keys("fh.my-mod.data"), ["n"])
        self.assert_not_plain("fh-geheim-77")
        out = self.fh("""
            c = FileHandler("other.config", "My.Mod", keys={"tok": "token-key"}, defaults={"tok": "d"})
            c.load_file_handler()
            with FileHandler("y.data", "My.Mod") as d:
                n = d.get("n")
            out = [c.get_file_handler("tok"), n, FileHandler("z.data", "Other").load().to_dict()]
        """)
        self.assertEqual(out, ["fh-geheim-77", [1, 2], {}])

    def test_migrated_config_is_found(self):
        exp = self.install_legacy_and_migrate()
        out = self.fh("""
            out = [FileHandler("cloudm.config", "CloudM").load().to_dict(),
                   FileHandler("x.data", "MyMod-Sub").load().get("items")]
        """)
        self.assertEqual(out, [exp["fh"]["CloudM"]["values"], ["x", "y"]])


class BlobStorageUsersTest(UmstellungCase):
    """Frühere BlobStorage-Nutzer direkt auf tb_data: FileWidget, o2_intel, WhatsAppTb."""

    def test_filewidget_chunked_upload_survives_restart_encrypted(self):
        self.app_py("""
            import importlib, tempfile
            fw = importlib.import_module("toolboxv2.mods.FileWidget")
            up = fw.FileUploadHandler(tempfile.mkdtemp())
            files = fw.UserFiles(app.id, "usr_F1")
            for i, part in enumerate([b"chunk-geheim-", b"zwei"]):
                up.save_file(fw.ChunkInfo("../doc.txt", i, 2, part), files)
        """)
        out = self.app_py("""
            import importlib
            fw = importlib.import_module("toolboxv2.mods.FileWidget")
            f = fw.UserFiles(app.id, "usr_F1")
            out = [f.list(), f.read("doc.txt").decode(), fw.UserFiles(app.id, "usr_F2").list()]
        """)
        self.assertEqual(out, [["doc.txt"], "chunk-geheim-zwei", []])
        self.assert_not_plain("chunk-geheim-zwei")

    def test_filewidget_download_streams_in_pieces(self):
        """§19.4 L8: Download in Stücken mit Länge und Dateiname; gelöschte Datei = 404."""
        out = self.app_py("""
            import asyncio, hashlib, importlib, os
            from types import SimpleNamespace
            fw = importlib.import_module("toolboxv2.mods.FileWidget")
            files, mod = fw.UserFiles(app.id, "u"), SimpleNamespace(app=app)
            data = os.urandom(3 * 2**20 + 5)
            with files.open_writer("ä 1.bin") as w:
                w.write(data)
            async def load():
                res = (await fw._prepare_file_response(mod, files, "ä 1.bin", row=True)).get()
                return res["headers"], [p async for p in res["generator"]]
            head, parts = asyncio.run(load())
            files.ns.delete("u/ä 1.bin")
            gone = asyncio.run(fw._prepare_file_response(mod, files, "ä 1.bin", row=True))
            out = [head, b"".join(parts) == data, max(map(len, parts)), gone.info.exec_code]
        """)
        self.assertEqual(out, [{"Content-Length": str(3 * 2**20 + 5),
                                "Content-Disposition": "attachment; filename*=UTF-8''%C3%A4%201.bin"},
                               True, 2**20, 404])

    def test_o2_intel_reports_survive_restart(self):
        self.app_py("""
            import time
            from toolboxv2.flows.exotic import o2_intel as o2
            s = o2._get_storage(app)
            o2.save_report(s, "errors", {"n": 1})
            time.sleep(1.1)
            o2.save_report(s, "errors", {"n": 2})
        """)
        out = self.app_py("""
            from toolboxv2.flows.exotic import o2_intel as o2
            s = o2._get_storage(app)
            out = [o2.load_latest_report(s, "errors"),
                   [h["data"]["n"] for h in o2.load_report_history(s, "errors")],
                   o2.load_latest_report(s, "usage")]
        """)
        self.assertEqual(out, [{"n": 2}, [1, 2], None])

    @unittest.skipUnless(find_spec("google") and find_spec("google.oauth2") and find_spec("dateutil"),
                         "optional packages of mods/WhatsAppTb missing (google-auth, python-dateutil)")
    def test_whatsapp_documents_survive_restart(self):
        doc_id = self.app_py("""
            from toolboxv2 import tb_data
            from toolboxv2.mods.WhatsAppTb.client import DocumentSystem
            d = DocumentSystem(tb_data.open_store(app.id).namespace("whatsapptb.docs"))
            out = d.save_document(b"rechnung inhalt", "r.pdf", "pdf")
        """)
        out = self.app_py(f"""
            from toolboxv2 import tb_data
            from toolboxv2.mods.WhatsAppTb.client import DocumentSystem
            d = DocumentSystem(tb_data.open_store(app.id).namespace("whatsapptb.docs"))
            out = [[x["name"] for x in d.list_documents()], [x["id"] for x in d.search_documents("inhalt")],
                   d.delete_document({doc_id!r}), d.list_documents()]
        """)
        self.assertEqual(out, [["r.pdf"], [doc_id], True, []])


SS = ("from toolboxv2.utils.extras.db.scoped_storage import ScopedBlobStorage, UserContext, Scope\n"
      "def st():\n"
      "    u = UserContext(user_id='usr_S1', username='s', encryption_key=__import__('base64').urlsafe_b64encode(b'k' * 32))\n"
      "    return ScopedBlobStorage(u, cache_dir=__import__('tempfile').mkdtemp(), local_db_path='on')\n")


class ScopedStorageLocalTest(UmstellungCase):
    """scoped_storage: lokaler USER_PRIVATE-Speicher auf tb_data statt MobileDB (P9 S6)."""

    def ss(self, body):
        return self.app_py(SS + textwrap.dedent(body))

    def test_private_blobs_survive_restart_in_tb_data(self):
        self.ss("""
            s = st()
            s.write("notes/a.txt", b"scoped-geheim-1", Scope.USER_PRIVATE)
            s.write("notes/b.txt", b"zwei", Scope.USER_PRIVATE)
            s.write("other/c.txt", b"drei", Scope.USER_PRIVATE)
        """)
        out = self.ss("""
            s = st()
            out = [s.read("notes/a.txt", Scope.USER_PRIVATE, use_cache=False).decode(),
                   sorted(m.path for m in s.list("notes/", Scope.USER_PRIVATE)),
                   s.exists("notes/b.txt", Scope.USER_PRIVATE),
                   s.delete("notes/b.txt", Scope.USER_PRIVATE)]
            out.append(s.exists("notes/b.txt", Scope.USER_PRIVATE))
        """)
        self.assertEqual(out[0], "scoped-geheim-1")
        self.assertEqual([p.rsplit("/", 1)[-1] for p in out[1]], ["a.txt", "b.txt"])
        self.assertEqual(out[2:], [True, True, False])
        self.assertTrue(self.keys("scoped_storage.private"))
        self.assert_not_plain("scoped-geheim-1")
