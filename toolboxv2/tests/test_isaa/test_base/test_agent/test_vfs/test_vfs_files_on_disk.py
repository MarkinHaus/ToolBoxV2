"""cp, mv und PDFs in eingehaengten Ordnern: Auf der Platte zaehlt, was dort liegt, nicht was das VFS meldet."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from toolboxv2.mods.isaa.base.Agent.vfs_v2 import VirtualFileSystemV2
from toolboxv2.mods.isaa.base.patch.vfs_shell_tool import make_vfs_shell, make_vfs_view

BINAER = bytes(range(256)) * 20


def pdf(*zeilen: str) -> bytes:
    """Kleinste PDF mit echter Textebene."""
    text = "BT /F1 12 Tf 14 TL 50 700 Td " + " ".join(f"({z}) Tj T*" for z in zeilen) + " ET"
    teile = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
             "<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
             f"<</Length {len(text)}>>stream\n{text}\nendstream", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>"]
    out, stellen = b"%PDF-1.4\n", []
    for i, t in enumerate(teile, 1):
        stellen.append(len(out))
        out += f"{i} 0 obj{t}endobj\n".encode("latin-1")
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(f"{s:010d} 00000 n \n".encode() for s in stellen)
    return out + f"trailer<</Size 6/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF\n".encode()


class AufDerPlatte(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve() / "p"
        (self.d / "neu").mkdir(parents=True)
        (self.d / "alt" / "tief").mkdir(parents=True)
        (self.d / "a.pdf").write_bytes(BINAER)
        (self.d / "gross.txt").write_text("".join(f"Zeile {i}\n" for i in range(9000)), encoding="utf-8")
        (self.d / "alt" / "x.txt").write_text("x", encoding="utf-8")
        (self.d / "alt" / "tief" / "y.pdf").write_bytes(BINAER)
        (self.d / "alt" / "lauf.log").write_text("vom VFS ausgeblendet", encoding="utf-8")
        self.vfs = VirtualFileSystemV2("s", "a")
        self.assertTrue(self.vfs.mount(str(self.d), "/project")["success"])
        self.addCleanup(lambda: self.vfs.unmount("/project", save_changes=False))
        self.session = SimpleNamespace(vfs=self.vfs)

    def sh(self, befehl, ok=True):
        r = make_vfs_shell(self.session)("x", befehl)
        self.assertEqual(ok, r["success"], (befehl, r))
        return r["stdout"] + r["stderr"]

    def test_cp_behaelt_jedes_byte(self):
        self.sh("cp /project/a.pdf /project/neu/b.pdf")
        self.sh("cp /project/a.pdf /project/neu")
        self.sh("cp /project/a.pdf /project/ganz/neu/c.pdf")
        for ziel in ("neu/b.pdf", "neu/a.pdf", "ganz/neu/c.pdf", "a.pdf"):
            self.assertEqual(BINAER, (self.d / ziel).read_bytes(), ziel)
        self.sh("cp /project/gross.txt /project/neu/gross.txt")
        self.assertEqual((self.d / "gross.txt").read_bytes(), (self.d / "neu" / "gross.txt").read_bytes(), "nichts gekuerzt")
        self.assertIn("Zeile 3\n", self.sh("cat /project/neu/gross.txt"))

    def test_cp_ueberschreibt_und_nimmt_ungespeichertes_mit(self):
        self.sh("cat /project/alt/x.txt")
        self.sh("cp /project/gross.txt /project/alt/x.txt")
        self.assertIn("Zeile 0", self.sh("cat /project/alt/x.txt"))
        self.vfs.create("/nur_im_vfs.txt", "Text")
        self.sh("cp /nur_im_vfs.txt /project/neu/t.txt")
        self.assertEqual("Text", (self.d / "neu" / "t.txt").read_text())
        self.sh("cp /project/gross.txt /gross.txt")
        self.assertEqual((self.d / "gross.txt").read_text(), self.vfs.files["/gross.txt"].content, "auch hier ungekuerzt")
        self.assertIn("binary", self.sh("cp /project/a.pdf /a.pdf", ok=False))
        self.sh("cp /project/a.pdf /project/a.pdf", ok=False)
        self.assertEqual(BINAER, (self.d / "a.pdf").read_bytes())

    def test_mv_datei(self):
        self.sh("mv /project/a.pdf /project/neu/b.pdf")
        self.assertFalse((self.d / "a.pdf").exists())
        self.assertEqual(BINAER, (self.d / "neu" / "b.pdf").read_bytes())
        self.sh("mv /project/neu/b.pdf /project/c.pdf")
        self.assertEqual(BINAER, (self.d / "c.pdf").read_bytes(), "ein zweites Mal vom neuen Ort aus")
        self.sh("rm /project/c.pdf")
        self.assertFalse((self.d / "c.pdf").exists())
        self.sh("mv /project/gross.txt /gross.txt")
        self.assertFalse((self.d / "gross.txt").exists())
        self.sh("mv /gross.txt /project/zurueck.txt")
        self.assertEqual(9000, len((self.d / "zurueck.txt").read_text().splitlines()))

    def test_mv_ordner_samt_ausgeblendetem(self):
        self.vfs.write("/project/alt/x.txt", "geaendert")
        self.sh("mv /project/alt /project/neu/alt")
        self.assertFalse((self.d / "alt").exists())
        self.assertEqual(["lauf.log", "tief", "x.txt"], sorted(p.name for p in (self.d / "neu" / "alt").iterdir()))
        self.assertEqual(BINAER, (self.d / "neu" / "alt" / "tief" / "y.pdf").read_bytes())
        self.assertEqual("geaendert", self.sh("cat /project/neu/alt/x.txt"))
        self.vfs.write("/project/neu/alt/x.txt", "wieder")
        self.assertEqual("wieder", (self.d / "neu" / "alt" / "x.txt").read_text())

    def test_mv_scheitert_ohne_schaden(self):
        (self.d / "neu" / "da.log").write_text("schon da")
        self.sh("mv /project/a.pdf /project/neu/da.log", ok=False)
        self.assertEqual("schon da", (self.d / "neu" / "da.log").read_text())
        self.sh("mv /project/a.pdf /a.pdf", ok=False)
        self.sh("mv /project/alt /project/alt/tief/alt", ok=False)
        self.assertEqual(BINAER, (self.d / "a.pdf").read_bytes())
        self.assertTrue((self.d / "alt" / "tief" / "y.pdf").exists())
        self.assertTrue(self.vfs._is_file("/project/a.pdf"))

    def test_pdf_zeigt_ihren_text_ohne_modell(self):
        (self.d / "r.pdf").write_bytes(pdf("Rechnung 4711", "Betrag 12,50"))
        self.vfs.refresh_mount("/project")
        r = asyncio.run(make_vfs_view(self.session)("/project/r.pdf"))
        self.assertTrue(r["success"], r)
        self.assertRegex(r["content"], r"(?s)Rechnung 4711.*Betrag 12,50")
        self.sh("cp /project/r.pdf /project/neu/r.pdf")
        self.assertEqual((self.d / "r.pdf").read_bytes(), (self.d / "neu" / "r.pdf").read_bytes(), "auch nach dem Ansehen")
        self.assertIn("vfs_view", self.sh("cat /project/r.pdf", ok=False))


if __name__ == "__main__":
    unittest.main()
