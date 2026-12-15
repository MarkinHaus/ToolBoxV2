import unittest, tempfile, sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, r"C:\Users\Markin\Workspace\ISAABOX\Toolboxv2")

from toolboxv2.utils.workers.fast import endpoint


class TestDistDirManifestBase(unittest.TestCase):
    def test_dist_dir_uses_manifest_in_tb_home(self):
        # R8b: Manifest liegt in TB_HOME (nicht tb_root_dir);
        # absoluter dist_dir aus dem Manifest gewinnt.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()  # K-OS-03: realpath-Form benutzen (macOS /var, Windows 8.3)
            dist = tmp / "from-manifest"
            dist.mkdir()
            mbase = tmp / "manifest-home"
            mbase.mkdir()
            want = str(dist).replace("\\", "/")
            (mbase / "tb-manifest.yaml").write_text(
                "paths:\n  dist_dir: " + want + "\n", encoding="utf-8")
            with mock.patch.dict("os.environ", {"TB_HOME": str(mbase)}):
                got = endpoint.dist_dir()
            self.assertEqual(dist, got)

    def test_dist_dir_relative_manifest_value_resolved_against_tb_home(self):
        # tb_manifest specs §2: relativer dist_dir gilt relativ zu TB_HOME,
        # nicht zu tb_root_dir; Kandidat muss existieren, sonst Fallback.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()  # K-OS-03: realpath-Form benutzen (macOS /var, Windows 8.3)
            fake_root = tmp / "fake-root"
            (fake_root / "rel-dist").mkdir(parents=True)   # Gegenprobe: darf NICHT gewinnen
            mbase = tmp / "manifest-home"
            rel = mbase / "rel-dist"
            rel.mkdir(parents=True)
            (mbase / "tb-manifest.yaml").write_text(
                "paths:\n  dist_dir: rel-dist\n", encoding="utf-8")
            with mock.patch.dict("os.environ", {"TB_HOME": str(mbase)}), \
                 mock.patch("toolboxv2.tb_root_dir", fake_root):
                got = endpoint.dist_dir()
            self.assertEqual(rel, got)

    def test_dist_dir_fallback_without_manifest(self):
        # kein Manifest -> Fallback <tb_root_dir>/dist bleibt unberuehrt
        with tempfile.TemporaryDirectory() as tmp:
            mbase = Path(tmp) / "manifest-home"
            with mock.patch.dict("os.environ", {"TB_HOME": str(mbase)}):
                got = endpoint.dist_dir()
            from toolboxv2 import tb_root_dir
            self.assertEqual(Path(str(tb_root_dir)) / "dist", got)


if __name__ == "__main__":
    unittest.main()
