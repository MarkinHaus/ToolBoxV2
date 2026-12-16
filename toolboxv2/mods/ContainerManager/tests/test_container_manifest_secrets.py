"""F15: write_container_manifest() must not put secrets into the manifest file.

Before: the translated (resolved) manifest was dumped as YAML, so values from
the host .env (e.g. the OpenObserve password) were written in clear text to
.data/container-configs/<name>/tb-manifest.yaml.

Now (owner, 2026-12-15): the manifest keeps the ${VAR} syntax (save_manifest
with the host manifest as template) and the values of the referenced vars go
into a .env next to it (created 0600 or appended, never overwritten).

Real host manifest in a temp TB_HOME, real files, real dotenv parser
(the same one toolboxv2/__init__.py uses at process start). No doubles.
"""
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from dotenv import dotenv_values

from toolboxv2 import tb_manifest as tm
from toolboxv2.mods.ContainerManager import (translate_manifest_for_container,
                                             write_container_manifest)

SECRET = "pa ss#$X-1"          # space, '#' and '$' must survive the .env round trip
HOST_MANIFEST = """\
app: {name: Host}
observability:
  dashboard:
    password: "${TBC_O2_PW:}"
"""


class ContainerManifestSecretsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbcm_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.host = self.tmp / "host"
        self.host.mkdir()
        self.base = self.tmp / "base"
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("TBC_", "OPENOBSERVE_")) and k != "TB_HOME"}
        env.update(TB_HOME=str(self.host), TBC_O2_PW=SECRET)
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        tm.manifest_file().write_text(HOST_MANIFEST, encoding="utf-8")

    def write(self, name="c1"):
        m = translate_manifest_for_container(
            tm.get_manifest(reload=True),
            {"openobserve": {"source": "docker", "container_name": "o2"}}, name)
        return write_container_manifest(m, name, base_dir=self.base)

    def test_manifest_file_holds_no_secret(self):
        path = self.write()
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(SECRET, text)
        dash = yaml.safe_load(text)["observability"]["dashboard"]
        self.assertEqual(dash["password"], "${TBC_O2_PW:}")
        # values the translation changed are written directly
        self.assertEqual(dash["endpoint"], "http://o2:5080")
        self.assertEqual(yaml.safe_load(text)["app"]["instance_id"], "tbv2_c1")

    def test_env_next_to_manifest_holds_the_values(self):
        path = self.write()
        env_path = path.parent / ".env"
        self.assertTrue(env_path.is_file())
        self.assertEqual(stat.S_IMODE(env_path.stat().st_mode), 0o600)
        self.assertEqual(dotenv_values(env_path).get("TBC_O2_PW"), SECRET)

    def test_container_side_resolves_from_its_env(self):
        path = self.write()
        values = dotenv_values(path.parent / ".env")
        container_env = {k: v for k, v in os.environ.items() if k != "TBC_O2_PW"}
        container_env.update(values, TB_HOME=str(path.parent))
        with mock.patch.dict(os.environ, container_env, clear=True):
            m = tm.get_manifest(reload=True)
        self.assertEqual(m.observability.dashboard.password, SECRET)

    def test_existing_env_is_appended_not_overwritten(self):
        cfg = self.base / ".data" / "container-configs" / "c1"
        cfg.mkdir(parents=True)
        (cfg / ".env").write_text("KEEP_ME=1\nTBC_O2_PW=kept-old\n", encoding="utf-8")
        os.environ["TBC_OTHER"] = "x"
        tm.manifest_file().write_text(
            HOST_MANIFEST + "    user: \"${TBC_OTHER:}\"\n", encoding="utf-8")
        self.write()
        values = dotenv_values(cfg / ".env")
        self.assertEqual(values["KEEP_ME"], "1")
        self.assertEqual(values["TBC_O2_PW"], "kept-old")
        self.assertEqual(values["TBC_OTHER"], "x")


if __name__ == "__main__":
    unittest.main()
