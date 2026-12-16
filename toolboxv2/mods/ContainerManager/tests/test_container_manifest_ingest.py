"""tb_logger E14: a container sends its logs to the O2 the ContainerManager picked.

source docker   -> ingest.endpoint http://<container>:5080, host allowed without TLS
source host     -> http://host.docker.internal:5080, host allowed without TLS
source external -> endpoint as given, nothing allowed without TLS
source none     -> no sending (empty endpoint)
The ingest token stays ${VAR} in the manifest and its value goes to the container .env.

Real host manifest in a temp TB_HOME, real files. No doubles.
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from dotenv import dotenv_values

from toolboxv2 import tb_manifest as tm
from toolboxv2.mods.ContainerManager import (translate_manifest_for_container,
                                             write_container_manifest)

TOKEN = "o2oi_" + "c0nta1ner" * 3 + "wxyz"
HOST_MANIFEST = """\
app: {name: Host}
observability:
  ingest:
    endpoint: "${OPENOBSERVE_ENDPOINT:}"
    token: "${OPENOBSERVE_INGEST_TOKEN:}"
"""


class ContainerIngestTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbcm_ing_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.host = self.tmp / "host"
        self.host.mkdir()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("OPENOBSERVE_") and k != "TB_HOME"}
        env.update(TB_HOME=str(self.host), OPENOBSERVE_INGEST_TOKEN=TOKEN)
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        tm.manifest_file().write_text(HOST_MANIFEST, encoding="utf-8")

    def ingest(self, override, name="c1"):
        m = translate_manifest_for_container(tm.get_manifest(reload=True),
                                             {"openobserve": override}, name)
        path = write_container_manifest(m, name, base_dir=self.tmp / "base")
        return yaml.safe_load(path.read_text(encoding="utf-8"))["observability"]["ingest"], path

    def test_docker_source_container_network_allowed(self):
        ing, path = self.ingest({"source": "docker", "container_name": "o2"})
        self.assertEqual(ing["endpoint"], "http://o2:5080")
        self.assertEqual(ing["allow_http_hosts"], ["o2"])
        self.assertEqual(ing["token"], "${OPENOBSERVE_INGEST_TOKEN:}")
        self.assertEqual(dotenv_values(path.parent / ".env").get("OPENOBSERVE_INGEST_TOKEN"), TOKEN)

    def test_host_source(self):
        ing, _ = self.ingest({"source": "host"})
        self.assertEqual(ing["endpoint"], "http://host.docker.internal:5080")
        self.assertEqual(ing["allow_http_hosts"], ["host.docker.internal"])

    def test_external_source_no_http_exception(self):
        ing, _ = self.ingest({"source": "external", "endpoint": "https://o2.example.org"})
        self.assertEqual(ing["endpoint"], "https://o2.example.org")
        self.assertEqual(ing["allow_http_hosts"], [])

    def test_none_source_sends_nothing(self):
        os.environ["OPENOBSERVE_ENDPOINT"] = "https://o2.example.org"
        ing, _ = self.ingest({"source": "none"})
        self.assertEqual(ing["endpoint"], "")
        self.assertEqual(ing["allow_http_hosts"], [])


if __name__ == "__main__":
    unittest.main()
