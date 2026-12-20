"""F21 (tb_logger OODA 4): manifests written before tb_logger keep loading.

Old manifests (and every manifest saved by save_manifest before) contain
observability.slow_on_init, dashboard.flush_interval, cleanup.enabled and
cleanup.keep_levels. tb_logger specs §8 removes them; with
external_key_mode: strict an unknown key is a load error. They stay readable,
have no effect and are not written back.

Real manifest file in a temp TB_HOME, real loader. No doubles.
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

OLD = """\
external_key_mode: strict
app: {name: Old}
observability:
  slow_on_init: false
  dashboard: {enabled: true, flush_interval: 5.0}
  cleanup: {enabled: true, max_age_days: 7, keep_levels: [ERROR, WARNING], keep_audit: true}
"""


class LegacyObservabilityKeysTest(unittest.TestCase):

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="tbm_legacy_"))
        self.addCleanup(shutil.rmtree, self.home, True)
        p = mock.patch.dict(os.environ, {"TB_HOME": str(self.home)})
        p.start()
        self.addCleanup(p.stop)
        (self.home / "tb-manifest.yaml").write_text(OLD, encoding="utf-8")

    def test_strict_old_manifest_loads_and_save_drops_the_keys(self):
        from toolboxv2 import tb_manifest as tm
        m = tm.get_manifest(reload=True)
        self.assertEqual(m.observability.cleanup.max_age_days, 7)      # still applied
        tm.save_manifest(m)
        obs = yaml.safe_load((self.home / "tb-manifest.yaml").read_text(encoding="utf-8"))["observability"]
        self.assertNotIn("slow_on_init", obs)
        self.assertNotIn("flush_interval", obs["dashboard"])
        self.assertNotIn("enabled", obs["cleanup"])
        self.assertNotIn("keep_levels", obs["cleanup"])
        self.assertEqual(obs["cleanup"]["max_age_days"], 7)
        tm.get_manifest(reload=True)                                    # saved file loads


if __name__ == "__main__":
    unittest.main()
