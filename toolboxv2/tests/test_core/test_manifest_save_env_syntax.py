"""save_manifest keeps the ${VAR} syntax (tb_manifest specs.md P9).

Leak found while preparing tb_logger: get_manifest() resolves ${VAR}; the old
save_manifest() wrote those resolved values, so e.g. OPENOBSERVE_PASSWORD from
the .env ended up in clear text in tb-manifest.yaml.

Rule (owner, 2026-12-15): a value that still equals what its ${VAR} template
resolves to is written back as the template. A value the caller set itself is
written as it is.

Real files in a temp TB_HOME, real loader, no doubles (Regel 1, 6).
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from toolboxv2 import tb_manifest as tm

SECRET = "s3cr3t-Pw-#1"
MANIFEST = """\
app:
  name: "${TBS_APP_NAME:fallback}"
mods:
  installed: {CloudM: "*"}
  init_modules: ["${TBS_MOD:CloudM}"]
observability:
  dashboard:
    password: "${TBS_O2_PASSWORD:}"
"""


class SaveEnvSyntaxCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbsave_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("TBS_", "OPENOBSERVE_")) and k != "TB_HOME"}
        env.update(TB_HOME=str(self.home), TBS_O2_PASSWORD=SECRET,
                   TBS_APP_NAME="FromEnv", OPENOBSERVE_PASSWORD="schema-default-secret")
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        tm.manifest_file().write_text(MANIFEST, encoding="utf-8")

    def text(self) -> str:
        return tm.manifest_file().read_text(encoding="utf-8")

    def raw(self) -> dict:
        return yaml.safe_load(self.text())


class TemplateKeptTest(SaveEnvSyntaxCase):

    def test_secret_from_env_is_not_written(self):
        m = tm.get_manifest(reload=True)
        self.assertEqual(m.observability.dashboard.password, SECRET)  # resolved in memory
        m.app.environment = "production"                                # unrelated change
        tm.save_manifest(m)
        self.assertNotIn(SECRET, self.text())
        self.assertEqual(self.raw()["observability"]["dashboard"]["password"],
                         "${TBS_O2_PASSWORD:}")

    def test_reload_after_save_resolves_again(self):
        tm.save_manifest(tm.get_manifest(reload=True))
        self.assertEqual(tm.get_manifest(reload=True).observability.dashboard.password, SECRET)

    def test_unchanged_string_and_list_keep_template(self):
        tm.save_manifest(tm.get_manifest(reload=True))
        raw = self.raw()
        self.assertEqual(raw["app"]["name"], "${TBS_APP_NAME:fallback}")
        self.assertEqual(raw["mods"]["init_modules"], ["${TBS_MOD:CloudM}"])

    def test_schema_default_template_is_kept(self):
        # dashboard.user is not in the file; its schema default is ${OPENOBSERVE_USER:...}
        # and dashboard.password of a fresh section would be ${OPENOBSERVE_PASSWORD:}.
        tm.manifest_file().write_text("app: {name: X}\n", encoding="utf-8")
        tm.save_manifest(tm.get_manifest(reload=True))
        self.assertNotIn("schema-default-secret", self.text())
        dash = self.raw()["observability"]["dashboard"]
        self.assertEqual(dash["password"], "${OPENOBSERVE_PASSWORD:}")
        self.assertTrue(dash["user"].startswith("${OPENOBSERVE_USER"), dash["user"])


class OwnValueWrittenTest(SaveEnvSyntaxCase):

    def test_value_set_by_caller_is_written_directly(self):
        m = tm.get_manifest(reload=True)
        m.app.name = "SetByUser"
        m.observability.dashboard.password = "typed-in"
        tm.save_manifest(m)
        raw = self.raw()
        self.assertEqual(raw["app"]["name"], "SetByUser")
        self.assertEqual(raw["observability"]["dashboard"]["password"], "typed-in")
        # untouched neighbour keeps its template
        self.assertEqual(raw["mods"]["init_modules"], ["${TBS_MOD:CloudM}"])


class ExplicitTargetTest(SaveEnvSyntaxCase):

    def test_path_and_template_from(self):
        target = self.tmp / "other" / "tb-manifest.yaml"
        target.parent.mkdir()
        m = tm.get_manifest(reload=True)
        m.app.instance_id = "copy-1"
        written = tm.save_manifest(m, path=target, template_from=tm.manifest_file())
        self.assertEqual(written, target)
        text = target.read_text(encoding="utf-8")
        self.assertNotIn(SECRET, text)
        raw = yaml.safe_load(text)
        self.assertEqual(raw["observability"]["dashboard"]["password"], "${TBS_O2_PASSWORD:}")
        self.assertEqual(raw["app"]["instance_id"], "copy-1")
        # the source manifest is untouched
        self.assertEqual(self.text(), MANIFEST)


class BrokenTemplateTest(SaveEnvSyntaxCase):

    def test_explicit_overwrite_of_broken_file_works_and_is_loud(self):
        # `tb manifest init` / dashboard "Overwrite? y" replace a broken file.
        import contextlib
        import io
        tm.manifest_file().write_text("app: [unclosed\n", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            tm.save_manifest(tm.TBManifest(app={"name": "Fresh"}))
        self.assertIn("unreadable", err.getvalue())
        raw = self.raw()
        self.assertEqual(raw["app"]["name"], "Fresh")
        self.assertEqual(raw["observability"]["dashboard"]["password"],
                         "${OPENOBSERVE_PASSWORD:}")


class AppendEnvQuoteTest(SaveEnvSyntaxCase):
    """P10: values that dotenv cannot hold literally are refused before writing."""

    def test_single_quote_is_refused_and_nothing_written(self):
        from toolboxv2.tb_manifest.converter import append_env_vars
        env_path = self.tmp / "x.env"
        with self.assertRaises(tm.ManifestError):
            append_env_vars(env_path, {"A": "ok", "B": "it's"}, "# t")
        self.assertFalse(env_path.exists())


if __name__ == "__main__":
    unittest.main()
