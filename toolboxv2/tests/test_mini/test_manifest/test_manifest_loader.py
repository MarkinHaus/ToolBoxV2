"""
Tests for toolboxv2.tb_manifest.loader
=======================================

Migrated from the ManifestLoader tests: the manifest location is TB_HOME,
each test points TB_HOME at its temp dir.
"""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from unittest import mock

from toolboxv2 import tb_manifest as tm
from toolboxv2.tb_manifest.loader import (
    resolve_env_vars,
    ENV_VAR_PATTERN,
)
from toolboxv2.tb_manifest.schema import TBManifest


def _home(tmpdir):
    return mock.patch.dict(os.environ, {"TB_HOME": str(tmpdir)})


class TestResolveEnvVars:
    """Tests for environment variable resolution."""

    def test_simple_env_var(self, monkeypatch):
        """Test simple environment variable resolution."""
        monkeypatch.setenv("TEST_VAR", "test_value")
        result = resolve_env_vars("${TEST_VAR}")
        assert result == "test_value"

    def test_env_var_with_default(self):
        """Test environment variable with default value."""
        # Ensure var doesn't exist
        os.environ.pop("NONEXISTENT_VAR", None)
        result = resolve_env_vars("${NONEXISTENT_VAR:default_value}")
        assert result == "default_value"

    def test_env_var_override_default(self, monkeypatch):
        """Test that env var overrides default."""
        monkeypatch.setenv("MY_VAR", "from_env")
        result = resolve_env_vars("${MY_VAR:default}")
        assert result == "from_env"

    def test_nested_dict_resolution(self, monkeypatch):
        """Test resolution in nested dictionaries."""
        monkeypatch.setenv("DB_HOST", "localhost")
        data = {
            "database": {
                "host": "${DB_HOST:127.0.0.1}",
                "port": 5432,
            }
        }
        result = resolve_env_vars(data)
        assert result["database"]["host"] == "localhost"
        assert result["database"]["port"] == 5432

    def test_list_resolution(self, monkeypatch):
        """Test resolution in lists."""
        monkeypatch.setenv("ITEM1", "value1")
        data = ["${ITEM1}", "${ITEM2:default2}"]
        result = resolve_env_vars(data)
        assert result == ["value1", "default2"]


class TestManifestLoader:
    """Tests for the tb_manifest load/save/validate API."""

    def test_exists_false_when_no_file(self):
        """No manifest file in a fresh TB_HOME."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            assert tm.manifest_file().exists() is False

    def test_create_default_manifest(self):
        """get_manifest() creates the default manifest file."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            manifest = tm.get_manifest(reload=True)

            assert manifest.manifest_version == "1.0.0"
            assert manifest.app.name == "ToolBoxV2"
            assert tm.manifest_file().exists() is True

    def test_load_manifest(self):
        """Test loading manifest from file."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            # Create a manifest file
            manifest_path = Path(tmpdir) / "tb-manifest.yaml"
            manifest_data = {
                "manifest_version": "1.0.0",
                "app": {
                    "name": "TestApp",
                    "environment": "production",
                },
                "database": {
                    "inline_max_kb": 2048,
                },
            }
            with open(manifest_path, "w") as f:
                yaml.dump(manifest_data, f)

            manifest = tm.get_manifest(reload=True)

            assert manifest.app.name == "TestApp"
            assert manifest.database.inline_max_kb == 2048

    def test_open_old_key_is_named_once_with_the_fix(self):
        """P9: database.mode is gone from the schema; an open manifest that still has it
        gets one warning naming `tb data migrate --manifest`, not a second 'unknown key'."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            (Path(tmpdir) / "tb-manifest.yaml").write_text(
                "manifest_version: '1.0.0'\nexternal_key_mode: open\ndatabase: {mode: CB}\n",
                encoding="utf-8")
            ok, msgs = tm.validate(tm.get_manifest(reload=True))
        hits = [m for m in msgs if "database.mode" in m]
        assert len(hits) == 1, msgs
        assert "tb data migrate --manifest" in hits[0]

    def test_load_broken_yaml_raises(self):
        """Was: missing file raises. Now a missing file gets a default (specs §5);
        a broken file must raise loudly and stay untouched (P7)."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            tm.manifest_file().write_text("app: [unclosed\n", encoding="utf-8")
            with pytest.raises(tm.ManifestError):
                tm.get_manifest(reload=True)
            assert tm.manifest_file().read_text(encoding="utf-8") == "app: [unclosed\n"

    def test_save_manifest(self):
        """Test saving manifest to file."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            manifest = TBManifest(
                app={"name": "SavedApp"}
            )

            path = tm.save_manifest(manifest)

            assert path.exists()
            with open(path, encoding="utf-8") as f:
                content = f.read()
                assert "SavedApp" in content

    def test_validate_valid_manifest(self):
        """Test validation of valid manifest."""
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            is_valid, errors = tm.validate(tm.get_manifest(reload=True))
            assert is_valid is True
            assert errors == []

    def test_validate_missing_dependency(self):
        """Test validation catches missing dependencies."""
        manifest = TBManifest(
            mods={
                "installed": {"ModA": "^1.0.0"},
                "dependencies": {"ModA": ["ModB>=1.0.0"]},  # ModB not installed
            }
        )
        is_valid, errors = tm.validate(manifest)
        assert is_valid is False
        assert any("ModB" in e for e in errors)

    def test_validate_duplicate_ports(self):
        """Test validation catches duplicate ports."""
        manifest = TBManifest(
            workers={
                "http": [
                    {"name": "http1", "port": 8000},
                    {"name": "http2", "port": 8000},  # Duplicate!
                ]
            }
        )
        is_valid, errors = tm.validate(manifest)
        assert is_valid is False
        assert any("Duplicate port" in e for e in errors)
