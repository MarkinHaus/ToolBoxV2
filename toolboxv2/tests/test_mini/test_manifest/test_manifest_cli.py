"""Tests for manifest CLI commands.

Real files: TB_HOME points at a temp dir (tb_manifest.paths); no loader mocks.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys


def _home(tmpdir):
    return patch.dict(os.environ, {"TB_HOME": str(tmpdir)})

import pytest


class TestManifestCLI:
    """Tests for manifest CLI commands."""

    def test_create_parser(self):
        """Test parser creation."""
        from toolboxv2.utils.clis.manifest_cli import create_parser

        parser = create_parser()

        # Test that subcommands exist
        args = parser.parse_args(["show"])
        assert args.command == "show"

        args = parser.parse_args(["validate"])
        assert args.command == "validate"

        args = parser.parse_args(["apply", "--dry-run"])
        assert args.command == "apply"
        assert args.dry_run is True

        args = parser.parse_args(["init", "--env", "production"])
        assert args.command == "init"
        assert args.env == "production"

    def test_cmd_show_no_manifest(self):
        """Test show command when no manifest exists."""
        from toolboxv2.utils.clis.manifest_cli import cmd_show
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            args = MagicMock()
            args.json = False
            args.section = None

            result = cmd_show(args)
            assert result == 1  # Should fail
            assert not (Path(tmpdir) / "tb-manifest.yaml").exists()  # show never creates

    def test_cmd_show_with_manifest(self):
        """Test show command with existing manifest."""
        from toolboxv2.utils.clis.manifest_cli import cmd_show
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            manifest_content = """
manifest_version: "1.0"
app:
  name: TestApp
"""
            manifest_path = Path(tmpdir) / "tb-manifest.yaml"
            manifest_path.write_text(manifest_content, encoding="utf-8")

            args = MagicMock()
            args.json = False
            args.section = None

            result = cmd_show(args)
            assert result == 0

    def test_cmd_validate_valid_manifest(self):
        """Test validate command with valid manifest."""
        from toolboxv2.utils.clis.manifest_cli import cmd_validate
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            manifest_content = """
manifest_version: "1.0"
app:
  name: TestApp
  environment: development
"""
            manifest_path = Path(tmpdir) / "tb-manifest.yaml"
            manifest_path.write_text(manifest_content, encoding="utf-8")

            args = MagicMock()
            args.strict = False

            result = cmd_validate(args)
            assert result == 0

    def test_cmd_init_creates_manifest(self):
        """Test init command creates manifest (strict, specs E6)."""
        from toolboxv2 import tb_manifest as tm
        from toolboxv2.utils.clis.manifest_cli import cmd_init
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            args = MagicMock()
            args.force = False
            args.env = "development"

            result = cmd_init(args)
            assert result == 0
            assert (Path(tmpdir) / "tb-manifest.yaml").exists()
            assert tm.get_manifest(reload=True).external_key_mode.value == "strict"

    def test_cmd_init_refuses_overwrite(self):
        """Test init command refuses to overwrite without --force."""
        from toolboxv2.utils.clis.manifest_cli import cmd_init
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            # Create existing manifest
            manifest_path = Path(tmpdir) / "tb-manifest.yaml"
            manifest_path.write_text("existing: content", encoding="utf-8")

            args = MagicMock()
            args.force = False
            args.env = "development"

            result = cmd_init(args)
            assert result == 1  # Should fail
            assert manifest_path.read_text(encoding="utf-8") == "existing: content"

    def test_cmd_apply_dry_run(self):
        """Test apply command in dry run mode."""
        from toolboxv2.utils.clis.manifest_cli import cmd_apply
        with tempfile.TemporaryDirectory() as tmpdir, _home(tmpdir):
            manifest_content = """
manifest_version: "1.0"
app:
  name: TestApp
"""
            manifest_path = Path(tmpdir) / "tb-manifest.yaml"
            manifest_path.write_text(manifest_content, encoding="utf-8")

            args = MagicMock()
            args.dry_run = True
            args.force = False
            args.env = False

            result = cmd_apply(args)
            assert result == 0

            # No files should be created in dry run
            assert not (Path(tmpdir) / "config.yaml").exists()
            assert not (Path(tmpdir) / ".info" / "services.json").exists()

    def test_cli_manifest_main_no_command(self):
        """Test main entry point with no command shows help."""
        from toolboxv2.utils.clis.manifest_cli import cli_manifest_main

        with patch.object(sys, 'argv', ['manifest']):
            result = cli_manifest_main()
            assert result == 0  # Help shown, no error

