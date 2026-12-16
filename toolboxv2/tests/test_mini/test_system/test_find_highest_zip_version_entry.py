import os
import tempfile
import unittest

from toolboxv2 import get_app
from toolboxv2.tests.a_util import reset_app_singleton
from toolboxv2.utils.system import get_state_from_app
from toolboxv2.utils.system.state_system import find_highest_zip_version_entry


class TestFindHighestZipVersionEntry(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # get_state_from_app writes 'tbState.yaml' into the CWD (state_system.py)
        # and find_highest_zip_version_entry reads it from there: run the class in
        # its own temp CWD so the repo checkout is never written.
        cls._old_cwd = os.getcwd()
        cls._cwd = tempfile.mkdtemp(prefix="tb_state_cwd_")
        os.chdir(cls._cwd)
        # Reset singleton state to ensure we get a real App, not a mock
        reset_app_singleton()
        get_state_from_app(get_app(name="test-debug"))

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._old_cwd)

    def test_find_highest_zip_version_entry_without_target_app_version(self):
        # Test case without target app version
        get_app(name="test-debug")
        result = find_highest_zip_version_entry(name="example")
        # Add assertions to check the result
        self.assertEqual(result, {})
        # Add more specific assertions based on the expected behavior

    def test_find_highest_zip_version_entry_with_invalid_filepath(self):
        # Test case with an invalid filepath
        get_app(name="test-debug")
        result = find_highest_zip_version_entry(name="example", filepath="invalid.yaml")
        self.assertEqual(result, {})
