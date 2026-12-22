"""Tests for FileHandler — thin adapter on tb_data (P9, E34).

Storage scopes, backends (local files, UserDataAPI), UserContext, the async API and the
factory functions are gone with tb_data Phase 9; their tests went with them. Each test uses
its own handler name, i.e. its own tb_data namespace in this worker's TB_HOME.
"""
import unittest
import uuid

from toolboxv2.utils.system.file_handler import FileHandler


def _unique() -> str:
    return f"fhtest-{uuid.uuid4().hex[:10]}"


class TestFileHandler(unittest.TestCase):
    def setUp(self):
        self.mod = _unique()

    def _fh(self, name='test.config', **kwargs):
        return FileHandler(name, self.mod, **kwargs)

    def test_initialization(self):
        # Test valid filename extensions
        self._fh('test.config')
        self._fh('test.data')

        # Test invalid filename extension
        with self.assertRaises(ValueError):
            self._fh('test.txt')

    def test_add_and_get_file_handler(self):
        # Create self._fh instance
        file_handler = self._fh('test.config')

        # Add items to save
        self.assertTrue(file_handler.add_to_save_file_handler('1234567890', 'test_value'))
        self.assertTrue(file_handler.add_to_save_file_handler('0987654321', 'another_value'))

        # Test invalid key length
        # self.assertFalse(file_handler.add_to_save_file_handler('short', 'value')) all length ar allowed

        # Save and reload
        file_handler.save_file_handler()
        reloaded_handler = self._fh('test.config')
        reloaded_handler.load_file_handler()

        # Retrieve and verify values
        self.assertEqual(reloaded_handler.get_file_handler('1234567890'), 'test_value')
        self.assertEqual(reloaded_handler.get_file_handler('0987654321'), 'another_value')

    def test_default_keys(self):
        # Test setting default keys
        keys = {
            'test_key1': '1234567890',
            'test_key2': '0987654321'
        }
        defaults = {
            'test_key1': 'default_value1',
            'test_key2': 'default_value2'
        }

        file_handler = self._fh('test.config', keys=keys, defaults=defaults)
        # file_handler.set_defaults_keys_file_handler(keys, defaults)

        # Verify default values
        self.assertEqual(file_handler.get_file_handler('test_key1'), 'default_value1')
        self.assertEqual(file_handler.get_file_handler('test_key2'), 'default_value2')

    def test_key_mapping(self):
        # Test key mapping functionality
        keys = {
            'short_key1': '1234567890',
            'short_key2': '0987654321'
        }
        defaults = {
            'short_key1': 'value1',
            'short_key2': 'value2'
        }

        file_handler = self._fh('test.config')
        file_handler.set_defaults_keys_file_handler(keys, defaults)

        # Add values using mapped keys
        file_handler.add_to_save_file_handler('short_key1', 'mapped_value1')
        file_handler.add_to_save_file_handler('0987654321', 'mapped_value2')

        # Verify retrieving values works with both original and mapped keys
        self.assertEqual(file_handler.get_file_handler('short_key1'), 'mapped_value1')
        self.assertEqual(file_handler.get_file_handler('0987654321'), 'mapped_value2')
        self.assertEqual(file_handler.get_file_handler('short_key2'), 'mapped_value2')
        self.assertEqual(file_handler.get_file_handler('1234567890'), 'mapped_value1')

    def test_remove_key(self):
        # Create self._fh and add some keys
        file_handler = self._fh('test.config')
        file_handler.add_to_save_file_handler('1234567890', 'test_value')
        file_handler.add_to_save_file_handler('0987654321', 'another_value')

        # Remove a key
        file_handler.remove_key_file_handler('1234567890')

        # Verify key is removed
        self.assertIsNone(file_handler.get_file_handler('1234567890'))

    def test_delete_file(self):
        # Create self._fh and add some data
        file_handler = self._fh('test.config')
        file_handler.add_to_save_file_handler('1234567890', 'test_value')
        file_handler.save_file_handler()

        # Delete the file
        file_handler.delete_file()

        # Verify the stored data is gone (P9: tb_data namespace instead of a file)
        self.assertEqual(self._fh('test.config').load_file_handler().to_dict(), {})

    def test_file_handler_error_handling(self):
        # Test various error scenarios
        file_handler = self._fh('test.config')

        # Add a complex value that might cause evaluation issues
        file_handler.add_to_save_file_handler('1234567890', {"key": "value"})
        file_handler.save_file_handler()

        # Reload and verify
        reloaded_handler = self._fh('test.config')
        reloaded_handler.load_file_handler()

        # Check retrieval of complex value
        retrieved_value = reloaded_handler.get_file_handler('1234567890')
        self.assertEqual(retrieved_value, {'key': 'value'})

    def test_multiple_file_operations(self):
        # Simulate multiple file operations
        file_handler = self._fh('test.config')

        # Add initial data
        file_handler.add_to_save_file_handler('1234567890', 'initial_value')
        file_handler.save_file_handler()

        # Reload and update
        file_handler.load_file_handler()
        file_handler.add_to_save_file_handler('1234567890', 'updated_value')
        file_handler.save_file_handler()

        # Reload and verify
        reloaded_handler = self._fh('test.config')
        reloaded_handler.load_file_handler()

        self.assertEqual(reloaded_handler.get_file_handler('1234567890'), 'updated_value')


class TestFileHandlerShortApi(unittest.TestCase):
    """Short API (get/set/load/save, context manager, dict access)."""

    def setUp(self):
        self.mod = _unique()
        self.fh = FileHandler("test.data", name=self.mod)

    def test_set_and_get(self):
        """Test basic set and get."""
        self.fh.set("key1", "value1")
        self.assertEqual(self.fh.get("key1"), "value1")

    def test_get_default(self):
        """Test get with default."""
        self.assertEqual(self.fh.get("nonexistent", "default"), "default")

    def test_save_and_load(self):
        """Test save and load persistence."""
        self.fh.set("persistent", "data")
        self.fh.save()

        # Create new handler
        fh2 = FileHandler("test.data", name=self.mod)
        fh2.load()
        self.assertEqual(fh2.get("persistent"), "data")

    def test_context_manager(self):
        """Test context manager usage."""
        with FileHandler("context.data", name=self.mod) as fh:
            fh.set("context_key", "context_value")

        # Data should be saved
        fh2 = FileHandler("context.data", name=self.mod)
        fh2.load()
        self.assertEqual(fh2.get("context_key"), "context_value")

    def test_dict_like_access(self):
        """Test dict-like access."""
        self.fh["key"] = "value"
        self.assertEqual(self.fh["key"], "value")
        self.assertIn("key", self.fh)

        del self.fh["key"]
        self.assertNotIn("key", self.fh)

    def test_update(self):
        """Test bulk update."""
        self.fh.update({"a": 1, "b": 2, "c": 3})
        self.assertEqual(self.fh.to_dict(), {"a": 1, "b": 2, "c": 3})

    def test_keys_and_items(self):
        """Test keys() and items()."""
        self.fh.update({"x": 1, "y": 2})
        self.assertEqual(set(self.fh.keys()), {"x", "y"})
        self.assertEqual(set(self.fh.items()), {("x", 1), ("y", 2)})


class TestLegacyCompatibility(unittest.TestCase):
    """Test backward compatibility with legacy FileHandler API."""

    def setUp(self):
        self.mod = _unique()

    def test_legacy_methods(self):
        """Test legacy method names work."""
        fh = FileHandler(
            "legacy.config",
            name=self.mod,
        )

        # Legacy methods
        fh.add_to_save_file_handler("key", "value")
        self.assertEqual(fh.get_file_handler("key"), "value")

        fh.save_file_handler()

        # Load in new handler
        fh2 = FileHandler(
            "legacy.config",
            name=self.mod,
        )
        fh2.load_file_handler()
        self.assertEqual(fh2.get_file_handler("key"), "value")

    def test_key_mapping(self):
        """Test legacy key mapping."""
        fh = FileHandler(
            "mapping.config",
            name=self.mod,
            keys={"short": "full_key_name"},
            defaults={"short": "default_value"},
        )

        # Access via short key
        self.assertEqual(fh.get("short"), "default_value")
        self.assertEqual(fh.get("full_key_name"), "default_value")


if __name__ == "__main__":
    unittest.main()
