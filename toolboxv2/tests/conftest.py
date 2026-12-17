"""
conftest.py for toolboxv2/tests/

Provides:
- Automatic App singleton isolation between tests
- Serial execution marker for xdist (tests that share state)
"""
import contextlib
import os
import tempfile
import pytest
import sys


# Isolation (TB_HOME je Worker, XDG/APPDATA), Schreibschutz (Regel 6.3) und TB_EMBED_LOCAL=0
# stehen in der Wurzel-conftest.py: sie gelten fuer alle Bereiche (tb_way/testen/specs.md §4, F3/F7).

# tb_logger (F34): a test that starts the App in its own temp TB_HOME also starts the
# logger thread there, which keeps writing into logs/. Deleting that folder (in the test
# body, a cleanup or tearDown) then races the thread: "Directory not empty".
# Rule, in one place: before a folder is deleted, stop a logger whose logs_dir is in it.
import shutil as _shutil  # noqa: E402
import tempfile as _tempfile  # noqa: E402

_orig_rmtree = _shutil.rmtree


def _stop_logger_inside(path):
    tbl = sys.modules.get("toolboxv2.tb_logger")
    eng = getattr(tbl, "_engine", None)
    if eng is None or not eng.alive():
        return
    try:
        root = os.path.realpath(os.fspath(path))
        logs = os.path.realpath(str(eng.s.logs_dir))
        inside = os.path.commonpath([logs, root]) == root
    except (TypeError, ValueError):
        return
    if inside:
        tbl.shutdown(timeout=1.0)


def _rmtree(path, *args, **kwargs):
    _stop_logger_inside(path)
    return _orig_rmtree(path, *args, **kwargs)


_rmtree.avoids_symlink_attacks = _orig_rmtree.avoids_symlink_attacks
_shutil.rmtree = _rmtree
if getattr(_tempfile, "_rmtree", None) is _orig_rmtree:   # TemporaryDirectory binds it at import
    _tempfile._rmtree = _rmtree



# Files that create one real App for ALL their tests in setUpClass.
# The reset fixture must not interfere with them.
PERSISTENT_APP_TEST_FILES = {
    "test_toolbox.py",
    "test_toolboxv2.py",
}


@pytest.fixture(autouse=True)
def reset_app_state_before_test(request):
    """
    Reset the App singleton before and after every test for full isolation.

    Skipped for files in PERSISTENT_APP_TEST_FILES — those manage their
    own App lifecycle via setUpClass / tearDownClass.
    """
    test_file = request.fspath.basename if hasattr(request, "fspath") else ""

    if test_file in PERSISTENT_APP_TEST_FILES:
        yield
        return

    from toolboxv2.tests.a_util import reset_app_singleton
    reset_app_singleton(force_exit=True)
    yield
    reset_app_singleton(force_exit=True)


@pytest.fixture(autouse=True)
def ensure_open_event_loop():
    """Sync tests that call asyncio.get_event_loop().run_until_complete(...) need
    an open current loop. Earlier tests may have closed or unset it."""
    import asyncio
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            loop = asyncio.get_event_loop_policy().get_event_loop()
        stale = loop.is_closed()
    except RuntimeError:
        stale = True
    if stale:
        asyncio.set_event_loop(asyncio.new_event_loop())
    yield


def pytest_configure(config):
    """Register the 'serial' marker for xdist compatibility."""
    config.addinivalue_line(
        "markers",
        "serial: mark test class to run in a single xdist worker (no distribution)",
    )

def pytest_collection_modifyitems(items):
    """
    Group all @serial-marked tests under one xdist group
    so they land on the same worker.
    """
    for item in items:
        if item.get_closest_marker("serial"):
            # xdist groups by this attribute — same string = same worker
            item._nodeid = item.nodeid  # preserve original
            if not hasattr(item, "fixturenames"):
                continue
            # Force same xdist group
            item.add_marker(pytest.mark.xdist_group("serial_tests"))
