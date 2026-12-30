"""Statische Invarianten für simple-core/src-tauri/src/lib.rs.

Was die App mit dem Tray wirklich tut, prüft tb_core/tray/tests/test_real_app.py mit der gebauten App.
"""
from __future__ import annotations


def _index(src: str, needle: str) -> int:
    pos = src.find(needle)
    assert pos != -1, f"nicht gefunden: {needle!r}"
    return pos


def test_close_stoppt_worker_nur_beim_hauptfenster(rust_lib_source):
    src = rust_lib_source
    handler = src[_index(src, ".on_window_event(") :]
    handler = handler[: handler.find(".run(tauri::generate_context")]
    assert 'window.label() != "main"' in handler, "HUD-Close darf den Worker nicht killen"


def test_tray_urls_kommen_aus_dem_endpoint_helper(rust_lib_source):
    """Rust und Python müssen dieselbe Quelle nutzen (local_ui.json), keinen Hardcode."""
    src = rust_lib_source
    assert "worker_manager::local_ui_url()" in src
    assert '"http://127.0.0.1:5000/tray/state"' not in src
    assert '"http://127.0.0.1:5000"' not in src
