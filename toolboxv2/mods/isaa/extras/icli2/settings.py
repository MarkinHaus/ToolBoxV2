"""settings.json of icli2. Shared with the isaa UI so both use one set of voice settings."""
from __future__ import annotations

import json
from pathlib import Path


class SettingsMixin:
    def _state_dir(self) -> Path:
        return Path(self.app.appdata) / "icli2"

    def _settings_file(self) -> Path:
        return self._state_dir() / "settings.json"

    def _load_settings(self) -> None:
        try:
            data = json.loads(self._settings_file().read_text(encoding="utf-8"))
        except Exception:
            data = {}                                   # keine Datei / kaputt: Standardwerte
        self.max_iterations = int(data.get("max_iterations", getattr(self, "max_iterations", 5)))
        self._settings = data

    def save_setting(self, key: str, value) -> None:
        """Schluessel in settings.json mergen (atomar via tmp+replace)."""
        import os as _os
        path = self._settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        data[key] = value
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        _os.replace(tmp, path)
        if not isinstance(getattr(self, "_settings", None), dict):
            self._settings = {}
        self._settings[key] = value

    def get_voice_devices(self) -> tuple:
        """Gespeicherte Geraete (in, out) oder (None, None)."""
        cfg = getattr(self, "_settings", None) or {}
        return cfg.get("voice_input_device"), cfg.get("voice_output_device")

    def get_tts_config(self) -> tuple:
        """(tts_provider, tts_voice), Defaults wie alte icli (groq_tts/autumn)."""
        cfg = getattr(self, "_settings", None) or {}
        return cfg.get("tts_provider", "groq_tts"), cfg.get("tts_voice", "autumn")
