"""Manifest block `database:` (specs.md §11) -> DataSettings. No envs are read."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DataSettings:
    inline_max_kb: int = 1024
    chunk_kb: int = 4096
    tombstone_days: int = 30
    notify_poll_ms: int = 250
    busy_timeout_s: int = 30

    @property
    def inline_max(self) -> int:
        return self.inline_max_kb * 1024

    @property
    def chunk_size(self) -> int:
        return self.chunk_kb * 1024


def load(manifest=None) -> DataSettings:
    """DataSettings from the (effective) manifest, like tb_logger.settings.load (P14)."""
    from toolboxv2 import tb_manifest as tm
    db = (manifest if manifest is not None else tm.get_manifest()).database
    return DataSettings(**{k: int(getattr(db, k)) for k in DataSettings.__dataclass_fields__})
