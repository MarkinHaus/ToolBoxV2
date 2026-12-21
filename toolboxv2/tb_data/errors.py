"""tb_data error types (specs.md §10). Every message names cause and fix. Stdlib only."""


class DataError(Exception):
    """Base class for every tb_data error."""


class DeviceKeyError(DataError):
    """Device key file missing, broken or not unlockable (§6)."""


class IntegrityError(DataError):
    """Stored value or package entry failed authentication (§5)."""


class PackageError(DataError):
    """Export package unreadable or wrong package key (§9)."""


class SinceTooOld(DataError):
    """`since` lies before the tombstone horizon: a full export is needed (E27)."""


class StoreBusy(DataError):
    """Write lock not acquired within database.busy_timeout_s (§4)."""
