"""tb_manifest error types (specs.md §8). Stdlib only."""


class ManifestError(Exception):
    """Base class for every tb_manifest error."""


class ManifestValidationError(ManifestError):
    """Manifest content does not match the schema (or strict key mode)."""


class RemoteUnavailable(ManifestError):
    """Remote manifest master could not be reached or answered with an error."""


class InstanceConflict(ManifestError):
    """A second online leader tried to register."""
