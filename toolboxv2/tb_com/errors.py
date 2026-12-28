"""tb_com error types (specs.md §10). Every message names cause and fix. Stdlib only."""


class ComError(Exception):
    """Base class for every tb_com error."""


class NotReachable(ComError):
    """The addressed process or node did not take the message."""


class NodeLost(ComError):
    """The node running the task is gone; the outcome is unknown (§6)."""


class ProcessLost(ComError):
    """The process running the task died (§6)."""


class NoWorker(ComError):
    """Nobody within reach offers this function (§6)."""


class TaskFailed(ComError):
    """The function raised; the message carries type and text."""


class TaskTimeout(ComError):
    """The function ran longer than its limit_s (§6)."""


class TaskCancelled(ComError):
    """The task was cancelled."""


class NotAllowed(ComError):
    """The receiving node does not grant this right (§7)."""


class InviteError(ComError):
    """Invitation unreadable, expired or already used (§7)."""


class MessageTooLarge(ComError):
    """Larger than com.max_message; use send_stream (§5)."""


class StreamBroken(ComError):
    """Stream ended early. Continue with send_stream(..., offset=e.offset) (§5)."""

    def __init__(self, message: str, offset: int = 0):
        super().__init__(message)
        self.offset = offset


class ComKeyError(ComError):
    """Node key file missing, broken or readable by others (§7)."""


class ComClosed(ComError):
    """This Com is closed."""
