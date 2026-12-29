"""Error types (specs.md §13). Every message names the fix."""


class WebError(Exception):
    """Base of all tb_web errors."""


class NotWired(WebError):
    """No ToolBox app was handed in."""


class UnknownRun(WebError):
    """No function is registered under this name."""


class WorkerLost(WebError):
    """The worker is gone and the run cannot be continued."""


class RunLost(WebError):
    """Another worker owns this run now."""


class RunTimeout(WebError):
    """The run took longer than its limit_s."""


class RunCancelled(WebError):
    """The run was cancelled."""
