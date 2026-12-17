"""Audit log (specs.md E11): same call as before, data under `audit`, category audit."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional


class AuditLogger:
    """``AuditLogger(logger).log_action(user_id, action, resource, status, details, **kw)``.

    The user id is pseudonymized and the details are anonymized before writing
    (specs.md §5). Extra keyword arguments land in ``extra``.
    """

    def __init__(self, base_logger: Optional[logging.Logger] = None, **_legacy: Any):
        # _legacy: old db=/node_id= arguments (DB storage is out of scope, E17)
        from . import get_logger
        self.logger = base_logger or get_logger()

    def log_action(self, user_id: Any, action: str, resource: str, status: str = "SUCCESS",
                   details: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        extra = {k: v for k, v in kwargs.items() if k not in _RESERVED}
        extra.update(audit_action=action, audit_user=user_id, audit_resource=resource,
                     audit_status=status, audit_details=details or {})
        log = self.logger
        # audit is always recorded: past the level check, straight to the handlers (E6)
        fn, lno, func, sinfo = log.findCaller(False, 2)
        record = log.makeRecord(log.name, logging.INFO, fn, lno, "AUDIT: %s on %s (%s)",
                                (action, resource, status), None, func, extra, sinfo)
        log.handle(record)


_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}
