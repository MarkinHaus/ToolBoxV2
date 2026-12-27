class Problem(Exception):
    """An error with an HTTP status and one sentence for people."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
