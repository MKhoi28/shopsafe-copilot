class LLMError(Exception):
    def __init__(self, kind: str, message: str = "", retry_after: float | None = None):
        super().__init__(f"{kind}: {message}")
        self.kind = kind                      # timeout | network | rate_limit | server | auth | bad_request | bad_output
        self.retry_after = retry_after
