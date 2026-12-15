"""
The logger of the RW and CATE code (name "homogeneity"). It replaced their print calls and, by default, still
prints the same lines to the standard output as it is at that moment (so contextlib.redirect_stdout silences it,
as it silenced print). A caller can change that, before or after importing RW / ATE_update:

    import logging
    logging.getLogger("homogeneity").setLevel(logging.WARNING)   # keep only warnings (e.g. the first CATE skip)
    logging.getLogger("homogeneity").disabled = True              # nothing at all

or attach its own handlers before the import (then no default handler is added).
"""
import logging
import sys

NAME = "homogeneity"


class _CurrentStdout(logging.StreamHandler):
    """A handler that writes to sys.stdout as it is when a message is logged (print's behavior)."""

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):  # StreamHandler sets it in __init__; the current sys.stdout is always used
        pass


def get_logger():
    log = logging.getLogger(NAME)
    if not log.handlers:
        handler = _CurrentStdout()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.propagate = False
    if log.level == logging.NOTSET:  # a level the caller set before the import is kept
        log.setLevel(logging.INFO)
    return log
