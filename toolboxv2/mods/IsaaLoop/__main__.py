import os
import sys

from .cli import run

if __name__ == "__main__":
    code = run()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                      # threads of isaa would keep the process open
