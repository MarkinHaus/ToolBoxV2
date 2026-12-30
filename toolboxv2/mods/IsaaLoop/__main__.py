import os
import sys

from .cli import main

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")            # a Windows console may lack …
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                      # threads of isaa would keep the process open
