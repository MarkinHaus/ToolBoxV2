"""A process that shares the terminal of the person, also on Windows."""
import subprocess


class TerminalPopen(subprocess.Popen):
    """toolboxv2/__init__.py hides every process on Windows: it gets a console nobody sees, and no key reaches it.
    Whoever hands over the terminal needs this class instead."""
    shares_terminal = True
