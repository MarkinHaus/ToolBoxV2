"""Reads and clicks the tray menu on macOS through its accessibility interface, like a person with VoiceOver."""
import subprocess
import time


def script(text):
    p = subprocess.run(["osascript", "-e", text], capture_output=True, text=True, timeout=60)
    if p.returncode:
        raise AssertionError(f"{p.stderr.strip()}\n{text}")
    return p.stdout.strip()


def _in(pid, what):
    return script(f'tell application "System Events" to tell (first process whose unix id is {pid})\n{what}\nend tell')


def bar(pid):
    """The menu bar that holds the icon: an accessory program has no other."""
    n = int(_in(pid, "count menu bars"))
    assert n, "no icon in the menu bar"
    return f"menu bar item 1 of menu bar {n}"


def read(pid):
    """Labels of the first level."""
    text = _in(pid, f'set AppleScript\'s text item delimiters to linefeed\n'
                    f'(name of menu items of menu 1 of {bar(pid)}) as text')
    return ["" if x == "missing value" else x for x in text.splitlines()]


def click(pid, *way):
    """click(pid, "Prozesse", "ruhe", "Stoppen"): a part stands in the label."""
    place = bar(pid)
    for part in way:
        place = f'(first menu item of menu 1 of {place} whose name contains "{part}")'
    for wait in (0, 1, 2, 4):
        time.sleep(wait)
        try:
            return _in(pid, f"click {place}")
        except AssertionError as e:
            print(f"click {way}, waited {wait} s: {str(e).splitlines()[0]}\n{tree(pid)}", flush=True)
    subprocess.Popen(["osascript", "-e", f'tell application "System Events" to tell (first process whose unix id is {pid}) '
                                         f"to click {bar(pid)}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    print(f"opened first:\n{tree(pid)}", flush=True)
    _in(pid, f"click {place}")


def tree(pid):
    """Everything the interface shows of the menu, one line for each entry."""
    try:
        return _in(pid, f"set AppleScript's text item delimiters to linefeed\n"
                        f"set all to {{}}\nrepeat with x in (entire contents of {bar(pid)})\n"
                        f'set end of all to (role of x) & " " & (name of x as text)\nend repeat\nall as text')
    except AssertionError as e:
        return f"no tree: {str(e).splitlines()[0]}"


def in_the_dock(pid):
    return _in(pid, "background only") != "true" and _in(pid, "visible") == "true" and int(_in(pid, "count menu bars")) > 1


def windows(pid):
    return _in(pid, "name of windows").split(", ")
