"""Reads and clicks the tray menu on macOS through its accessibility interface, like a person with VoiceOver."""
import subprocess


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
    """click(pid, "Prozesse", "ruhe", "Stoppen"): a part stands in the label. Not the grey head, "0 Prozesse laufen"."""
    place = bar(pid)
    for part in way:
        place = f'(first menu item of menu 1 of {place} whose enabled is true and name contains "{part}")'
    _in(pid, f"click {place}")


def in_the_dock(pid):
    return _in(pid, "background only") != "true" and _in(pid, "visible") == "true" and int(_in(pid, "count menu bars")) > 1


def windows(pid):
    return _in(pid, "name of windows").split(", ")


MESSAGES = """
set out to ""
tell application "System Events" to tell process "NotificationCenter"
  repeat with w in windows
    repeat with e in (entire contents of w)
      try
        set out to out & (value of e as text) & linefeed
      end try
      try
        set out to out & (description of e as text) & linefeed
      end try
    end repeat
  end repeat
end tell
return out
"""


def messages():
    """What stands in the messages on the screen, read like VoiceOver does."""
    try:
        return script(MESSAGES)
    except AssertionError as e:                 # one closes while it is being read
        return str(e)


def shown(text):
    return text in messages()
