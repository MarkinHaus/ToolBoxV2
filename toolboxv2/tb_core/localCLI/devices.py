"""Other ToolBoxes, reached through the `ssh` of the system. Stored: name, address, port, path of `tb`. Never a key."""
import re
import shlex
from ..cliAdapter import ToolError
from ..lang import T

FIELDS = ("name", "target", "port", "tb")
_BAD = re.compile(r"[\s\x00-\x1f\x7f]")


def _ns():
    from toolboxv2.tb_data import open_store
    from toolboxv2.tb_data.cli import default_app_id
    return open_store(default_app_id()).namespace("localcli")


def all():
    return _ns().get_json("devices") or []


def find(name):
    """The saved device or one that ssh knows by this name; None without one."""
    from . import ssh_names
    rows = all()
    return next((d for d in rows if d["name"] == name), None) or next(
        (d for d in ssh_names.found(rows) if name in (d["name"], d["target"])), None)


def address(d):
    """To read: port 22 is not named, `ssh` decides then."""
    return d.get("shown") or d["target"] + ("" if d["port"] == 22 else f":{d['port']}")


def check(name, target, port=22, tb="tb"):
    if not re.fullmatch(r"[a-z0-9_][a-z0-9_-]*", str(name)):
        raise ValueError(T("Name: nur Kleinbuchstaben, Ziffern, - und _, nicht mit - am Anfang"))
    user, at, host = str(target).rpartition("@")
    if not host or at and not user or host.startswith("-") or user.startswith("-") or _BAD.search(target):
        raise ValueError(T("Adresse: {0!r} ist kein nutzer@adresse", target))
    if not str(port).isascii() or not str(port).isdigit() or not 0 < int(port) < 65536:
        raise ValueError(T("Port: Zahl von 1 bis 65535"))
    if not tb or tb.startswith("-") or re.search(r"[\x00-\x1f\x7f]", tb):
        raise ValueError(T("Pfad zu tb: darf nicht leer sein und nicht mit - beginnen"))
    return {"name": str(name), "target": str(target), "port": int(port), "tb": tb}


def save(name, target, port=22, tb="tb", old=None):
    new = check(name, target, port, tb)

    def change(rows):
        rows = [d for d in rows or [] if d["name"] != old]
        if any(d["name"] == name for d in rows):
            raise ValueError(T("{0!r} gibt es schon", name))
        return sorted([*rows, new], key=lambda d: d["name"])
    _ns().update_json("devices", change)


def remove(name):
    _ns().update_json("devices", lambda rows: [d for d in rows or [] if d["name"] != name])


def command(device, argv, tty, ask=True, more=()):
    """Argument list for `ssh`. ask=False: never a question, for the state in the background. more: options for `ssh`.

    Port 22 is left out: `-p` would win over the Port that the ssh config has for this name.
    """
    port = [] if device["port"] == 22 else ["-p", str(device["port"])]
    quiet = [] if ask else ["-o", "BatchMode=yes"]
    return ["ssh", *port, "-o", "ConnectTimeout=8", *quiet, *more, *(["-t"] if tty else []), "--",
            device["target"], shlex.join([device["tb"], *argv])]


def explain(code, stderr, device):
    """Why it did not work, in plain words; None when the answer is the one of the command itself."""
    if code == 255:
        if "Permission denied" in stderr:
            return T("{0}: Schlüssel abgelehnt. Er muss auf dem Gerät eingetragen sein", device['name'])
        if "Host key verification failed" in stderr or "IDENTIFICATION HAS CHANGED" in stderr:
            return T("{0}: Der Host-Schlüssel ist unbekannt oder hat sich geändert. Verbinde dich einmal mit ssh",
                     device["name"])
        return T("{0} ist nicht erreichbar", device['name'])
    if code in (126, 127):
        return T("{0}: {1} wurde dort nicht gefunden", device['name'], device['tb'])
    return None


def cli(device, menu=False):
    """The CLI over there in a terminal of its own, so that F7 opens its localUI in the browser here. -> exit code

    menu: this CLI is around it, F6 leads back to it.
    """
    import os
    import shutil
    import sys

    from . import foreground, tunnels
    from .menu import desktop
    ssh = shutil.which("ssh")
    if not ssh or foreground.WINDOWS and not foreground._has_winpty():
        return connect(device, [])

    def done(code, output):
        if text := explain(code, output, device):
            print(text, file=sys.stderr)
    argv = [ssh, *command(device, [], tty=True)[1:]]
    if not foreground.WINDOWS:
        argv = [sys.executable, "-c", foreground.ALONE + foreground.CTTY + "import os, sys; os.execv(sys.argv[1], sys.argv[1:])", *argv]
    # without a desktop here F7 goes on to the device, which tells the command for a computer that has one
    browser = (lambda: tunnels.show(device)) if desktop() else None
    return foreground.run(argv, dict(os.environ), device["name"], browser, menu, done)


def connect(device, argv):
    """`tb <argv>` over there, with this terminal; without a command its CLI. -> exit code."""
    import subprocess
    import sys

    from toolboxv2.utils.system.terminal import TerminalPopen
    tty = sys.stdin.isatty() and sys.stdout.isatty()
    try:
        p = TerminalPopen(command(device, argv, tty), stderr=subprocess.PIPE)
    except FileNotFoundError:
        print(T("Es ist kein `ssh` installiert"), file=sys.stderr)
        return 1
    seen = b""
    while data := p.stderr.read1(1 << 16):
        seen = (seen + data)[-8000:]
        sys.stderr.buffer.write(data)
        sys.stderr.flush()
    code = p.wait()
    if text := explain(code, seen.decode("utf-8", "replace"), device):
        print(text, file=sys.stderr)
    return code


def ask(device, timeout=10):
    """State of the device: ("ok", what `tb status --json` says) or ("error", reason). Never asks a question."""
    import json
    import subprocess
    try:
        p = subprocess.run(command(device, ["status", "--json"], tty=False, ask=False), stdin=subprocess.DEVNULL,
                           capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        return "error", T("Es ist kein `ssh` installiert")
    except subprocess.TimeoutExpired:
        return "error", T("antwortet nicht")
    if text := explain(p.returncode, p.stderr, device):
        return "error", text.removeprefix(device["name"] + ": ").removeprefix(device["name"] + " ")
    try:
        s = json.loads(p.stdout)
        return "ok", T("{0} · {1} · Dienste {2}/{3} · Fehler {4} · Aufträge {5}", s["version"],
                       (s["profile"] or T("kein Profil")).title(), s["services"]["running"], s["services"]["expected"],
                       s["errors"], s["jobs"])
    except (ValueError, KeyError, TypeError):
        return "error", T("ToolBox dort ist zu alt")


def main(argv):
    """`tb @`, `tb @web1`, `tb @web1 <command …>`."""
    import sys
    name, rest = argv[0][1:], argv[1:]
    if not name:
        from . import ssh_names
        rows = all()
        print("\n".join(f"{d['name']:<16}{address(d)}" for d in rows) or T("Kein Gerät eingetragen"))
        if found := ssh_names.found(rows):
            print("\n" + T("ssh kennt außerdem:"))
            print("\n".join(f"{d['name']:<16}{address(d)}" for d in found))
        return 0
    device = find(name)
    if device is None:
        print(T("Das Gerät {0!r} gibt es nicht. `tb @` listet alle", name), file=sys.stderr)
        return 1
    if rest or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return connect(device, rest)
    try:
        return cli(device)
    except ToolError as e:                  # 3x Ctrl+C
        print(e, file=sys.stderr)
        return 130
    finally:
        from . import tunnels
        tunnels.close()
