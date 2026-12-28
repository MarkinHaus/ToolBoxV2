"""Other ToolBoxes, reached through the `ssh` of the system. Stored: name, address, port, path of `tb`. Never a key."""
import re
import shlex

FIELDS = ("name", "target", "port", "tb")
_BAD = re.compile(r"[\s\x00-\x1f\x7f]")


def _ns():
    from toolboxv2.tb_data import open_store
    from toolboxv2.tb_data.cli import default_app_id
    return open_store(default_app_id()).namespace("localcli")


def all():
    return _ns().get_json("devices") or []


def check(name, target, port=22, tb="tb"):
    if not re.fullmatch(r"[a-z0-9_][a-z0-9_-]*", str(name)):
        raise ValueError("Name: nur Kleinbuchstaben, Ziffern, - und _, nicht mit - am Anfang")
    user, at, host = str(target).rpartition("@")
    if not host or at and not user or host.startswith("-") or user.startswith("-") or _BAD.search(target):
        raise ValueError(f"Adresse: {target!r} ist kein nutzer@adresse")
    if not str(port).isascii() or not str(port).isdigit() or not 0 < int(port) < 65536:
        raise ValueError("Port: Zahl von 1 bis 65535")
    if not tb or tb.startswith("-") or re.search(r"[\x00-\x1f\x7f]", tb):
        raise ValueError("Pfad zu tb: darf nicht leer sein und nicht mit - beginnen")
    return {"name": str(name), "target": str(target), "port": int(port), "tb": tb}


def save(name, target, port=22, tb="tb", old=None):
    new = check(name, target, port, tb)

    def change(rows):
        rows = [d for d in rows or [] if d["name"] != old]
        if any(d["name"] == name for d in rows):
            raise ValueError(f"{name!r} gibt es schon")
        return sorted([*rows, new], key=lambda d: d["name"])
    _ns().update_json("devices", change)


def remove(name):
    _ns().update_json("devices", lambda rows: [d for d in rows or [] if d["name"] != name])


def command(device, argv, tty, ask=True):
    """Argument list for `ssh`. ask=False: never a question, for the state in the background."""
    quiet = [] if ask else ["-o", "BatchMode=yes"]
    return ["ssh", "-p", str(device["port"]), "-o", "ConnectTimeout=8", *quiet, *(["-t"] if tty else []), "--",
            device["target"], shlex.join([device["tb"], *argv])]


def explain(code, stderr, device):
    """Why it did not work, in plain words; None when the answer is the one of the command itself."""
    if code == 255:
        if "Permission denied" in stderr:
            return f"{device['name']}: Schlüssel abgelehnt. Er muss auf dem Gerät eingetragen sein"
        if "Host key verification failed" in stderr or "IDENTIFICATION HAS CHANGED" in stderr:
            return f"{device['name']}: Der Host-Schlüssel ist unbekannt oder hat sich geändert. Verbinde dich einmal mit ssh"
        return f"{device['name']} ist nicht erreichbar"
    if code in (126, 127):
        return f"{device['name']}: {device['tb']} wurde dort nicht gefunden"
    return None


def connect(device, argv):
    """`tb <argv>` over there, with this terminal; without a command its CLI. -> exit code."""
    import subprocess
    import sys

    from toolboxv2.utils.system.terminal import TerminalPopen
    tty = sys.stdin.isatty() and sys.stdout.isatty()
    try:
        p = TerminalPopen(command(device, argv, tty), stderr=subprocess.PIPE)
    except FileNotFoundError:
        print("Es ist kein `ssh` installiert", file=sys.stderr)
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
        return "error", "Es ist kein `ssh` installiert"
    except subprocess.TimeoutExpired:
        return "error", "antwortet nicht"
    if text := explain(p.returncode, p.stderr, device):
        return "error", text.removeprefix(device["name"] + ": ").removeprefix(device["name"] + " ")
    try:
        s = json.loads(p.stdout)
        return "ok", (f"{s['version']} · {(s['profile'] or 'kein Profil').title()} · Dienste {s['services']['running']}/"
                      f"{s['services']['expected']} · Fehler {s['errors']} · Aufträge {s['jobs']}")
    except (ValueError, KeyError, TypeError):
        return "error", "ToolBox dort ist zu alt"


def main(argv):
    """`tb @`, `tb @web1`, `tb @web1 <command …>`."""
    import sys
    name, rest = argv[0][1:], argv[1:]
    if not name:
        rows = all()
        print("\n".join(f"{d['name']:<16}{d['target']}:{d['port']}" for d in rows) or "Kein Gerät eingetragen")
        return 0
    device = next((d for d in all() if d["name"] == name), None)
    if device is None:
        print(f"Das Gerät {name!r} gibt es nicht. `tb @` listet alle", file=sys.stderr)
        return 1
    return connect(device, rest)
