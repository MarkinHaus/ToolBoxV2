"""Servers that `ssh` of this person already knows: names of its config (with Include), then plain ones of known_hosts.

Only names are read, to offer them. How to reach one (user, address, port, key) stays the business of `ssh`.
"""
import itertools
import re
import shlex
from pathlib import Path

_PATTERN = re.compile(r"[*?!|]")


def _lines(file):
    try:
        return file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:                 # missing or not readable: nothing to offer, `ssh` itself says why
        return []


def _blocks(file, base, seen):
    """[(names of a Host line, {hostname, user, port}, file)]; what follows a Match line belongs to nobody."""
    if file in seen:
        return []
    seen.add(file)
    out, options = [], {}
    for line in _lines(file):
        try:
            words = shlex.split(re.sub(r"^(\s*\w+)\s*=\s*", r"\1 ", line), comments=True, posix=True)
        except ValueError:          # an open quote: ssh refuses this line as well
            continue
        key, values = (words[0].lower(), words[1:]) if words else ("", [])
        if key == "include":
            for pattern in values:
                pattern = Path(pattern).expanduser()
                root, rest = base, pattern
                if pattern.anchor:                  # on Windows "/etc/x" has one and still is not absolute
                    full = base / pattern
                    root, rest = Path(full.anchor), full.relative_to(full.anchor)
                for f in sorted(root.glob(str(rest))) if rest.parts else ():
                    out += _blocks(f.resolve(), base, seen)
        elif key in ("host", "match"):
            options = {}
            out.append(([v for v in values if not _PATTERN.search(v)] if key == "host" else [], options, file))
        elif values:
            options.setdefault(key, values[0])      # the first one counts, as in ssh
    return out


def found(devices):
    """Entries like the ones of devices.py plus `shown` (address to read) and `file`; without those already saved."""
    from .devices import check
    home = Path.home() / ".ssh"
    names = {d["name"] for d in devices}
    known = {d["target"].rpartition("@")[2].lower() for d in devices}
    out = []

    def add(target, port, shown, file):
        base = re.sub(r"[^a-z0-9_-]", "-", target.lower()).lstrip("-")
        name = next(n for n in itertools.chain([base], (f"{base}-{i}" for i in itertools.count(2))) if n not in names)
        try:
            out.append({**check(name, target, port), "shown": shown, "file": str(file)})
        except ValueError:          # nothing that could be saved
            return
        names.add(name)

    seen = set()
    for file, base in ((home / "config", home), (Path("/etc/ssh/ssh_config"), Path("/etc/ssh"))):
        for aliases, options, where in _blocks(file.resolve(), base, seen):
            host, user = options.get("hostname", ""), options.get("user", "")
            same = {n.lower() for n in (host, *aliases) if n}
            taken = known & same
            known |= same
            if aliases and not taken and user != "git":     # one server is offered once; user git is a code host, no login
                add(aliases[0], 22, (f"{user}@" if user else "") + (host or aliases[0]), where)
    for line in _lines(home / "known_hosts"):
        host = line.split(" ", 1)[0].split(",")[0]
        if not host or host[0] in "#@|" or _PATTERN.search(host):       # comment, marker, hashed, pattern
            continue
        at = re.fullmatch(r"\[(.+)\]:(\d+)", host)
        host, port = (at[1], int(at[2])) if at else (host, 22)
        if host.lower() not in known:
            known.add(host.lower())
            add(host, port, host, home / "known_hosts")
    return out
