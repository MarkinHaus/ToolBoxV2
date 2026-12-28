"""`tb help`: every command, read from the CLI itself; and the answer to a command that does not exist."""
import difflib
import sys

from ..lang import T
from .status import tint_for


def main():
    from ..localUI import commands
    groups = {}
    for d in commands.definitions():
        if d["name"] and d["name"] != "!":
            text = commands.summary(d["help"] or (d["parser"] or {}).get("help") or d["doc"])
            group = next((g for g, names in commands.GROUPS.items() if d["name"] in names), d.get("group") or commands.OTHER)
            groups.setdefault(group, []).append((d["name"], text))
    tint = tint_for(sys.stdout)
    print(tint("ToolBox.", 1, 36), T("`tb` öffnet die CLI, `tb <befehl> -h` zeigt mehr zu einem Befehl."))
    for group in [*commands.GROUPS, commands.OTHER]:
        if rows := groups.get(group):
            print(f"\n{tint(T(group), 1)}")
            print("\n".join(f"  {tint(f'{name:<14}', 36)}{text[:100]}".rstrip() for name, text in rows))
    print(f"\n{tint(T('Außerdem'), 1)}")
    for call, text in ((T("-c Mod funktion --kwargs a=1"), T("Funktion aufrufen")), (T("-m ablauf"), T("Ablauf starten")),
                       (T("@gerät [befehl]"), T("auf einem anderen Gerät, über SSH")), ("--help", T("alle Schalter"))):
        print(f"  {call:<32}{text}")
    return 0


def unknown(name, commands):
    near = ", ".join(difflib.get_close_matches(name, commands, 3, 0.5))
    return " ".join([tint_for(sys.stderr)(T("Den Befehl {0!r} gibt es nicht.", name), 31),
                     *([T("Ähnlich: {0}.", near)] if near else []), T("Alle: tb help")])
