"""tb com: paired machines (nodes) and what they may do here."""
from __future__ import annotations

from contextlib import contextmanager

from ...lang import N_, T
from .. import Action, Command, Page, Row, Tool, ToolError

RIGHTS = {"run": N_("Funktionen"), "channel": N_("Kanäle"), "stream": N_("Ströme")}
WAYS = {"lan": N_("Netzwerk"), "direkt": N_("direkt"), "relay": "Relay", None: N_("nicht da")}


def _fields():
    return tuple({"dest": r, "kind": "text", "help": T(
        "{0}, durch Leerzeichen getrennt; bild.* geht, leer = keine", T(label))}
                 for r, label in RIGHTS.items())


@contextmanager
def _com():
    from toolboxv2 import tb_com
    from toolboxv2.tb_manifest import ManifestError
    try:
        yield tb_com.open("localCLI")
    except (tb_com.ComError, ManifestError) as e:
        raise ToolError(str(e)) from e


def _node(name):
    from toolboxv2.tb_com import settings
    node = next((n for n in settings.nodes().values() if n.name == name), None)
    if node is None:
        raise ToolError(T("Den Node {0!r} gibt es nicht (mehr)", name))
    return node


def _lists(values):
    return {r: (values.get(r) or "").split() for r in RIGHTS}


class Com(Tool):
    title, group = "Nodes", "Services, Workers & Infra"
    live = 2.0
    secret_output = frozenset({"invite"})

    def parser(self):
        from toolboxv2.tb_com.cli import _parser
        return _parser()

    def main(self, argv):
        from toolboxv2.tb_com.cli import main
        return main(argv)

    def page(self, path, query, limit):
        with _com() as com:
            nodes = [n for n in com.status()["nodes"] if query.lower() in n["name"].lower()]
            rows = [self._row(n, _node(n["name"])) for n in nodes[:limit]]
        return Page("Nodes", (T("Rechner"), T("Weg"), *map(T, RIGHTS.values())), tuple(rows), total=len(nodes),
                    note="" if nodes or query else T(
                        "Noch kein Rechner gekoppelt. n lädt einen ein, j tritt einer Einladung bei"))

    @staticmethod
    def _row(n, node):
        return Row(n["name"], (n["name"], T("gesperrt") if n["blocked"] else T(WAYS[n["way"]]),
                               *(" ".join(getattr(node, r)) or "–" for r in RIGHTS)),
                   "error" if n["blocked"] else "ok" if n["way"] else "off")

    def _allow(self, path, name, **values):
        _node(name)
        with _com() as com:
            com.allow(name, **_lists(values))
        return T("{0}: Rechte gespeichert", name)

    def _invite(self, path, _, **values):
        """`tb com invite` prints the invitation and waits until the other machine has joined."""
        return Command(("com", "invite", *(x for r, names in _lists(values).items() for x in (f"--{r}", *names))))

    def _join(self, path, _, invitation):
        with _com() as com:
            return T("Gekoppelt mit {0}. Was der Rechner hier darf, legt e fest", com.join(invitation.strip()))

    def _block(self, path, name):
        with _com() as com:
            com.block(name)
        return T("{0} gesperrt", name)

    def actions(self, path):
        return (Action("e", T("Rechte"), self._allow, _fields(),
                       values=lambda p, name: {r: " ".join(getattr(_node(name), r)) for r in RIGHTS}),
                Action("n", T("einladen"), self._invite, _fields(), needs_row=False),
                Action("j", T("beitreten"), self._join, ({"dest": "invitation", "kind": "text", "required": True,
                                                       "help": T("Einladung vom anderen Rechner (tbc1-…)")},),
                       needs_row=False),
                Action("b", T("sperren"), self._block, confirm="{id}"))


TOOL = Com()
