"""tb com: paired machines (nodes) and what they may do here."""
from __future__ import annotations

from contextlib import contextmanager

from .. import Action, Command, Page, Row, Tool, ToolError

RIGHTS = {"run": "Funktionen", "channel": "Kanäle", "stream": "Ströme"}
WAYS = {"lan": "Netzwerk", "direkt": "direkt", "relay": "Relay", None: "nicht da"}
FIELDS = tuple({"dest": r, "kind": "text", "help": f"{label}, durch Leerzeichen getrennt; bild.* geht, leer = keine"}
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
        raise ToolError(f"Den Node {name!r} gibt es nicht (mehr)")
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
        return Page("Nodes", ("Rechner", "Weg", *RIGHTS.values()), tuple(rows), total=len(nodes),
                    note="" if nodes or query else "Noch kein Rechner gekoppelt. n lädt einen ein, j tritt einer Einladung bei")

    @staticmethod
    def _row(n, node):
        return Row(n["name"], (n["name"], "gesperrt" if n["blocked"] else WAYS[n["way"]],
                               *(" ".join(getattr(node, r)) or "–" for r in RIGHTS)),
                   "error" if n["blocked"] else "ok" if n["way"] else "off")

    def _allow(self, path, name, **values):
        _node(name)
        with _com() as com:
            com.allow(name, **_lists(values))
        return f"{name}: Rechte gespeichert"

    def _invite(self, path, _, **values):
        """`tb com invite` prints the invitation and waits until the other machine has joined."""
        return Command(("com", "invite", *(x for r, names in _lists(values).items() for x in (f"--{r}", *names))))

    def _join(self, path, _, invitation):
        with _com() as com:
            return f"Gekoppelt mit {com.join(invitation.strip())}. Was der Rechner hier darf, legt e fest"

    def _block(self, path, name):
        with _com() as com:
            com.block(name)
        return f"{name} gesperrt"

    def actions(self, path):
        return (Action("e", "Rechte", self._allow, FIELDS,
                       values=lambda p, name: {r: " ".join(getattr(_node(name), r)) for r in RIGHTS}),
                Action("n", "einladen", self._invite, FIELDS, needs_row=False),
                Action("j", "beitreten", self._join, ({"dest": "invitation", "kind": "text", "required": True,
                                                       "help": "Einladung vom anderen Rechner (tbc1-…)"},), needs_row=False),
                Action("b", "sperren", self._block, confirm="{id}"))


TOOL = Com()
