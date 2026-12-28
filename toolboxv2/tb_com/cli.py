"""`tb com ...` (specs.md §12)."""
from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from .errors import ComError
from .settings import RIGHTS


class _Usage(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        raise _Usage(f"tb com: {message}")


def _rights(p) -> None:
    for r, what in (("run", "functions it may start"), ("channel", "channels it may use"),
                    ("stream", "streams it may send")):
        p.add_argument(f"--{r}", nargs="*", metavar="NAME", help=f"{what}; `*` at the end = prefix")


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="tb com", description="tb_com: connect ToolBox processes and nodes")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    sub.add_parser("status", help="hub, processes, nodes")
    sub.add_parser("nodes", help="paired nodes and their rights")
    sub.add_parser("hub", help="run the hub in a process of its own")
    i = sub.add_parser("invite", help="one-time invitation for another node (10 min)")
    i.add_argument("--no-wait", action="store_true", help="print it and exit; ToolBox must be running")
    _rights(i)
    j = sub.add_parser("join", help="pair with the node that sent the invitation")
    j.add_argument("text")
    _rights(j)
    a = sub.add_parser("allow", help="set the rights of a paired node")
    a.add_argument("node")
    _rights(a)
    sub.add_parser("block", help="keep a node out for good").add_argument("node")
    r = sub.add_parser("relay", help="run your own relay, or let a node use it")
    r.add_argument("--port", type=int, default=None)
    r.add_argument("action", nargs="?", choices=["allow"])
    r.add_argument("node", nargs="?")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:2] == ["relay", "allow"] and len(argv) == 3 and argv[2] not in ("-h", "--help"):
        argv.insert(2, "--")                        # a node key may begin with "-"
    try:
        a = _parser().parse_args(argv)
        if a.cmd == "relay" and bool(a.action) != bool(a.node):
            raise _Usage("tb com relay allow <node>")
    except _Usage as e:
        print(e, file=sys.stderr)
        return 2
    except SystemExit as e:                         # -h
        return e.code if isinstance(e.code, int) else 0
    from toolboxv2.tb_manifest import ManifestError
    try:
        return _run(a)
    except (ComError, ManifestError, OSError) as e:
        print(f"tb com {a.cmd}: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _run(a) -> int:
    if a.cmd == "relay":
        return _relay(a)
    from .client import open as open_com
    com = open_com("tb_com_cli")
    rights = {r: getattr(a, r, None) for r in RIGHTS}
    try:
        if a.cmd == "status":
            s = com.status()
            print(f"node   {s['node']}\nhub    pid {s['pid']}, port {s['port']}")
            for p in s["processes"]:
                if p["address"] != com.address:
                    print(f"process {p['app']}  {p['address'].rpartition('/')[2]}  tasks {p['tasks']}  "
                          f"{' '.join(p['functions'])}")
            _nodes(s["nodes"])
        elif a.cmd == "nodes":
            time.sleep(0.5)                         # a fresh hub needs a moment to connect
            _nodes(com.status()["nodes"], rights=True)
        elif a.cmd == "hub":
            print("hub runs, Ctrl+C ends it", flush=True)
            while not com.closed:
                time.sleep(1)
        elif a.cmd == "invite":
            return _invite(com, a, rights)
        elif a.cmd == "join":
            name = com.join(a.text, **rights)
            print(f"paired with {name}")
        elif a.cmd == "allow":
            com.allow(a.node, **rights)
            print(f"{a.node}: saved")
        elif a.cmd == "block":
            com.block(a.node)
            print(f"{a.node}: blocked")
        return 0
    finally:
        com.close()


def _invite(com, a, rights) -> int:
    from . import settings
    before = set(settings.nodes())
    print(com.invite(**rights), flush=True)
    if a.no_wait:
        return 0
    print("Run on the other machine: tb com join <text>. Waiting up to 10 min, Ctrl+C ends.",
          file=sys.stderr)
    end = time.monotonic() + 600
    while time.monotonic() < end:
        for i in set(settings.nodes()) - before:
            print(f"paired with {settings.nodes()[i].name}")
            time.sleep(1)                           # let the answer and the first link go out
            return 0
        time.sleep(0.2)
    print("tb com invite: nobody joined, the invitation has expired", file=sys.stderr)
    return 1


def _nodes(nodes, rights: bool = False) -> None:
    from . import settings
    known = settings.nodes()
    for n in nodes:
        print(f"node   {n['name']}  {'blocked' if n['blocked'] else n['way'] or 'offline'}  {n['address']}")
        if rights:
            k = known[n["address"].removeprefix("tb://")]
            for r in RIGHTS:
                print(f"         {r:<8}{' '.join(getattr(k, r)) or '-'}")
    if not nodes:
        print("no paired nodes (tb com invite)")


def _relay(a) -> int:
    from toolboxv2.tb_manifest import info_dir

    from .relay import DEFAULT_PORT, Relay, allow
    if a.action:
        allow(info_dir(), a.node.removeprefix("tb://"))
        print(f"{a.node}: allowed")
        return 0
    r = Relay(info_dir(), DEFAULT_PORT if a.port is None else a.port)
    print(f"relay runs on port {r.port}, Ctrl+C ends it", flush=True)
    r.serve()
    return 0
