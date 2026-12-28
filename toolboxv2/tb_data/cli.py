"""`tb data …` (specs.md §13, P4-P6). Exit: 0 ok, 1 DataError (stderr), 2 usage error."""
from __future__ import annotations

import argparse
import os
import platform
import sys
from typing import List, Optional

from .errors import DataError


def default_app_id() -> str:
    """Same id as the App: <data_root()/last-app-prefix.txt>-<node> (P4)."""
    from toolboxv2.tb_manifest import data_root
    f = data_root() / "last-app-prefix.txt"
    prefix = (f.read_text(encoding="utf-8").strip() if f.is_file() else "") or "main"
    node = platform.node()
    if "localhost" in node and (host := os.getenv("HOSTNAME", "localhost")) != "localhost":
        node = node.replace("localhost", host)
    return f"{prefix}-{node}"


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        raise _Usage(f"tb data: {message}")


class _Usage(Exception):
    pass


def _parser() -> argparse.ArgumentParser:
    p = _Parser(prog="tb data", description="tb_data: encrypted local data store")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_):
        c = sub.add_parser(name, help=help_)
        c.add_argument("--app-id", default=None, help="default: same id as the App")
        return c
    cmd("status", "path, size, seq, namespaces, key").add_argument(
        "--fix", action="store_true", help="remove orphaned blob files")
    cmd("rekey", "re-wrap tb_data.key with the current TB_DATA_KEY").add_argument(
        "--old-key-env", help="env var holding the old TB_DATA_KEY")
    m = cmd("migrate", "import old data (MiniDictDB, FileHandler, BlobStorage, CB)")
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--from-minio", action="store_true", help="also read the old MinIO bucket")
    m.add_argument("--manifest", action="store_true", help="remove old keys from tb-manifest.yaml")
    c = cmd("conflicts", "list or drop conflict copies")
    c.add_argument("action", nargs="?", choices=("list", "drop"), default="list")
    c.add_argument("--ns")
    e = cmd("export", "write a tar package (file or - for stdout)")
    e.add_argument("target")
    e.add_argument("--ns", action="append")
    e.add_argument("--prefix", default="")
    e.add_argument("--since", type=int)
    i = cmd("import", "read a tar package (file or - for stdin)")
    i.add_argument("source")
    k = i.add_mutually_exclusive_group(required=True)
    k.add_argument("--key")
    k.add_argument("--key-env", help="env var holding the package key; keeps it out of the command line")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    try:
        a = _parser().parse_args(argv)
    except _Usage as e:
        print(e, file=sys.stderr)
        return 2
    except SystemExit as e:                         # -h
        return e.code if isinstance(e.code, int) else 0
    app_id = a.app_id or default_app_id()
    from toolboxv2.tb_manifest import ManifestError
    try:
        return _run(a, app_id)
    except (DataError, ManifestError) as e:           # ManifestError names its own fix (N4)
        print(f"tb data {a.cmd}: {e}", file=sys.stderr)
        return 1


def _run(a, app_id: str) -> int:
    if a.cmd == "rekey":
        from . import keys
        wrapped = keys.rekey(a.old_key_env)
        print(f"tb_data.key {'wrapped with TB_DATA_KEY' if wrapped else 'stored unwrapped'}")
        return 0
    if a.cmd == "migrate":
        from . import migrate
        if a.manifest:
            return migrate.manifest(a.dry_run)
        return migrate.run(app_id, dry_run=a.dry_run, from_minio=a.from_minio)
    from .store import open_store
    store = open_store(app_id)
    if a.cmd == "status":
        for k, v in store.status(fix=a.fix).items():
            print(f"{k}: {', '.join(map(str, v)) if isinstance(v, list) else v}")
    elif a.cmd == "conflicts":
        if a.action == "drop":
            print(f"dropped {store.drop_conflicts(ns=a.ns)} conflict copies")
        for c in store.conflicts():
            if a.ns in (None, c["ns"]):
                print(f"{c['ns']}  {c['key']}  ->  {c['copy_key']}")
    elif a.cmd == "export":
        kw = dict(namespaces=a.ns, key_prefix=a.prefix, since=a.since)
        if a.target == "-":
            info = store.export(sys.stdout.buffer, **kw)
            sys.stdout.buffer.flush()
            print(f"package key: {info.package_key}", file=sys.stderr)
        else:
            with open(a.target, "wb") as f:
                info = store.export(f, **kw)
            print(f"package key: {info.package_key}")
        print(f"exported {info.count} rows up to seq {info.until_seq}", file=sys.stderr)
    elif a.cmd == "import":
        key = a.key or os.environ.get(a.key_env, "")
        if a.source == "-":
            rep = store.import_(sys.stdin.buffer, key)
        else:
            with open(a.source, "rb") as f:
                rep = store.import_(f, key)
        print(f"imported: {rep.taken} taken, {rep.unchanged} unchanged, {rep.conflicts} conflicts")
    return 0
