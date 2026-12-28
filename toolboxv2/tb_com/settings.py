"""Manifest block `com:` (specs.md §11). Node rights come from the LOCAL file only."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from toolboxv2.tb_logger import get_logger

RIGHTS = ("run", "channel", "stream")


@dataclass
class Node:
    name: str
    id: str
    blocked: bool = False
    address: str = ""
    run: List[str] = field(default_factory=list)
    channel: List[str] = field(default_factory=list)
    stream: List[str] = field(default_factory=list)

    def allows(self, right: str, name: str) -> bool:
        return not self.blocked and any(
            name.startswith(p[:-1]) if p.endswith("*") else name == p for p in getattr(self, right))


def load():
    """The effective `com:` block (tb_manifest.schema.ComConfig)."""
    from toolboxv2 import tb_manifest as tm
    return tm.get_manifest().com


_nodes: tuple = (None, {})


def nodes() -> Dict[str, Node]:
    """{node id: Node} of the local manifest file, re-read when the file changes.

    A remote master may set ports and limits, but never who may enter this machine.
    A file that breaks while ToolBox runs is reported; the last good rights stay in force."""
    global _nodes
    from toolboxv2.tb_manifest import loader
    path = loader.ensure_manifest_file()
    st = path.stat()
    sig = (str(path), st.st_mtime_ns, st.st_size)
    if _nodes[0] != sig:
        try:
            if not st.st_size:                      # an editor is just writing it
                raise ValueError(f"empty file: {path}")
            com = loader.build_manifest(loader.read_raw(path), str(path)).com
        except Exception as e:
            if _nodes[0] is None or _nodes[0][0] != sig[0]:
                raise                               # never had a good one
            get_logger().getChild("com").error("tb_com: manifest is broken, rights stay as they were: %s", e)
            _nodes = (sig, _nodes[1])
            return _nodes[1]
        _nodes = (sig, {n.key: Node(name, n.key, n.blocked, n.address, n.run, n.channel, n.stream)
                        for name, n in com.nodes.items()})
    return _nodes[1]


def save_node(name: str, **fields) -> None:
    """Merge fields into com.nodes.<name>; the rest of the file stays as it is."""
    from toolboxv2.tb_manifest import loader
    from toolboxv2.tb_manifest._fileio import file_lock

    from .nodes import patient
    path = loader.ensure_manifest_file()
    with file_lock(path):
        raw = loader.read_raw(path)
        com = raw.get("com") or {}
        all_ = com.get("nodes") or {}
        all_[name] = {**(all_.get(name) or {}), **fields}
        raw["com"] = {**com, "nodes": all_}
        loader.build_manifest(raw, str(path))      # never write a manifest that does not load
        patient(lambda: loader.write_raw(path, raw))
