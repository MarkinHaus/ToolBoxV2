"""The user's notes folder: write an impulse, read open tasks, keep the journal. Files only, no copy of state."""
import hashlib
import os
import re
from datetime import datetime
from pathlib import Path

from toolboxv2.tb_logger import get_logger

from ..lang import T
from .problem import Problem

MAX_FILES, MAX_BYTES, MAX_DEPTH = 3000, 400_000, 6
# Places an impulse usually goes to: (what the folder is called, folder to create when there is none).
PLACES = ((re.compile(r"^(\d+[_\- ]*)?(journal|daily|tagebuch)$", re.I), "80_Journal"),
          (re.compile(r"^(\d+[_\- ]*)?agents?/scratch$", re.I), "90_Agents/scratch"),
          (re.compile(r"^(\d+[_\- ]*)?(decisions|entscheidungen)$", re.I), "decisions"))
TASK = re.compile(r"^\s*[-*+] \[( |x|X)\] (.+?)\s*$")
STAR_FILE = re.compile(r"north.?star|nordstern|roadmap|ziele|goals", re.I)
P1 = re.compile(r"(^|[\s\[(#])P[01]\b|🔺|⏫|#(northstar|nordstern)\b", re.I)
QUICK = re.compile(r"#(quick|win|10min|klein)\b|\b(5|10)[- ]?min\b|quick.?win", re.I)
BLOCK = re.compile(r"\b(blocker|blocked|blockiert|bug|incident|crash|kaputt|fix(en|me)?)\b|#blocker\b", re.I)


_chosen = (None, "")        # (manifest file + its mtime and size, vault_dir in it)


def current():
    """Path of the chosen folder or None. VAULTS is what isaa read before there was a setting.
    Asked for every agent session, so the manifest is parsed again only after it changed."""
    global _chosen
    from toolboxv2.tb_manifest import get_manifest, manifest_file
    file = manifest_file()
    try:
        st = file.stat()
        key = (str(file), st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        key = None
    if key is None:
        chosen = ""
    else:
        if _chosen[0] != key:
            _chosen = (key, get_manifest(reload=True).paths.vault_dir)
        chosen = _chosen[1]
    path = Path(chosen or os.getenv("VAULTS") or "").expanduser()
    return path if path.is_absolute() and path.is_dir() else None


def choose(path):
    from toolboxv2.tb_manifest import TBManifest, manifest_file, save_manifest, set_values
    p = Path(str(path or "")).expanduser()
    if path and not (p.is_absolute() and p.is_dir()):
        raise Problem(400, T("Diesen Ordner gibt es nicht"))
    if path and not os.access(p, os.W_OK):
        raise Problem(400, T("In diesen Ordner darf die ToolBox nicht schreiben"))
    if not manifest_file().exists():
        save_manifest(TBManifest())
    set_values({"paths.vault_dir": str(p.resolve()) if path else ""})


def folders(path=None):
    """Subfolders for the folder picker."""
    p = Path(path).expanduser() if path else Path.home()
    try:
        p = p.resolve(strict=True)
        names = sorted((d.name for d in os.scandir(p) if d.is_dir() and not d.name.startswith((".", "$"))), key=str.lower)
    except OSError:
        raise Problem(404, T("Dieser Ordner lässt sich nicht öffnen")) from None
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "folders": names[:500],
            "notes": any(p.glob("*.md")) or (p / ".obsidian").is_dir()}


def _root():
    root = current()
    if root is None:
        raise Problem(409, T("Wähle zuerst deinen Vault-Ordner in den Einstellungen"))
    return root


def _inside(root, relative):
    p = (root / str(relative)).resolve()
    if p != root.resolve() and root.resolve() not in p.parents:
        raise Problem(400, T("Der Ort liegt außerhalb des Vaults"))
    return p


def places(root):
    """Folders an impulse can go to; the usual ones first, also when they do not exist yet."""
    seen = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            seen += [d.name, *(f"{d.name}/{s.name}" for s in sorted(d.iterdir())
                               if s.is_dir() and not s.name.startswith("."))]
    first = [next((s for s in seen if rx.match(s)), default) for rx, default in PLACES]
    return [{"path": p, "exists": p in seen} for p in [*first, *(s for s in seen if s not in first)]][:200]


def _append(path, text):
    """One write in append mode: two processes never mix their lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab", buffering=0) as f:
        f.write(text.encode("utf-8"))


def journal(text, at=None):
    """One line in today's note of the journal folder."""
    root, at = _root(), at or datetime.now()
    path = _inside(root, places(root)[0]["path"]) / f"{at:%Y-%m-%d}.md"
    new = not path.exists()
    _append(path, (f"# {at:%Y-%m-%d}\n\n" if new else "") + f"- {at:%H:%M} {' '.join(text.split())}\n")
    return path.relative_to(root.resolve()).as_posix()


def dump(text, place=None, at=None):
    """An impulse with its time stamp: a line in the journal, or a note of its own elsewhere."""
    if not isinstance(text, str) or not text.strip():
        raise Problem(400, T("Schreib erst einen Gedanken"))
    if len(text) > 20_000:
        raise Problem(400, T("Zu lang für einen Impuls (höchstens 20.000 Zeichen)"))
    root, at = _root(), at or datetime.now()
    known = places(root)
    if place in (None, "", known[0]["path"]):
        return journal("💡 " + text, at)
    if place not in {p["path"] for p in known}:
        raise Problem(400, T("{0!r} ist kein Ordner im Vault", place))
    slug = re.sub(r"[^\w-]+", "-", text.strip().split("\n")[0][:40], flags=re.U).strip("-").lower() or "impuls"
    path = _inside(root, place) / f"{at:%Y-%m-%d_%H%M%S}_{slug}.md"
    n = 1
    while True:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "x", encoding="utf-8") as f:
                f.write(f"---\ncreated: {at.isoformat(timespec='seconds')}\nsource: local-ui\n---\n\n{text.strip()}\n")
            return path.relative_to(root.resolve()).as_posix()
        except FileExistsError:
            n += 1
            path = path.with_name(f"{at:%Y-%m-%d_%H%M%S}_{slug}-{n}.md")


# ---------------------------------------------------------------- open tasks

_seen = {}  # file -> (mtime, size, tasks): only a cache, the files are the truth


def _notes(root):
    """Newest first, so the limit drops old notes."""
    found = []
    for folder, dirs, files in os.walk(root):
        depth = len(Path(folder).relative_to(root).parts)
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "templates", "Templates")] \
            if depth < MAX_DEPTH else []
        for name in files:
            if name.endswith(".md"):
                p = Path(folder) / name
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size <= MAX_BYTES:
                    found.append((st.st_mtime_ns, st.st_size, p))
    return sorted(found, key=lambda x: x[0], reverse=True)[:MAX_FILES]


def _tasks_in(path, root, label):
    rel, star = path.relative_to(root).as_posix(), bool(STAR_FILE.search(path.stem))
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        m = TASK.match(line)
        if m and m[1] == " ":
            text = m[2]
            out.append({"id": hashlib.sha1(f"{label}|{rel}|{text}".encode()).hexdigest()[:12], "text": text,
                        "source": f"{label}{rel}", "file": str(path), "line": n + 1, "star": star,
                        "p1": bool(P1.search(text)), "quick": bool(QUICK.search(text)), "block": bool(BLOCK.search(text))})
    return out


def tasks(roots):
    """Open checkboxes of all notes below roots: [(path, label)]."""
    out = []
    for root, label in roots:
        for mtime, size, p in _notes(root):
            old = _seen.get(p)
            if not old or old[:2] != (mtime, size):
                try:
                    old = _seen[p] = (mtime, size, _tasks_in(p, root, label))
                except OSError as e:
                    get_logger().warning(f"localUI: {p} not readable: {e}")
                    continue
            out += old[2]
    return out


def tick(task):
    """Check the box in the note. False when the line has changed meanwhile: then nothing is written."""
    from toolboxv2.tb_manifest._fileio import atomic_write_text
    path = Path(task["file"])
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    n = task["line"] - 1
    m = TASK.match(lines[n]) if n < len(lines) else None
    if not m or m[1] != " " or m[2] != task["text"]:
        return False
    lines[n] = lines[n].replace("[ ]", "[x]", 1)
    atomic_write_text(path, "".join(lines))
    return True
