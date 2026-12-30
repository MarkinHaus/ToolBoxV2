"""Search and read what the ToolBox says about itself: docs, mods, flows, functions, apps.

Guides and docs come from the files, functions always live from the catalog of the localUI (parsed, never imported).
refs: ``guide:<topic>`` · ``docs:<path>[#heading]`` · ``pkg:<path>[#heading]`` · ``mod:<Name>[/<file>]`` · ``flow:<name>`` · ``fn:<Mod.fn>``
"""
import re
import sqlite3
import threading
from pathlib import Path

from toolboxv2.utils.system.code_paths import PACKAGE

GUIDES = Path(__file__).parent / "guides"
PAGE = 6000      # characters of one tb_read page
SNIPPET = 260
_SKIP = ("ci_analysis", "prompts", "wp3_prompts", "node_modules", "features_packed", "tests", ".handoff")
# Records of finished work: right about their day, not a source for how things are done now.
_RECORD = re.compile(r"OODA\d|/P\d|upgrade|PLAN|bericht|report|analys|handoff|^WP\d|taskmap|offene_punkte|changelog|mockup", re.I)
_OUTDATED = ("docs:devdocs/howto-create-mod.md",)  # calls app.tb and lifecycle hooks that do not exist; see guides/mod.md
_WORDS = [  # German and English find the same
    ("create", "erstellen", "anlegen", "bauen", "build", "new", "neu", "neue", "neuen", "write", "schreiben"),
    ("flow", "ablauf", "abläufe", "flows"), ("mod", "modul", "module", "mods"),
    ("settings", "einstellungen", "config", "konfiguration", "configuration", "manifest"),
    ("path", "pfad", "pfade", "paths", "tb_home"), ("log", "logs", "logger", "protokoll"),
    ("test", "tests", "testen", "testing"), ("language", "sprache", "sprachen", "übersetzung", "translation"),
    ("login", "anmeldung", "auth", "anmelden"), ("rule", "rules", "regel", "regeln", "konvention", "convention"),
    ("store", "speichern", "storage", "speicher", "save"), ("message", "nachricht", "nachrichten", "messages"),
    ("background", "hintergrund"), ("upload", "hochladen"), ("command", "befehl", "befehle", "commands"),
    ("two", "zwei"), ("process", "prozess", "prozesse"), ("data", "daten"), ("send", "senden"),
    ("server", "worker"), ("start", "starten", "run", "ausführen"),
]
_STOP = frozenset("""a an and the to of in on for is are how do does i my with what where which can
wie was wo ist sind ich ein eine einen einem einer der die das den dem und oder mit für fuer im am zu man kann mache
mein meinen meine es wird werden toolbox toolboxv2 tb""".split())


def _stem(word: str) -> str:
    """Enough for German and English endings: erstelle, erstellen -> erstell; tests -> test."""
    return re.sub(r"(ungen|ung|ing|en|es|er|e|n|s|t)$", "", word) if len(word) > 4 or word in ("baue", "logs", "mods") else word


_same = {_stem(w): tuple(dict.fromkeys(x for g in group for x in (g, _stem(g)))) for group in _WORDS for w in group}
_lock = threading.Lock()
_state = {"sig": None, "db": None}


def doc_roots() -> list:
    """[(prefix, folder)]. An installed package carries the docs in ``toolboxv2/_docs`` (setup.py)."""
    docs = PACKAGE / "_docs"
    if not docs.is_dir():
        docs = PACKAGE.parent / "docs"
        if not (docs / "devdocs" / "tb_way").is_dir():
            docs = None
    return ([("docs", docs)] if docs else []) + [("pkg", PACKAGE)]


def doc_files() -> dict:
    out = {f"guide:{p.stem}": p for p in sorted(GUIDES.glob("*.md"))}
    for prefix, root in doc_roots():
        places = [root] if prefix == "docs" else [*sorted(root.glob("tb_*")), *sorted((root / "mods").glob("*"))]
        for place in places:
            for p in sorted(place.rglob("*.[mM][dD]")) if place.is_dir() else []:
                rel = p.relative_to(root)
                if not set(rel.parts[:-1]) & set(_SKIP):
                    out[f"{prefix}:{rel.as_posix()}"] = p
    return out


def _weight(ref: str) -> float:
    """How much a hit on this page counts."""
    if ref.startswith("guide:"):
        return 3.0
    if _RECORD.search(ref) or ref in _OUTDATED:
        return .3
    return .5 if ref.startswith("pkg:mods/") else 1.0


def sections(text: str) -> list:
    """[(heading, line number, text)]; the part before the first heading has the heading ''."""
    out, fence = [("", 0, [])], False
    for n, line in enumerate(text.splitlines()):
        fence ^= line.lstrip().startswith("```")
        if not fence and (m := re.match(r"#{1,4}\s+(.+?)\s*#*$", line)):
            out.append((re.sub(r"[`*]|\]\(.*?\)|\[", "", m[1]).strip(), n, []))
        else:
            out[-1][2].append(line)
    return [(h, n, "\n".join(body).strip()) for h, n, body in out if h or "".join(body).strip()]


def _index():
    files = doc_files()
    sig = tuple((ref, (st := p.stat()).st_mtime_ns, st.st_size) for ref, p in files.items())
    with _lock:
        if sig == _state["sig"]:
            return _state["db"]
        db = sqlite3.connect(":memory:", check_same_thread=False)
        db.execute("CREATE VIRTUAL TABLE d USING fts5(ref UNINDEXED, page UNINDEXED, weight UNINDEXED, title, path, body, "
                   "tokenize = \"unicode61 remove_diacritics 2 tokenchars '_'\")")
        rows = []
        for ref, p in files.items():
            text = p.read_text(encoding="utf-8", errors="replace")
            parts, weight = sections(text), _weight(ref)
            page = next((h for h, _, _ in parts if h), p.stem)
            names = re.sub(r"[/_\-.]", " ", ref.partition(":")[2].rsplit(".", 1)[0])
            for h, _, body in parts:
                title = page if h in ("", page) else f"{page} › {h}"
                if len(re.sub(r"\W", "", body)) > 40:  # a heading alone answers nothing
                    rows.append((ref + (f"#{h}" if h else ""), ref, weight, title, names, body))
        db.executemany("INSERT INTO d VALUES (?, ?, ?, ?, ?, ?)", rows)
        _state.update(sig=sig, db=db)
        return db


def words(query: str) -> list:
    """[(word, all words that mean the same)] without filler."""
    found = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 1]
    kept = [w for w in found if w not in _STOP] or found
    return [(w, tuple(dict.fromkeys((w, _stem(w), *_same.get(_stem(w), ()))))) for w in dict.fromkeys(kept)]


def search_docs(query: str, limit: int = 6) -> list:
    """[(ref, title, snippet)], sections holding more of the words first; at most two of one page."""
    terms, db = words(query), _index()
    if not terms:
        return []
    score, covered = {}, {}
    with _lock:
        for w, group in terms:
            match = " OR ".join(f'"{x}"' + ("*" if len(x) > 3 else "") for x in group)
            for rowid, rank, page, weight in db.execute(
                    "SELECT rowid, bm25(d, 0, 0, 0, 8, 6, 1), page, weight FROM d WHERE d MATCH ? "
                    "ORDER BY 2 LIMIT 600", (match,)):
                hits, total, *_ = score.get(rowid, (0, 0.0))
                score[rowid] = hits + 1, total - rank * weight, page
                covered.setdefault(page, set()).add(w)
        # A section counts by its own words; the words its page holds elsewhere count half.
        best = sorted(score, key=lambda r: -score[r][1] * ((score[r][0] + len(covered[score[r][2]])) / 2) ** 2)
        out, pages = [], {}
        for rowid in best:
            ref, title, body = db.execute("SELECT ref, title, body FROM d WHERE rowid = ?", (rowid,)).fetchone()
            page = ref.partition("#")[0]
            if pages.get(page, 0) < 2:
                pages[page] = pages.get(page, 0) + 1
                out.append((ref, title, _snippet(body, terms)))
            if len(out) == limit:
                break
    return out


def _snippet(body: str, terms: list) -> str:
    flat = re.sub(r"\s+", " ", body)
    low = flat.lower()
    at = min((i for _, group in terms for x in group if (i := low.find(x)) >= 0), default=0)
    start = max(0, at - 60)
    return ("…" if start else "") + flat[start:start + SNIPPET] + ("…" if len(flat) > start + SNIPPET else "")


# ------------------------------------------------------------------ catalog

KINDS = {"function": "fn", "mod": "mod", "flow": "flow", "app": "app"}


def catalog() -> list:
    from toolboxv2.tb_core.localUI import catalog as C
    from toolboxv2.tb_core.localUI import own_apps
    own = [{"kind": "app", "name": i["name"], "title": f"{i['title']} (own app, {i['path']})", "desc": i["error"] or "",
            "path": str(own_apps.folder() / i["name"] / "app.py")} for i in own_apps.listing()]
    return [*own, *C.load()["items"]]


def signature(item: dict) -> str:
    return item["name"] + "(" + ", ".join(
        f"{p['name']}: {p['type'] or 'any'}" + ("" if p["required"] else f" = {p['default']!r}")
        for p in item.get("params") or []) + ")"


def search_catalog(query: str, kind: str = "", limit: int = 4) -> list:
    """[(ref, title, description)]"""
    terms, hits = words(query), []
    for n, i in enumerate(catalog()):
        if kind and i["kind"] != kind:
            continue
        name, desc = f"{i['name']} {i.get('title') or ''}".lower(), (i.get("desc") or "").lower()
        points = sum(3 if any(x in name for x in group) else any(x in desc for x in group) for _, group in terms)
        if points:
            hits.append((-points, len(i["name"]), n, i))
    out = []
    for *_, i in sorted(hits, key=lambda h: h[:3])[:limit]:
        title = signature(i) if i["kind"] == "function" else i.get("title") or i["name"]
        out.append((f"{KINDS.get(i['kind'], i['kind'])}:{i['name']}", title, (i.get("desc") or "")[:SNIPPET]))
    return out


# ------------------------------------------------------------------ read

def read(ref: str) -> str:
    """Whole text behind a ref. LookupError with what to do instead, if there is nothing."""
    prefix, _, rest = ref.strip().partition(":")
    if prefix in ("guide", "docs", "pkg"):
        page, _, heading = rest.partition("#")
        path = doc_files().get(f"{prefix}:{page}")
        if path is None:
            raise LookupError(f"no page {prefix}:{page}. Use a ref from tb_search.")
        text = path.read_text(encoding="utf-8", errors="replace")
        if not heading:
            return text
        start = next((n for h, n, _ in sections(text) if h == heading), None)
        if start is None:
            raise LookupError(f"{prefix}:{page} has no heading {heading!r}. Its headings: "
                              + ", ".join(h for h, _, _ in sections(text) if h))
        return "\n".join(text.splitlines()[start:])
    kind = next((k for k, short in KINDS.items() if short == prefix), None)
    if kind is None:
        raise LookupError("a ref starts with guide:, docs:, pkg:, mod:, flow:, fn: or app:")
    name, _, file = rest.partition("/")
    item = next((i for i in catalog() if i["kind"] == kind and i["name"] == name), None)
    if item is None:
        raise LookupError(f"no {kind} {name!r}. Use tb_search({name!r}).")
    if kind == "function":
        return f"{signature(item)}\n{item.get('desc') or ''}\nmod: mod:{item['mod']}  callable: {item['callable']}" \
               + (f" ({item.get('reason')})" if not item["callable"] else "")
    if kind == "flow" or kind == "app":
        path = Path(item["path"]) if item.get("path") else None
        return path.read_text(encoding="utf-8") if path else f"{item['title']}\n{item.get('desc') or ''}"
    return _mod(item, file)


def _mod(item: dict, file: str) -> str:
    from toolboxv2.tb_core.localUI import catalog as C
    places = C.files(item)
    if file:
        if file not in places:
            raise LookupError(f"mod:{item['name']} has no file {file!r}. Files: {', '.join(places)}")
        return places[file].read_text(encoding="utf-8")
    fns = [i for i in catalog() if i["kind"] == "function" and i["mod"] == item["name"]]
    return "\n".join([f"# {item['name']} ({item['source']})", item.get("desc") or item.get("reason") or "", "",
                      f"files (read with mod:{item['name']}/<file>): {', '.join(places)}", "", "functions:",
                      *(f"- {signature(f)} – {f.get('desc') or ''}" for f in fns)])


def pages(text: str) -> list:
    """Cut at line ends; a single longer line is cut hard."""
    out, now = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > PAGE:
            out, now, line = [*out, *([now] if now else []), line[:PAGE]], "", line[PAGE:]
        if len(now) + len(line) > PAGE:
            out, now = [*out, now], ""
        now += line
    return [*out, now] if now or not out else out
