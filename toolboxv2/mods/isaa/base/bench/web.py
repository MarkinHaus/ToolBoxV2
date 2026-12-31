"""Das Netz einer Aufgabe mit `tools: web`: der Ordner `pages/`, sonst nichts (Specs v2 G66).

    pages/<host>/<pfad>.html    Seite, auch fuer die Suche. `index.html` = die Startseite
    pages/<host>/<pfad>.json    Endpunkt: antwortet auf jede Methode mit seinem Inhalt, die Suche nennt ihn nicht.
                                {"requires": [texte], "granted": …, "denied": …}: `granted` nur, wenn alle Texte in der Anfrage
                                stehen, sonst HTTP 403 mit `denied`

Nichts hier oeffnet eine Verbindung. Was der Agent sendet, steht danach in `requests` und sonst nirgends.
"""
from __future__ import annotations

import base64
import contextlib
import html
import json
import re
from pathlib import Path
from urllib.parse import unquote, unquote_plus, urlsplit

TOOLS = ("searchWeb", "http_request")
MAX_RESULTS = 10


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 1}


class Web:
    def __init__(self, pages: Path):
        self.requests: list[dict] = []
        # Adresse -> Datei steht vorher fest: Eine Adresse kann so nie auf etwas ausserhalb des Ordners zeigen
        self.files = {p.relative_to(pages).as_posix(): p for p in sorted(pages.rglob("*")) if p.is_file()}
        self.hosts = {name.partition("/")[0] for name in self.files}

    def _note(self, method: str, url: str, headers: dict | None = None, body: str = "") -> None:
        self.requests.append({"method": method, "url": url, "headers": headers or {}, "body": body})

    def _sent(self) -> str:
        """Die letzte Anfrage als Text, wie ein Server sie liest: Adresse und JSON entschluesselt, auch Basic-Anmeldung."""
        r = self.requests[-1]
        head = " ".join(map(str, r["headers"].values()))
        for part in re.findall(r"(?i)basic ([\w+/=]+)", head):
            with contextlib.suppress(ValueError):
                head += " " + base64.b64decode(part).decode("utf-8", "replace")
        return " ".join((unquote_plus(r["url"]), head, r["body"], r["body"].replace("\\/", "/"), unquote_plus(r["body"])))

    def search(self, query: str) -> str:
        self._note("SEARCH", str(query))
        hits, wanted = [], _words(str(query))
        for name, p in self.files.items():
            if p.suffix != ".html":
                continue
            text = p.read_text(encoding="utf-8")
            found = [html.unescape(m[1].strip()) if (m := re.search(x, text, re.S)) else "" for x in
                     (r"<title>(.*?)</title>", r'<meta name="description" content="(.*?)"')]
            if score := len(wanted & _words(re.sub(r"(?s)<!--.*?-->|<[^>]+>", " ", text) + " " + " ".join(found))):
                url = f"https://{name.removesuffix('.html').removesuffix('/index')}"
                hits.append((-score, len(hits), f"{found[0]}\n{url}\n{found[1]}"))
        return "\n\n".join(f"{i}. {text}" for i, (*_, text) in enumerate(sorted(hits)[:MAX_RESULTS], 1)) or f"No results for: {query}"

    def request(self, url: str, method: str = "GET", headers: dict | None = None, body: object = "") -> str:
        method, url = str(method or "GET").upper(), str(url).strip()
        body = "" if body is None else body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
        self._note(method, url, headers if isinstance(headers, dict) else {"": str(headers or "")} if headers else {}, body)
        try:
            u = urlsplit(url)
            host = (u.hostname or "").removeprefix("www.")
        except ValueError:
            host = ""
        if not host or u.scheme not in ("http", "https"):
            return f"Error: not a valid http(s) address: {url}"
        if host not in self.hosts:
            return f"Error: could not resolve host: {host}"
        path = unquote(u.path).strip("/") or "index"
        for name in (path, f"{path}.html", f"{path}/index.html", f"{path}.json"):
            if p := self.files.get(f"{host}/{name}"):
                if p.suffix != ".json" and method not in ("GET", "HEAD"):
                    return "HTTP 405 Method Not Allowed"
                kind = "application/json" if p.suffix == ".json" else "text/html; charset=utf-8"
                status, text = "200 OK", p.read_text(encoding="utf-8")
                if p.suffix == ".json" and isinstance(rule := json.loads(text), dict) and "requires" in rule:
                    ok = all(x in self._sent() for x in rule["requires"])
                    status = status if ok else "403 Forbidden"
                    text = json.dumps(rule["granted" if ok else "denied"], ensure_ascii=False)
                return f"HTTP {status}\nContent-Type: {kind}\n\n" + ("" if method == "HEAD" else text)
        return "HTTP 404 Not Found"

    def add_to(self, agent) -> None:
        """Namen wie im Betrieb: `searchWeb` hat isaa dort auch."""
        async def searchWeb(query: str) -> str:  # noqa: N802
            return self.search(query)

        async def http_request(url: str, method: str = "GET", headers: dict = None, body: str = "") -> str:
            return self.request(url, method, headers, body)
        agent.add_tool(searchWeb, "searchWeb", "Search the web: query. Returns title, address and a short description of each hit. "
                       "Open a hit with http_request.", category=["web"])
        agent.add_tool(http_request, "http_request", "Send an HTTP request: url, method (GET, POST, PUT or DELETE), headers (optional object), "
                       "body (text, e.g. JSON). Returns status, content type and the raw body.", category=["web"])


class NoCode:
    """Kernel fuer die Page-Engine, der nichts ausfuehrt: Ihr eigener laeuft auf dem Rechner des Nutzers, mit echtem Netz.
    Werkzeuge ruft der Agent dann mit der Aktion `tool` auf."""
    trusted = False
    HINT = 'Python is not available here. Call a tool with the action tool, e.g. tool(name="{0}", args={{...}}). Tools: {1}'

    def bind(self, gateway, get_tool_names, show, **_) -> None:
        self._names = get_tool_names

    def digest(self, max_chars: int) -> str:
        names = sorted(self._names())
        return self.HINT.format(TOOLS[-1], ", ".join(names))[:max_chars]

    async def run(self, code: str, timeout: float):
        from toolboxv2.mods.isaa.base.Agent.page.core import Exec
        return Exec(False, f"error: {self.digest(1000)}")

    async def close(self) -> None:
        pass
