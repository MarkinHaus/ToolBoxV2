"""Load one own app and call its pages, in a process of its own (own_apps.check).

The last line of the output is the result as JSON.
"""
import asyncio
import io
import json
import logging
import os
import re
import sys
import traceback

from ..lang import T

PAGE_S = 15             # what a request gets in the UI, too
_LINK = re.compile(r"""(?:\b(?:href|src|action|poster)\s*=\s*|\b(?:fetch|EventSource|WebSocket)\s*\(\s*|\burl\(\s*)["'`]?"""
                   r"""(/(?!/)[^"'`\s)>]*)|location\.host\b[^/\n]{0,8}(/[^"'`\s]*)""")


def where(e: BaseException, folder: str) -> str:
    """Type, text and the line in the app where it happened."""
    if isinstance(e, SyntaxError) and e.lineno:
        return f"{type(e).__name__}: {e.msg} ({os.path.basename(e.filename or '')}:{e.lineno})"
    at = [f for f in traceback.extract_tb(e.__traceback__) if f.filename.startswith(folder)]
    return f"{type(e).__name__}: {e}" + (f" ({os.path.relpath(at[-1].filename, folder)}:{at[-1].lineno})" if at else "")


def absolute_links(folder, app) -> tuple:
    """-> (errors, warnings): addresses that leave /apps/<name>/ although the app means itself."""
    from pathlib import Path
    own = {r.path.split("{")[0].rstrip("/") for r in [*app._routes, *app._ws_routes]} | {p for p, _ in app._static_mounts}
    own.discard("")
    errors, warnings = [], []
    for f in sorted(Path(folder).rglob("*")):
        if f.suffix not in (".py", ".html", ".js", ".css") or "node_modules" in f.parts or f.stat().st_size > 1_000_000:
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for m in _LINK.finditer(line):
                link, at = m[1] or m[2], f"{f.relative_to(folder).as_posix()}:{n}"
                path = re.split(r"[?#$]", link)[0]
                if path == "/":
                    warnings.append(T("{0}: / führt zur Oberfläche, die Startseite der App ist ./", at))
                elif any(path.rstrip("/") == o or path.startswith(o + "/") for o in own):
                    errors.append(T("{0}: {1} zeigt aus der App heraus. Ohne / am Anfang schreiben: {2}", at, link, link[1:]))
    return errors, warnings


async def call(handler, path: str, prefix: str):
    """Text of what is wrong with a page, else None."""
    from toolboxv2.tb_web.request import parse_request
    from toolboxv2.tb_web.session import SessionData
    request = parse_request({"REQUEST_METHOD": "GET", "PATH_INFO": path, "QUERY_STRING": "", "REMOTE_ADDR": "127.0.0.1",
                             "HTTP_HOST": "127.0.0.1", "SERVER_NAME": "127.0.0.1", "SERVER_PORT": "80",
                             "HTTP_ACCEPT": "text/html", "wsgi.input": io.BytesIO(), "tb.session": SessionData()})
    try:
        status, headers, body = await asyncio.wait_for(handler.handle_request(request), PAGE_S)
    except asyncio.TimeoutError:
        return T("keine Antwort nach {0} s", PAGE_S)
    target = headers.get("Location", "")
    if status in (301, 302, 303, 307, 308) and target.startswith("/") and not target.startswith((prefix, "/web/")):
        return T("leitet auf {0} um, das liegt außerhalb der App. Ohne / am Anfang schreiben", target)
    if status >= 500:
        text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
        return f"{status}: {text[:300]}"
    return None


async def check(name: str) -> dict:
    import inspect

    from toolboxv2.tb_web import FastTB
    from toolboxv2.tb_web.fasttb_handler import FastTBHandler, _inject_style

    from . import own_apps
    folder = str(own_apps.folder() / name)
    out = {"errors": [], "warnings": [], "title": name, "pages": []}
    try:
        app, _ = own_apps.load(name)
    except own_apps.Problem as e:
        return {**out, "errors": [str(e)]}
    except (Exception, SystemExit) as e:
        return {**out, "errors": [where(e, folder)]}
    out["title"] = app.title
    if not any(r.path == "/" and r.method == "GET" for r in app._routes):
        out["errors"].append(T("Es fehlt die Startseite: @app.get(\"/\")"))
    errors, out["warnings"] = absolute_links(folder, app)
    out["errors"] += errors

    raised = []

    class Catch(logging.Handler):
        def emit(self, record):
            if record.exc_info and record.exc_info[1]:
                raised.append(record.exc_info[1])
    logging.getLogger().addHandler(catch := Catch())
    from toolboxv2.tb_web import request as web_request
    web_request.logger.addHandler(catch)

    owner, prefix = FastTB("check"), own_apps.PREFIX + name
    owner.mount_app(app, prefix, name, contained=True, local_only=True)
    handler = FastTBHandler(owner)
    _inject_style.set(False)    # the look comes from the UI around it, its files need not be built here
    for r in app._routes:
        needs = [p for k, p in inspect.signature(getattr(r.handler, "__wrapped__", r.handler)).parameters.items()
                 if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                 and k not in ("self", "request", "session") and getattr(p.annotation, "__name__", "") not in ("ParsedRequest", "SessionData")]
        if r.method != "GET" or r.param_names or needs:
            continue  # only a caller knows its values
        raised.clear()
        wrong = await call(handler, prefix + r.path, prefix + "/")
        if wrong:
            out["errors"].append(f"GET {r.path}: " + (where(raised[-1], folder) if raised else wrong))
        out["pages"].append(r.path)
    return out


async def main() -> None:
    try:
        found = await check(sys.argv[1])
    except Exception as e:
        traceback.print_exc()
        found = {"errors": [f"{type(e).__name__}: {e}"], "warnings": []}
    sys.stdout.flush()
    print("\n" + json.dumps(found, ensure_ascii=False), flush=True)
    os._exit(0)  # threads and pages that hang do not hold the check


if __name__ == "__main__":
    asyncio.run(main())
