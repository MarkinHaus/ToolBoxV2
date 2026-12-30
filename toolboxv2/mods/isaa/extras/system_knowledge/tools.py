"""The tools behind the switch ``system_knowledge``: look up for everybody, create only for the main agent.

Mistakes come back as text, like in tb_core/localUI/flow_tools.py.
"""
import asyncio
import functools
import inspect
import json
import os
import sys
from pathlib import Path

from toolboxv2.tb_core.localUI import flow_tools, own_apps
from toolboxv2.tb_core.localUI.service import Files, Problem

from . import TOPICS, guide, search

CATEGORY = ["toolbox"]
CHECK_S = 60
# "workflow" and "minimal_flow" of the ModManager are flows: create_flow makes those.
TEMPLATES = ("basic", "hybrid", "async_service", "api_endpoint", "websocket")
_CREATES = ("create_flow", "edit_flow")


def tb_guide(topic: str) -> str:
    if topic not in TOPICS:
        return f"No guide {topic!r}. There are: {', '.join(TOPICS)}. For anything else use tb_search."
    return guide(topic)


async def tb_search(query: str, kind: str = "") -> str:
    kinds = ("docs", *search.KINDS)
    if kind and kind not in kinds:
        return f"kind is empty or one of: {', '.join(kinds)}"

    def look():
        if kind == "docs":
            return search.search_docs(query, 10)
        if kind:
            return search.search_catalog(query, kind, 12)
        return search.search_docs(query, 6) + search.search_catalog(query, "", 5)
    hits = await asyncio.to_thread(look)
    if not hits:
        return "No hits. Try fewer or other words, German or English."
    return "\n".join(f"{ref}\n  {title}" + (f"\n  {text}" if text else "") for ref, title, text in hits)


async def tb_read(ref: str, page: int = 1) -> str:
    try:
        parts = search.pages(await asyncio.to_thread(search.read, ref))
    except LookupError as e:
        return f"Error: {e}"
    page = max(1, int(page))
    if page > len(parts):
        return f"Error: {ref} has {len(parts)} pages."
    more = f"\n\n[page {page} of {len(parts)}, next: tb_read({ref!r}, {page + 1})]" if page < len(parts) else ""
    return parts[page - 1] + more


async def create_mod(name: str, template: str = "basic", description: str = "") -> str:
    if template not in TEMPLATES:
        return f"Error: template is one of: {', '.join(TEMPLATES)}. For an automation use create_flow."
    from toolboxv2 import get_app
    try:
        path = await Files(get_app("isaa.create_mod").prefix).new_mod(name, template, description)
    except Problem as e:
        return f"Error: {e}"
    folder = str(Path(path).parent if Path(path).is_file() else path)
    return (f"Created {path} from the template {template!r}. To edit it: vfs_mount({folder!r}, '/{name}'), then write "
            f"the file under /{name}/ with vfs_shell; it is saved to disk. Then call check_mod({name!r}).")


async def check_mod(name: str, function: str = "", args: str = "") -> str:
    try:
        given = json.loads(args) if args else {}
    except ValueError as e:
        return f"Error: args is no JSON: {e}"
    if not isinstance(given, dict):
        return 'Error: args is a JSON object: {"parameter": value}'
    from toolboxv2.tb_manifest import home
    from toolboxv2.utils.system.code_paths import PACKAGE
    env = {**os.environ, "TB_HOME": str(home()), "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": os.pathsep.join(p for p in (str(PACKAGE.parent), os.environ.get("PYTHONPATH")) if p)}
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", __package__ + ".check", name, function, json.dumps(given), env=env,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out = (await asyncio.wait_for(proc.communicate(), CHECK_S))[0].decode("utf-8", "replace")
    except asyncio.TimeoutError:
        return f"Error: {name} did not finish within {CHECK_S} s: something blocks while loading or in {function or 'a start function'}."
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    try:
        found = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return f"Error: {name} ended the process (exit code {proc.returncode}). Last output:\n{out[-1500:]}"
    lines = [f"{'PROBLEMS' if found['errors'] else 'OK'}: {name}", *(f"- {e}" for e in found["errors"])]
    if found.get("functions"):
        lines.append("functions: " + ", ".join(found["functions"]))
    if found.get("result") is not None and function:
        lines.append(f"{function} returned: {found['result']}")
    if found.get("path"):
        lines.append(f"file: {found['path']}")
    return "\n".join(lines)


async def create_app(name: str, title: str = "") -> str:
    try:
        path = await asyncio.to_thread(own_apps.create, name, title)
    except Problem as e:
        return f"Error: {e}"
    return (f"Created {path} with app.py and static/index.html. To edit it: vfs_mount({str(path)!r}, '/{name}'), then "
            f"write the files under /{name}/ with vfs_shell. Then call publish_app({name!r}).")


async def publish_app(name: str) -> str:
    try:
        r = await asyncio.to_thread(own_apps.publish, name)
    except Problem as e:
        return f"Error: {e}"
    if not r["ok"]:
        return "\n".join([f"NOT PUBLISHED: {name}. A version that ran before keeps running.",
                          *(f"- {e}" for e in r["errors"])])
    lines = [f"OK: {name}, checked pages: {', '.join(r['pages'])}", *(f"- hint: {w}" for w in r["warnings"])]
    if r["url"]:
        lines.append(f"Give the user this link: [{r['title']}]({r['path']}) (full address: {r['url']})")
    else:
        lines.append(f"No UI is running now. When it starts, the app is at {r['path']}")
    return "\n".join(lines)


async def unpublish_app(name: str) -> str:
    try:
        was = await asyncio.to_thread(own_apps.unpublish, name)
    except (Problem, OSError) as e:
        return f"Error: {e}"
    return (f"{name} is out of the UI. Its files stay in {own_apps.folder() / name}." if was
            else f"{name} was not published.")


def _main_only(func):
    """Sub-agents look things up; what is created or changed is the main agent's to decide."""
    @functools.wraps(func)
    async def guarded(*args, **kwargs):
        from toolboxv2.mods.isaa.base.Agent.sub_agent import current_sub
        if current_sub.get() is not None:
            return "Error: a sub-agent can only look up. Report what should be created; the main agent does it."
        result = func(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result
    return guarded


@functools.lru_cache(1)
def get_tools() -> tuple:
    """(function, name, description, categories), built once."""
    own = [
        (tb_guide, "tb_guide", f"Short how-to for the ToolBox. topic: {' | '.join(TOPICS)}"),
        (tb_search, "tb_search", "Search ToolBox docs, functions, mods, flows and apps, German or English. Returns refs "
                                 "for tb_read. kind: empty = all, or docs | function | mod | flow | app"),
        (tb_read, "tb_read", "Read a ref from tb_search page by page: a doc page or section, a mod with its functions, "
                             "the source of a mod file (mod:<Name>/<file>) or of a flow"),
        (_main_only(create_mod), "create_mod",
         f"Create a new mod in the user's TB_HOME from a template: {' | '.join(TEMPLATES)}. Never overwrites"),
        (_main_only(check_mod), "check_mod",
         "Load a mod in a process of its own and report errors and functions; with function and args (JSON object) "
         "also call that function"),
        (_main_only(create_app), "create_app",
         "Create a small web app (FastTB) of the user in TB_HOME/apps. name: small letters, digits, _. Never overwrites"),
        (_main_only(publish_app), "publish_app",
         "Check a web app of TB_HOME/apps in a process of its own and mount it in the running UI at /apps/<name>/; "
         "call it again after every change. Returns errors or the link for the user"),
        (_main_only(unpublish_app), "unpublish_app", "Take a web app out of the UI; its files stay"),
    ]
    flows = [(_main_only(f) if name in _CREATES else f, name, desc, cat)
             for f, name, desc, cat in flow_tools.get_tools()]
    return (*((f, name, desc, CATEGORY) for f, name, desc in own), *((f, n, d, [*CATEGORY, *c]) for f, n, d, c in flows))
