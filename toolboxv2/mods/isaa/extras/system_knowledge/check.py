"""Load one mod the way the ToolBox does, in a process of its own, and say what is wrong with it.

Started by ``tools.check_mod`` as ``python -m …check <Mod> [function] [json arguments]``; the last line is the result as
JSON. The mod may crash, hang or leave the process: the agent that asked keeps running.
"""
import asyncio
import importlib
import json
import sys
import traceback


def _error(e: BaseException, path: str) -> str:
    """Type, text and the line inside the mod where it happened."""
    at = [f for f in traceback.extract_tb(e.__traceback__) if f.filename.startswith(path)]
    if isinstance(e, SyntaxError) and e.lineno:
        return f"{type(e).__name__}: {e.msg} (line {e.lineno})"
    return f"{type(e).__name__}: {e}" + (f" ({at[-1].filename[len(path):].strip('/')} line {at[-1].lineno})" if at else "")


async def check(name: str, function: str, args: dict) -> dict:
    from pathlib import Path

    from toolboxv2 import get_app, mods
    from toolboxv2.tb_core.localUI import catalog as C
    from toolboxv2.utils.system.code_paths import link_mods
    cat = C.load()
    item = C.find(cat, "mod", name)
    if item is None:
        other = next((i for i in cat["items"] if i.get("load") == name), None)
        if other:
            return {"path": other["path"], "errors": [f"Name in the file is {other['mod']!r}, it has to be {name!r} like the file"]}
        return {"errors": [f"no mod {name!r}"]}
    app = get_app("check_mod")
    link_mods(mods)
    main = Path(item["path"])
    folder = str(main.parent if main.name == "__init__.py" else main)
    out = {"path": item["path"], "errors": [], "functions": [], "result": None}
    if item.get("reason"):
        return {**out, "errors": [item["reason"]]}
    try:
        importlib.import_module("toolboxv2.mods." + item["load"])  # shows the real error, app.get_mod hides it
    except (Exception, SystemExit) as e:
        return {**out, "errors": [_error(e, folder)]}
    await app.a_load_mod(item["load"]) if hasattr(app, "a_load_mod") else app.get_mod(item["load"])
    known = app.functions.get(name) or {}
    if not known:
        out["errors"].append(f"no exported function under the name {name!r}: pass mod_name=Name to every @export")
    out["functions"] = sorted(k for k, v in known.items() if isinstance(v, dict) and callable(v.get("func")))
    # The start functions run when the mod is loaded; app.get_mod only logs their errors.
    for key, entry in known.items():
        if isinstance(entry, dict) and entry.get("initial") and callable(entry.get("func")):
            r = await app.a_run_any((name, key), get_results=True)
            if r is not None and hasattr(r, "is_error") and r.is_error():
                out["errors"].append(f"start function {key}: {r.info.help_text or r.info.exec_code}")
    if function:
        if function not in known:
            out["errors"].append(f"no function {function!r}")
        else:
            r = await app.a_run_any((name, function), get_results=True, kwargs_=args)
            value = r.get() if hasattr(r, "get") and hasattr(r, "is_error") else r
            if hasattr(r, "is_error") and r.is_error():
                out["errors"].append(f"{function}: {r.info.help_text or value}")
            out["result"] = str(value)[:2000]
    return out


if __name__ == "__main__":
    wanted = [*sys.argv[1:], "", ""]
    try:
        found = asyncio.run(check(wanted[0], wanted[1], json.loads(wanted[2] or "{}")))
    except Exception as e:
        found = {"errors": [f"{type(e).__name__}: {e}"]}
    print("\n" + json.dumps(found, ensure_ascii=False), flush=True)
    import os
    os._exit(0)  # threads a mod left behind do not hold the check
