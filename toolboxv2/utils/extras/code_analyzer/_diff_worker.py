"""Child process of tb_analyze_diff: complexity (radon) and dead code (vulture) for a list of files.

Started by its path, not with -m: this way it does not import toolboxv2 and is there at once, also on Windows.
stdin:  {"files": [path, ...], "metrics": ["complexity", "dead_code"]}
stdout: {"results": {metric: {path: {"items": [...]} | {"error": reason}}}, "seconds": {metric: s}}
"""

import ast
import json
import sys
import time

import tb_analyze_static as static  # same folder


def _local_names(code: str) -> set[tuple[str, int]]:
    """(name, line) of parameters and variables that live inside a function: no other file can use them."""
    out = set()
    for fn in ast.walk(ast.parse(code)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        a = fn.args
        out |= {(x.arg, x.lineno) for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg) if x}
        stack, shared, found = list(fn.body) if isinstance(fn.body, list) else [], set(), set()
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                shared |= set(node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                found.add((node.id, node.lineno))
            elif isinstance(node, ast.ExceptHandler) and node.name:
                found.add((node.name, node.lineno))
            stack.extend(ast.iter_child_nodes(node))
        out |= {x for x in found if x[0] not in shared}
    return out


def _dead_code(code: str, path: str) -> list[dict]:
    items = static._analyze_dead_code(code, path)
    local = _local_names(code) if any(i["type"] == "variable" for i in items) else set()
    return [{**i, "local": i["type"] == "unreachable_code" or (i["name"], i["line"]) in local} for i in items]


def main() -> None:
    job = json.load(sys.stdin)
    run = {"complexity": ("radon", lambda code, path: static.function_blocks(code)), "dead_code": ("vulture", _dead_code)}
    results = {m: {} for m in job["metrics"]}
    seconds = {}
    for metric in job["metrics"]:
        package, check = run[metric]
        t0 = time.monotonic()
        for path in job["files"]:
            try:
                static._ensure_tool(package, install=False)
                results[metric][path] = {"items": check(static.read_source(path), path)}
            except Exception as e:  # goes into the report as "could not be checked"
                results[metric][path] = {"error": f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)}
        seconds[metric] = round(time.monotonic() - t0, 3)
    json.dump({"results": results, "seconds": seconds}, sys.stdout)


if __name__ == "__main__":
    main()
