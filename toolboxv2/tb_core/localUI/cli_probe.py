"""Child process: reads the real argparse definitions of all `tb` commands.

Every runner is started like `tb <name> -h`, but parse_args() only hands over its parser.
Nothing can happen on the way there: empty TB_HOME, no network, no subprocess, no input.
Runners without a reachable ArgumentParser are not started at all.

Output, one JSON per line: {"name", "parser" | null, "doc", "help", "feature"}; name "" is `tb` itself.
"""
import argparse
import ast
import asyncio
import dis
import importlib
import importlib.util
import inspect
import json
import os
import socket
import subprocess
import sys
import textwrap
import webbrowser


class _Got(BaseException):
    """Carries the parser out of the runner; no `except Exception` on the way swallows it."""


def describe(parser):
    """argparse parser as plain data. Subparsers become `commands`."""
    fields, commands, dest = [], {}, None
    groups = {id(a): g.title for g in parser._action_groups for a in g._group_actions}
    exclusive = {id(a): n for n, g in enumerate(parser._mutually_exclusive_groups) for a in g._group_actions}
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            dest = {"dest": a.dest, "required": bool(a.required)}
            help_of = {c.dest: c.help for c in a._choices_actions}
            seen = {}  # aliases point to the same parser
            for name, sub in a.choices.items():
                if id(sub) not in seen:
                    seen[id(sub)] = name
                    commands[name] = {**describe(sub), "help": help_of.get(name) or sub.description or ""}
            continue
        if isinstance(a, (argparse._HelpAction, argparse._VersionAction)) or a.help == argparse.SUPPRESS:
            continue
        flag = a.nargs == 0
        kind = ("bool" if flag else "choice" if a.choices else
                {int: "int", float: "float"}.get(a.type, "text"))
        default = a.default if isinstance(a.default, (str, int, float, bool, type(None))) else None
        try:
            text = a.help % {**vars(a), "prog": parser.prog} if a.help else ""
        except (KeyError, ValueError, TypeError):
            text = a.help
        fields.append({"dest": a.dest, "flags": list(a.option_strings), "kind": kind, "help": text,
                       "default": default if default != argparse.SUPPRESS else None,
                       "choices": [str(c) for c in a.choices] if a.choices else None,
                       "many": a.nargs in ("*", "+", argparse.REMAINDER) or isinstance(a.nargs, int) and a.nargs > 1,
                       "required": bool(a.required) and a.nargs not in ("*", "?"),
                       "metavar": a.metavar if isinstance(a.metavar, str) else None,
                       "group": groups.get(id(a)) or "", "exclusive": exclusive.get(id(a))})
    return {"help": parser.description or "", "fields": fields, "commands": commands, "sub": dest}


def _targets(fn):
    """(module, function name) the runner starts: itself, or what a small wrapper imports."""
    yield sys.modules.get(fn.__module__), fn.__name__, fn
    names = [i.argval for i in dis.get_instructions(fn) if i.opname == "IMPORT_NAME"]
    names += [c for c in fn.__code__.co_consts if isinstance(c, str) and c.startswith("toolboxv2.")]
    wanted = [n for n in fn.__code__.co_names] + [
        x for c in fn.__code__.co_consts if isinstance(c, tuple) for x in c if isinstance(x, str)]
    for name in names:
        try:
            module = importlib.import_module(name if name.startswith("toolboxv2") else "toolboxv2." + name)
        except ImportError:
            continue
        for attr in wanted:
            if inspect.isfunction(getattr(module, attr, None)):
                yield module, attr, getattr(module, attr)


def _builds_parser(fn):
    """True if fn, or a function of its module that it calls, creates an ArgumentParser."""
    try:
        own = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        tree = ast.parse(inspect.getsource(sys.modules[fn.__module__]))
    except (OSError, TypeError, SyntaxError, KeyError):
        return False
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    todo, seen = [own], set()
    while todo:
        for node in ast.walk(todo.pop()):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name == "ArgumentParser" or name.endswith("ArgumentParser"):
                return True
            if name in defs and name not in seen:
                seen.add(name)
                todo.append(defs[name])
    return False


def _capture(call):
    def parse(self, *a, **k):
        raise _Got(self)
    argparse.ArgumentParser.parse_args = argparse.ArgumentParser.parse_known_args = parse
    try:
        result = call()
        if asyncio.iscoroutine(result):
            asyncio.run(result)
    except _Got as got:
        return got.args[0]
    except BaseException as e:  # a runner may exit or fail in the empty environment: no form then
        print(f"cli_probe: {type(e).__name__}: {e}", file=sys.stderr)
    return None


def _refuse(*a, **k):
    raise OSError("not available while reading the command definitions")


def _requirements(cli):
    """{runner: feature}: asks the CLI's own guard with every feature switched off."""
    web, enabled = cli._WEB_AVAILABLE, cli._feature_enabled
    cli._WEB_AVAILABLE, cli._feature_enabled = False, lambda name: False
    try:
        guarded = cli._build_guarded_runners({})
    finally:
        cli._WEB_AVAILABLE, cli._feature_enabled = web, enabled
    return {name: next((c.cell_contents for c in fn.__closure__ or () if isinstance(c.cell_contents, str)), "")
            for name, fn in guarded.items()}


def _runners(cli):
    """All commands without their feature guard, plus the ones that run before the app starts."""
    guard, cli._build_guarded_runners = cli._build_guarded_runners, lambda runner: runner
    try:
        runners = {k: f for k, f in cli.runner_setup().items() if callable(f)}
    finally:
        cli._build_guarded_runners = guard
    for name in getattr(cli, "EARLY_RUNNERS", ()):
        if name not in runners and importlib.util.find_spec(f"toolboxv2.tb_{name}") is not None:
            runners[name] = importlib.import_module(f"toolboxv2.tb_{name}.cli").main
    return runners


def main():
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever a runner prints goes to stderr
    import toolboxv2.__main__ as cli
    requires, runners = _requirements(cli), _runners(cli)
    helps = {n: h for c in getattr(cli, "CATEGORIES", {}).values() for n, h in c["runners"].items()}
    # Hard exits (os._exit in guards and wrappers) must not end the reader.
    os._exit = lambda code=0: _refuse()
    socket.socket.connect = socket.socket.bind = _refuse
    subprocess.Popen.__init__ = _refuse
    webbrowser.open = _refuse
    sys.stdin = open(os.devnull)
    for name, fn in {"": cli.parse_args, **runners}.items():
        targets = [(cli, "parse_args", fn)] if not name else list(_targets(fn))
        docs = [d for m, _, t in targets for d in (inspect.getdoc(t), m is not cli and inspect.getdoc(m)) if d]
        parser = None
        if any(_builds_parser(t) for _, _, t in targets):
            sys.argv = [f"tb {name}", "-h"] if name else ["tb"]
            parser = _capture(fn)
        out.write(json.dumps({"name": name, "parser": parser and describe(parser), "doc": max(docs, key=len, default=""),
                              "help": helps.get(name, ""), "feature": requires.get(name)}) + "\n")
        out.flush()
    out.close()
