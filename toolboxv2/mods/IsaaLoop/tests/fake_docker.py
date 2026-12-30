"""Stands in for the program `docker` (process border, testing_guide rule 2): no containers, no isolation.

`run -d` starts fake_sandbox.py on the published port, any other `run` executes the command as a normal process.
Container paths (from -v and --tmpfs) are replaced by host paths in the arguments and in -e values, so a
container program has to get its paths that way. Like the real one it passes on no variable of the caller.

$FAKE_DOCKER holds the state: calls.jsonl, images, containers/<name>.json; a file `broken` makes every run fail."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HOME = Path(os.environ["FAKE_DOCKER"])
BOXES, IMAGES = HOME / "containers", HOME / "images"
FLAGS = {"-d", "--detach", "--rm", "-i", "-t", "-it", "--init", "--read-only", "--privileged"}


def parse(args, flags=FLAGS):
    """[(option, value)], rest"""
    opts, args = [], list(args)
    while args and args[0].startswith("-") and args[0] != "-":
        a = args.pop(0)
        if a in flags:
            opts.append((a, ""))
        elif "=" in a:
            opts.append(tuple(a.split("=", 1)))
        else:
            opts.append((a, args.pop(0)))
    return opts, args


def fail(text, code=1):
    print(text, file=sys.stderr)
    sys.exit(code)


def values(opts, *names):
    return [v for k, v in opts if k in names]


def run(args):
    opts, (image, *cmd) = parse(args)
    if (HOME / "broken").exists():
        fail("docker: Cannot connect to the Docker daemon (fake)", 125)
    name = (values(opts, "--name") or [f"anon-{os.getpid()}"])[0]
    box = BOXES / f"{name}.json"
    if box.exists():
        fail(f'Conflict. The container name "/{name}" is already in use', 125)
    tmp = Path(tempfile.mkdtemp(dir=HOME))
    paths = {}
    for v in values(opts, "-v", "--volume"):
        host, inside = v.split(":")[:2]
        paths[inside] = host
    for v in values(opts, "--tmpfs"):
        folder = paths[v.split(":")[0]] = str(tmp / v.split(":")[0].strip("/").replace("/", "_"))
        os.mkdir(folder)

    def host(text):
        for inside in sorted(paths, key=len, reverse=True):
            if text == inside or text.startswith(inside + "/"):
                return paths[inside] + text[len(inside):]
        return text
    env = {"PATH": f"{HOME / 'inside'}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp), "LANG": "C.UTF-8"}
    env |= {k: host(v) for k, v in (e.split("=", 1) for e in values(opts, "-e", "--env"))}
    info = {"name": name, "image": image, "labels": values(opts, "-l", "--label"), "opts": opts}
    if values(opts, "-d", "--detach"):
        port = values(opts, "-p", "--publish")[0].split(":")[-2]
        p = subprocess.Popen([sys.executable, str(Path(__file__).with_name("fake_sandbox.py")), port, str(tmp)],
                             env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=(tmp / "err").open("w"))
        box.write_text(json.dumps(info | {"pid": p.pid, "port": port}))
        for _ in range(100):
            try:
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}/v1/sandbox")
                print(name)
                return
            except OSError:
                time.sleep(0.05)
        fail((tmp / "err").read_text(), 125)
    cwd = host((values(opts, "-w", "--workdir") or [str(tmp)])[0])
    cmd = [sys.executable if c in ("python", "python3") else host(c) for c in cmd]
    p = subprocess.Popen(cmd, env=env, cwd=cwd, start_new_session=True)
    box.write_text(json.dumps(info | {"pid": p.pid}))
    try:
        code = p.wait()
    finally:
        box.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(code if code >= 0 else 128 - code)


def remove(names):
    missing = []
    for name in names:
        box = BOXES / f"{name}.json"
        if not box.exists():
            missing.append(name)
            continue
        try:
            os.killpg(json.loads(box.read_text())["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
        box.unlink(missing_ok=True)
        print(name)
    if missing:
        fail(f"No such container: {missing}")


def main(args):
    for d in (BOXES, IMAGES):
        d.mkdir(parents=True, exist_ok=True)
    stdin = sys.stdin.read() if args[0] == "build" and args[-1] == "-" else ""
    with (HOME / "calls.jsonl").open("a") as f:
        f.write(json.dumps({"args": args, "stdin": stdin}) + "\n")
    cmd, rest = args[0], args[1:]
    image = lambda n: IMAGES / n.replace("/", "_").replace(":", "_")        # noqa: E731
    if cmd in ("info", "version"):
        print("fake")
    elif cmd == "pull":
        image(rest[-1]).touch()
    elif cmd == "image" and rest[0] == "inspect":
        if not image(rest[-1]).exists():
            fail(f"No such image: {rest[-1]}")
        print("[]")
    elif cmd == "build":
        opts, (context,) = parse(rest, {"-q", "--quiet", "--pull", "--no-cache"})
        if not stdin:
            stdin = Path((values(opts, "-f", "--file") or [Path(context) / "Dockerfile"])[0]).read_text()
        if "RUN false" in stdin:
            fail("ERROR: process \"/bin/sh -c false\" did not complete successfully: exit code: 1 (fake)")
        for tag in values(opts, "-t", "--tag"):
            image(tag).touch()
    elif cmd == "run":
        run(rest)
    elif cmd in ("inspect", "port"):
        box = BOXES / f"{rest[-1] if cmd == 'inspect' else rest[0]}.json"
        if not box.exists():
            fail("Error: No such object")
        print("running" if cmd == "inspect" else f"127.0.0.1:{json.loads(box.read_text())['port']}")
    elif cmd == "exec":
        pass                                                # only sets up /work, fake_sandbox has it
    elif cmd in ("rm", "stop", "kill"):
        remove([a for a in rest if not a.startswith("-")])
    elif cmd == "ps":
        opts, _ = parse([a for a in rest if a not in ("-a", "-q", "-aq", "-qa", "--all", "--quiet")])
        want = [v.split("=", 1)[1] for v in values(opts, "--filter", "-f") if v.startswith("label=")]
        for box in sorted(BOXES.glob("*.json")):
            labels = json.loads(box.read_text())["labels"]
            if all(any(x == w or x.split("=")[0] == w for x in labels) for w in want):
                print(box.stem)
    else:
        fail(f"fake docker does not know {args}", 125)


if __name__ == "__main__":
    main(sys.argv[1:])
