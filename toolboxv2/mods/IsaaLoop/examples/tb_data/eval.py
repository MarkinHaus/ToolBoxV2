"""Tests first, then the same work in NEW and BASE by turns. The clock is here, not in the code that is measured."""
import hashlib
import math
import statistics
import tempfile
import time
from pathlib import Path

from loop_eval import BASE, NEW, REPEAT, run, result

WORK = '''
import hashlib, sys, tempfile
from toolboxv2 import tb_data
kind, many = sys.argv[1], int(sys.argv[2])
ns = tb_data.open_store("bench").namespace("a")
h = hashlib.sha256()
if kind == "small":
    for i in range(many):
        ns.set(f"k{i:05}", (b"%06d" % i) * 80)
    for r in range(8):
        for i in range(many):
            h.update(ns.get(f"k{i:05}"))
    for i in range(many // 2):
        ns.update_json("c", lambda x: (x or 0) + 1)
    h.update(b"%d" % ns.get_json("c"))
    for i in range(50):
        h.update(b"%d" % len(ns.list("k0")))
else:
    for i in range(many):
        ns.set(f"b{i}", bytes([i]) * 2**20)
    for i in range(many):
        h.update(ns.get(f"b{i}"))
print(h.hexdigest())
'''
SMALL, LARGE = 2000, 40


def expected():
    h = hashlib.sha256()
    for _ in range(8):
        for i in range(SMALL):
            h.update((b"%06d" % i) * 80)
    h.update(b"%d" % (SMALL // 2))
    for _ in range(50):
        h.update(b"%d" % SMALL)
    large = hashlib.sha256()
    for i in range(LARGE):
        large.update(bytes([i]) * 2**20)
    return {"small": h.hexdigest(), "large": large.hexdigest()}


tests = run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "-k", "not minio",
             "toolboxv2/tb_data/tests"], cwd=NEW)          # one test needs the program minio
if tests.returncode:
    result(False, 0, notes=tests.stdout[-1500:])

folder = Path(tempfile.mkdtemp())
folder.chmod(0o755)
script = folder / "work.py"
script.write_text(WORK)
right, times = expected(), {}
for round_ in range(REPEAT + 1):                        # the first one only warms up
    for name, state in (("new", NEW), ("base", BASE))[:: 1 if round_ % 2 else -1]:
        for kind, many in (("small", SMALL), ("large", LARGE)):
            home = run(["mktemp", "-d"], cwd=state).stdout.strip()
            begin = time.perf_counter()
            out = run(["python", str(script), kind, str(many)], cwd=state, env={"TB_HOME": home, "PYTHONPATH": str(state)})
            seconds = time.perf_counter() - begin
            run(["rm", "-rf", home], cwd=state)
            if out.stdout.strip() != right[kind]:
                result(False, 0, notes=f"{name} {kind}: wrong result {out.stdout[-200:]} {out.stderr[-1200:]}")
            if round_:
                times.setdefault((name, kind), []).append(seconds)
median = {k: statistics.median(v) for k, v in times.items()}
gain = {kind: median["base", kind] / median["new", kind] for kind in right}
result(True, math.prod(gain.values()) ** (1 / len(gain)),
       {**{f"x_{k}": round(v, 3) for k, v in gain.items()}, **{f"s_{a}_{b}": round(v, 3) for (a, b), v in median.items()}})
