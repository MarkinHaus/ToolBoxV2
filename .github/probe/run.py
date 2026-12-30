import subprocess, sys, time, re, os, tempfile, json
sys.path.insert(0, "."); 
def foot(pid):
    out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
    return (re.search(r"Footprint: ([\d.]+ \w+)", out) or [0, "?"])[1], out
def opened(pid):
    p = subprocess.run(["osascript", "-e", f'''tell application "System Events" to tell (first process whose unix id is {pid})
click menu bar item 1 of menu bar (count menu bars)
end tell'''], capture_output=True, text=True, timeout=30)
    time.sleep(2); subprocess.run(["osascript", "-e", 'tell application "System Events" to key code 53'], capture_output=True, timeout=30); time.sleep(3)
    return p.stderr.strip()
KINDS = ["bare", "psutil", "objc", "foundation", "appkit", "pil", "pystray", "native_app", "native_text", "native_image", "pystray_icon", "ctypes", "ctypes_psutil"]
def one(name, cmd, env=None, menu=False, dump=False):
    p = subprocess.Popen(cmd, env={**os.environ, **(env or {})}, stdout=subprocess.DEVNULL)
    time.sleep(8); a, out = foot(p.pid); rss = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip()
    line = f"RESULT {name:22} alive={p.poll() is None} footprint={a} rss={int(rss or 0)//1024} MB"
    if menu:
        err = opened(p.pid); b, out2 = foot(p.pid); time.sleep(20); line += f" opened={b} later={foot(p.pid)[0]} {err}"
        if dump: print(out2, flush=True)
    print(line, flush=True)
    if dump: print(out, flush=True); print(subprocess.run(["vmmap", "-summary", str(p.pid)], capture_output=True, text=True).stdout[-6000:], flush=True)
    p.kill(); p.wait()
for k in KINDS:
    one(k, [sys.executable, ".github/probe/child.py", k], menu=k in ("native_image", "pystray_icon", "ctypes_psutil"), dump=k in ("native_image", "ctypes_psutil"))
one("ctypes nanozone=0", [sys.executable, ".github/probe/child.py", "ctypes_psutil"], {"MallocNanoZone": "0"}, menu=True)
