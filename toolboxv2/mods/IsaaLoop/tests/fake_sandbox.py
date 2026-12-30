"""Stands in for the server of the AIO sandbox image: the part of its HTTP API that isaa uses, stdlib only.

fake_sandbox.py <port> <folder> [address]: /work is <folder>/work in commands and paths (no replacing with <folder> = /)."""
import json
import os
import subprocess
import sys
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PORT, ROOT = int(sys.argv[1]), sys.argv[2].rstrip("/")
ADDRESS = sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1"
Path(f"{ROOT}/work").mkdir(exist_ok=True)


def inside(text):
    return text.replace("/work/", f"{ROOT}/work/") if ROOT and ROOT not in text else text


def outside(text):
    return text.replace(f"{ROOT}/work", "/work") if ROOT else text


def shell(b):
    cwd = inside((b.get("exec_dir") or "/work") + "/")
    try:
        p = subprocess.run(["bash", "-c", inside(b["command"])], cwd=cwd if os.path.isdir(cwd) else f"{ROOT}/work",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=b.get("timeout") or 600)
        out, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = e.stdout or b"", None
    return {"session_id": b.get("id") or "x", "command": b["command"], "exit_code": code,
            "status": "running" if code is None else "completed", "output": outside(out.decode(errors="replace"))}


def edit(b):
    p, cmd = Path(inside(b["path"])), b["command"]
    old = p.read_text() if p.is_file() else None
    new = old
    if cmd == "create":
        p.parent.mkdir(parents=True, exist_ok=True)
        new = b["file_text"]
    elif cmd == "str_replace":
        if old is None or old.count(b["old_str"]) != 1:
            raise ValueError("old_str must occur exactly once")
        new = old.replace(b["old_str"], b.get("new_str") or "")
    elif cmd != "view":
        raise ValueError(f"fake sandbox does not know {cmd}")
    if new != old:
        p.write_text(new)
    return {"output": new if cmd == "view" else "ok", "path": b["path"], "prev_exist": old is not None}


def write(b):
    p = Path(inside(b["file"]))
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a" if b.get("append") else "w") as f:
        f.write(inside(b["content"]) if p.name.endswith(".cmd.sh") else b["content"])    # a script of the shell
    return {"file": b["file"], "bytes_written": len(b["content"])}


def code(b):
    p = subprocess.run([sys.executable, "-c", b["code"]], cwd=inside((b.get("cwd") or "/work") + "/"),
                       capture_output=True, text=True, timeout=b.get("timeout") or 60)
    return {"kernel_name": "python3", "session_id": "x", "status": "ok" if p.returncode == 0 else "error",
            "execution_count": 1, "code": b["code"], "msg_id": "x",
            "outputs": [{"output_type": "stream", "name": "stdout", "text": p.stdout + p.stderr}]}


POST = {"/v1/shell/exec": shell, "/v1/file/write": write, "/v1/file/str_replace_editor": edit,
        "/v1/jupyter/execute": code,
        "/v1/shell/sessions/create": lambda b: {"session_id": b.get("id") or "x", "working_dir": "/work"},
        "/v1/file/read": lambda b: {"file": b["file"], "content": Path(inside(b["file"])).read_text()}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, status, data, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def answer(self, fn):
        try:
            self.send(200, json.dumps({"success": True, "message": "ok", "data": fn()}).encode())
        except Exception as e:                                          # the caller sees it as an HTTP error
            self.send(500, json.dumps({"success": False, "message": f"{type(e).__name__}: {e}"}).encode())

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/v1/sandbox":
            return self.send(200, json.dumps({"home_dir": "/work", "version": "fake"}).encode())
        if url.path == "/v1/file/download":
            p = Path(inside(parse_qs(url.query)["path"][0]))
            if p.is_file():
                return self.send(200, p.read_bytes(), "application/octet-stream")
        self.send(404, b'{"message": "not found"}')

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path = urlsplit(self.path).path
        if path == "/v1/file/upload":
            head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
            parts = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                     for p in BytesParser().parsebytes(head + raw).get_payload()}

            def upload():
                p = Path(inside(parts["path"].decode()))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(parts["file"])
                return {"file_path": str(p), "file_size": len(parts["file"]), "success": True}
            return self.answer(upload)
        if path not in POST:
            return self.send(404, b'{"message": "fake sandbox does not know this path"}')
        self.answer(lambda: POST[path](json.loads(raw)))


ThreadingHTTPServer((ADDRESS, PORT), H).serve_forever()
