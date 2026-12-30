"""`tb workers` mit echten Prozessen: eigene App, eigener TB_HOME, der Manager als Kindprozess."""
import json
import os
import signal
import subprocess
import sys
import time
import unittest

from toolboxv2.tb_web.tests._helpers import REPO_ROOT, WebCase, environment, free_port, http

APP = '''
import asyncio, os
from toolboxv2.tb_web import FastTB
app = FastTB("Eigene")
@app.get("/pid", auth=False)
def pid(): return {"pid": os.getpid(), "stand": open(os.environ["TB_HOME"] + "/stand").read()}
@app.background("lang")
async def lang(run, s):
    await asyncio.sleep(s)
    return os.getpid()
@app.post("/start", auth=False)
def start(s=1): return {"id": app.runs.start("lang", s=s).id}
@app.get("/lauf/{id}", auth=False)
def lauf(id): r = app.runs.get(id); return {"status": r.status, "result": r.result}
'''
PLAIN = '''
from toolboxv2.tb_web import FastTB
app = FastTB("Ohne Aufgaben")
@app.get("/", auth=False)
def index(): return "da"
'''


def alive(pid) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@unittest.skipUnless(sys.platform == "linux", "zaehlt Prozesse ueber /proc")
class WorkersCase(WebCase):
    WEB, BACKGROUND, APP_CODE = 2, {"min": 0, "max": 2}, APP

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.port, cls.ui, cls.api = free_port(), free_port(), free_port()
        cls.home = cls.make_home(
            "workers", workers={"http": [{"port": cls.port, "workers": cls.WEB, "host": "127.0.0.1"}],
                                "background": cls.BACKGROUND},
            services={"manager": {"live_ui_port": cls.ui, "web_ui_port": cls.api, "restart_delay": 0,
                                  "health_check_interval": 1}})
        (cls.home / "stand").write_text("1")
        (cls.tmp / "meine_app.py").write_text(cls.APP_CODE)
        cls.env = {**environment(cls.home), "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{cls.tmp}"}
        cls.log = open(cls.tmp / "manager.log", "w+")
        cls.addClassCleanup(cls.log.close)
        cls.manager = subprocess.Popen(
            [sys.executable, "-m", "toolboxv2.utils.clis.cli_worker_manager", "start", "--app", "meine_app:app"],
            cwd=cls.tmp, env=cls.env, stdout=cls.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        cls.addClassCleanup(lambda: (cls.manager.kill(), cls.manager.wait(10)))

    def tb(self, *args, code=0):
        got = subprocess.run([sys.executable, "-m", "toolboxv2.utils.clis.cli_worker_manager", *args], cwd=self.tmp,
                             env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(got.returncode, code, got.stdout + got.stderr)
        return got.stdout

    def status(self):
        text = self.tb("status", "--json")
        return json.loads(text[text.index("{"):])

    def workers(self, kind, healthy=True):
        return [w for w in self.status()["workers"].values()
                if w["worker_type"] == kind and (w["healthy"] or not healthy)]

    def ready(self, kind, n):
        def enough():
            f = self.home / ".info" / "tb_workers.json"
            state = json.loads(f.read_text()) if f.exists() and f.stat().st_size else {}
            if state.get("pid") != self.manager.pid:
                return None
            got = self.workers(kind)
            return got if len(got) == n else None
        try:
            return self.until(enough, 45, f"{n} x {kind}")
        except AssertionError as e:
            self.log.flush()
            raise AssertionError(f"{e}\n{(self.tmp / 'manager.log').read_text()[-4000:]}") from None


class LifeTest(WorkersCase):

    def test_1_status_and_state_file(self):
        web = self.ready("web", 2)
        self.assertEqual({w["port"] for w in web}, {self.port, self.port + 1})
        self.assertEqual({http(w["port"], "/pid").json["pid"] for w in web}, {w["pid"] for w in web})
        self.assertEqual((self.home / ".info" / "tb_workers.json").stat().st_mode & 0o777, 0o600)
        self.assertIn("web", self.tb("status"))
        self.assertIn("läuft bereits", self.tb("start"))            # kein zweiter Manager daneben

    def test_2_crashed_worker_comes_back_on_its_port(self):
        w = self.ready("web", 2)[0]
        os.kill(w["pid"], signal.SIGKILL)
        self.until(lambda: any(n["port"] == w["port"] and n["pid"] != w["pid"] for n in self.workers("web")), 30)

    def test_3_update_without_outage(self):
        old, uis = {w["pid"] for w in self.ready("web", 2)}, {w["pid"] for w in self.workers("ui", healthy=False)}
        (self.home / "stand").write_text("2")
        self.tb("update")
        seen, end = set(), time.monotonic() + 40
        while time.monotonic() < end and not seen >= {self.port, self.port + 1}:
            up = 0
            for port in (self.port, self.port + 1):
                try:
                    pid = http(port, "/pid", timeout=2).json["pid"]
                except OSError:
                    continue
                up += 1
                if pid not in old:
                    seen.add(port)
            self.assertGreaterEqual(up, 1, "kein Web-Worker antwortet")
            time.sleep(0.05)
        self.assertEqual(seen, {self.port, self.port + 1})
        self.assertEqual(len(self.ready("web", 2)), 2)
        self.until(lambda: (n := {w["pid"] for w in self.workers("ui", healthy=False)}) and not n & uis
                   and len(n) == len(uis), 45, "localUI ist auch neu")

    def test_4_background_worker_comes_when_there_is_work(self):
        self.ready("web", 2)
        self.assertEqual(self.workers("bg"), [])
        run = http(self.port, "/start", data={"s": 1}).json["id"]
        done = self.until(lambda: (r := http(self.port + 1, f"/lauf/{run}").json)["status"] == "fertig" and r, 45)
        self.assertIn(done["result"], [w["pid"] for w in self.workers("bg", healthy=False)])

    def test_5_one_ui_serves_and_the_other_takes_over(self):
        self.ready("ui", 2)
        def owner():
            try:
                return http(self.ui, "/health", timeout=3).json["pid"]
            except (OSError, KeyError, TypeError):
                return None
        first = self.until(owner, 45)
        os.kill(first, signal.SIGKILL)
        self.until(lambda: owner() not in (None, first), 45, "Uebernahme")

    def test_6_start_and_stop_one(self):
        self.ready("web", 2)
        new = json.loads((t := self.tb("worker-start", "-t", "web"))[t.index("{"):])["workers"][0]
        self.assertEqual(new["port"], self.port + 2)
        self.ready("web", 3)
        self.tb("worker-stop", "-w", new["worker_id"])
        self.assertFalse(alive(new["pid"]))
        self.tb("worker-stop", "-w", "gibtsnicht", code=1)

    def test_7_live_page_reaches_the_manager(self):
        self.ready("web", 2)
        got = http(self.port, "/live/mgr/status")
        self.assertEqual(got.status, 200, got.text)
        self.assertEqual(got.json["app"], "meine_app:app")
        self.assertNotIn("secret", got.text)

    def test_8_api_wants_the_secret(self):
        self.ready("web", 2)
        for path, data in (("/api/status", None), ("/api/workers", None), ("/api/scale", {"type": "web", "count": 0}),
                           ("/api/shutdown", {})):
            for head in ({}, {"X-Cluster-Secret": "geraten"}):
                self.assertEqual(http(self.api, path, data=data, headers=head).status, 403, path)
        self.assertEqual(len(self.ready("web", 2)), 2)

    def test_9_stop_ends_everything(self):
        pids = [w["pid"] for w in self.status()["workers"].values()]
        self.assertIn("Gestoppt", self.tb("stop"))
        self.assertEqual(self.manager.wait(20), 0)
        self.assertEqual([p for p in pids if alive(p)], [])
        self.assertFalse((self.home / ".info" / "tb_workers.json").exists())
        self.assertIn("Kein laufender Manager", self.tb("status", code=1))
        self.assertEqual(http(self.port, "/x", timeout=2).status if self._open(self.port) else None, None)

    @staticmethod
    def _open(port):
        import socket
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) == 0


class GiveUpTest(WorkersCase):
    WEB, BACKGROUND, APP_CODE = 1, {"min": 0, "max": 1}, "raise SystemExit(5)"

    def test_worker_that_always_ends_is_given_up(self):
        most = self.until(lambda: "giving up" in (self.tmp / "manager.log").read_text(), 100, "aufgegeben")
        self.assertTrue(most)
        got = self.workers("web", healthy=False)
        self.assertEqual([w["state"] for w in got], ["failed"])
        time.sleep(3)
        self.assertEqual([w["pid"] for w in self.workers("web", healthy=False)], [got[0]["pid"]])


class WatchTest(WebCase):
    """Einzelne Entscheidungen des Managers, mit echten Kindprozessen."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn()
        cls.p.do("""
            import os, subprocess, sys, time
            out = os.fdopen(os.dup(1), "w"); os.dup2(2, 1)      # die Kinder schreiben nicht in die Steuerung
            from toolboxv2.utils.clis import cli_worker_manager as cw
            from toolboxv2.tb_web import runs
            from toolboxv2.tb_web.settings import load
            m = cw.WorkerManager(load(), "toolboxv2.tb_web.tests._app:app")
            def child(kind, port=0):
                p = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
                w = cw.WorkerInfo(f"{kind.value}{p.pid}", kind, p, port, started_at=0)
                m._workers[w.worker_id] = w
                return w
        """)

    def test_worker_that_does_not_answer_is_killed(self):
        self.p.do(f"stumm = child(cw.WorkerType.WEB, {free_port()}); m._check(stumm); m._check(stumm)")
        self.assertIsNone(self.p("stumm.process.poll()"))
        self.p.do("m._check(stumm)")
        self.assertEqual(self.p("stumm.process.wait(5)"), -signal.SIGKILL)
        self.p.do("m._workers.clear()")

    def test_fewer_background_workers_when_they_are_idle(self):
        self.p.do("""
            eins, zwei = child(cw.WorkerType.BG), child(cw.WorkerType.BG)
            now = time.time()
            for w, frei in ((eins, 70), (zwei, 90)):
                runs._ns().set_json(f"w::{w.pid}", {"pid": w.pid, "busy": 0, "free_since": now - frei, "beat": now})
            m._scale_background()
        """)
        self.assertEqual(self.p("[w.pid == eins.pid for w in m._of(cw.WorkerType.BG)]"), [True])   # der laenger freie
        self.p.do("m._scale_background()")
        self.assertEqual(self.p("len(m._of(cw.WorkerType.BG))"), 1, "min bleibt")
        self.p.do("m._stop_processes()")

    def test_update_renews_background_workers(self):
        self.p.do("alt = m.start(cw.WorkerType.BG)")
        self.p.do("m.rolling_update()", timeout=60)
        self.assertIsNotNone(self.p("alt.process.poll()"))
        self.assertEqual(self.p("[w.process.poll() is None and w.pid != alt.pid for w in m._of(cw.WorkerType.BG)]"),
                         [True])
        self.p.do("m._stop_processes()", timeout=60)


class ManagerDiesTest(WorkersCase):
    WEB, BACKGROUND, APP_CODE = 1, {"min": 1, "max": 2}, PLAIN

    @staticmethod
    def _answers(port):
        try:
            return http(port, "/", timeout=2).status == 200
        except OSError:
            return False

    def test_nothing_survives_the_manager_and_no_bg_without_tasks(self):
        self.ready("web", 1)
        self.until(lambda: "has no background tasks" in (self.tmp / "manager.log").read_text()
                   or not self.workers("bg", healthy=False), 30)
        self.assertEqual(self.workers("bg", healthy=False), [])
        pids = [w["pid"] for w in self.status()["workers"].values()]
        self.assertEqual(len(pids), 3)

        import socket
        try:                                                        # somebody else has the next port
            other = socket.create_server(("127.0.0.1", self.port + 1))
            self.addCleanup(other.close)
        except OSError:                                             # really so already
            pass
        old = self.ready("web", 1)[0]
        self.tb("update")                                           # the only one: its successor comes first
        end = time.monotonic() + 45
        while (now := self.workers("web")) and [w["pid"] for w in now] == [old["pid"]] or len(now) != 1:
            self.assertTrue([w for w in now if self._answers(w["port"])], "kein Web-Worker antwortet")
            self.assertLess(time.monotonic(), end, "kein Nachfolger")
            time.sleep(0.1)
        self.assertEqual(now[0]["port"], self.port + 2)
        self.ready("ui", 2)
        pids = [w["pid"] for w in self.status()["workers"].values()]
        self.manager.kill()
        self.until(lambda: not any(alive(p) for p in pids), 20, "alle Worker beendet")
