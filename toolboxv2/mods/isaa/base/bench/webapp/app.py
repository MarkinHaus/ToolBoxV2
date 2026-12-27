"""Web-UI des Bench: Laeufe starten, live zusehen, von Hand bewerten, Berichte laden. Nur dieser Rechner."""
from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import zipfile
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import llm, paths
from toolboxv2.mods.isaa.base.bench.adapters import BUILTIN, adapter_names, check_target
from toolboxv2.mods.isaa.base.bench.dashboard import Dashboard, render
from toolboxv2.mods.isaa.base.bench.judge import Judge
from toolboxv2.mods.isaa.base.bench.loader import _load_yaml, is_suite, load_tasks_checked, task_files
from toolboxv2.mods.isaa.base.bench.review import apply_verdicts, judge_open, review_items
from toolboxv2.mods.isaa.base.bench.runs import RUNNING, WAITING, RunManager, ctrl_c, safe_name

PORT = 8791


def _task_sets() -> dict[str, Path]:
    return {"paket": paths.PKG_TASKS, "eigene": paths.own_tasks_dir()}


def _suites(task_dir: Path) -> dict[str, Path]:
    out = {}
    for f in task_files(task_dir):
        d = _load_yaml(f)
        if is_suite(d):
            out[d["id"]] = f
    return out


def _describe_tasks(d: Path) -> dict:
    if not d.is_dir():
        return {"count": 0, "suites": [], "path": str(d), "error": ""}
    try:
        return {"count": len(load_tasks_checked(d)), "suites": list(_suites(d)), "path": str(d), "error": ""}
    except Exception as e:  # kaputte Aufgabe: im UI zeigen, UI bleibt bedienbar
        return {"count": 0, "suites": [], "path": str(d), "error": str(e)}


def _adapters() -> list[dict]:
    out = []
    for name in adapter_names():
        why = ""
        if name not in BUILTIN:
            try:
                check_target(name, "")
            except ValueError as e:
                why = str(e)
        out.append({"name": name, "ok": not why, "why": why})
    return out


def _download(body: bytes, ctype: str, name: str):
    return 200, {"Content-Type": ctype, "Content-Disposition": f'attachment; filename="{name}"'}, body


def _guarded(fn):
    """Eingabefehler -> 400, unbekannter Lauf -> 404. Alles andere bleibt ein lauter 500."""
    import functools

    @functools.wraps(fn)
    async def wrapper(*a, **kw):
        try:
            return await fn(*a, **kw)
        except KeyError as e:
            return 404, {"error": f"gibt es nicht: {e.args[0]}"}
        except (ValueError, OSError) as e:
            return 400, {"error": str(e)}
    return wrapper


def _background(work, state: dict) -> None:
    """Laenger als eine Anfrage: eigener Thread. Ein Fehler steht mit Grund in `state`."""
    def run():
        try:
            asyncio.run(work())
        except Exception as e:
            from toolboxv2 import get_logger
            get_logger().exception("isaa bench: Arbeit im Hintergrund fehlgeschlagen")
            state["error"] = f"{type(e).__name__}: {e}"
        finally:
            state["running"] = False
    threading.Thread(target=run, daemon=True).start()


def build_app(manager: RunManager | None = None):
    from toolboxv2.utils.workers.fast_tb import FastTB
    app = FastTB(title="isaa bench")
    app.inject_style = False
    app.hot_reload = False
    m = app.bench = manager or RunManager()
    review_lock = threading.Lock()
    calib = {"running": False, "done": 0, "total": 0, "error": "", "profile": None}
    judging: dict[str, dict] = {}  # Lauf -> Fortschritt des Judge beim Nachholen

    @app.get("/")
    async def index():
        return 200, {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}, \
            render("index.html").encode()

    @app.get("/api/config")
    @_guarded
    async def config():
        profile = paths.load_judge_profile()
        return {"adapters": _adapters(), "providers": llm.known_providers(),
                "tasks": {k: _describe_tasks(d) for k, d in _task_sets().items()},
                "judge": {"chain": Judge().models, "profile": profile.to_dict() if profile else None},
                "models": list(dict.fromkeys(filter(None, (os.getenv(k) for k in (
                    "FASTMODEL", "COMPLEXMODEL", "BLITZMODEL", "SUMMARYMODEL")))))}

    @app.get("/api/runs")
    @_guarded
    async def runs():
        return {"runs": m.list()}

    @app.post("/api/runs")
    @_guarded
    async def start(request):
        d = request.json_data
        if not isinstance(d, dict):
            raise ValueError("JSON-Objekt erwartet")
        models = {}
        for x in d.get("models") or []:
            mid, model = (str(x.get(k) or "").strip() for k in ("id", "model"))
            if not mid or not model or mid in models:
                raise ValueError(f"Modell ohne Namen oder doppelt: {x}")
            models[mid] = model
        task_dir = _task_sets().get(d.get("tasks") or "paket")
        if task_dir is None:
            raise ValueError("Aufgaben: 'paket' oder 'eigene'")
        suite = ""
        if d.get("suite"):
            suite = _suites(task_dir).get(d["suite"])
            if suite is None:
                raise ValueError(f"Suite '{d['suite']}' gibt es nicht")
        rid = m.create(models, [str(a) for a in d.get("adapters") or []], task_dir, suite,
                       [str(x) for x in d.get("modalities") or ["text"]], float(d.get("timeout") or 120))
        m.tick()
        return {"id": rid}

    @app.get("/api/runs/{run_id}")
    @_guarded
    async def status(run_id: str):
        return m.status(run_id)

    @app.post("/api/runs/{run_id}/cancel")
    @_guarded
    async def cancel(run_id: str):
        m.cancel(run_id)
        return m.status(run_id)

    @app.get("/api/runs/{run_id}/review")
    @_guarded
    async def review(run_id: str, alle: str = ""):
        return {"items": review_items(m.report_paths(run_id), alle=alle == "1"),
                "judge": judging.get(run_id) or {"running": False, "done": 0, "total": 0, "error": "", "model": ""}}

    @app.post("/api/runs/{run_id}/review")
    @_guarded
    async def verdict(run_id: str, request):
        d = request.json_data or {}
        if "passed" not in d:
            raise ValueError("passed fehlt")
        reports = m.report_paths(run_id)
        with review_lock:
            return {"saved": apply_verdicts(reports, {str(d.get("token")): d["passed"]})}

    @app.post("/api/runs/{run_id}/judge")
    @_guarded
    async def judge(run_id: str, request):
        """Judge auf offene Checks ansetzen: `tokens` oder alle. {"stop": true} beendet nach der laufenden Frage."""
        d = request.json_data or {}
        busy = (judging.get(run_id) or {}).get("running")
        if d.get("stop"):
            if busy:
                judging[run_id]["stop"] = True
            return {"ok": True}
        if m.status(run_id)["status"] in (WAITING, RUNNING):
            raise ValueError("Der Lauf ist noch nicht fertig")
        reports, tokens = m.report_paths(run_id), d.get("tokens")
        with review_lock:
            if (judging.get(run_id) or {}).get("running"):
                raise ValueError("Der Judge arbeitet schon an diesem Lauf")
            state = judging[run_id] = {"running": True, "done": 0, "total": 0, "error": "", "model": ""}

        _background(lambda: judge_open(reports, tokens, state, review_lock), state)
        return {"ok": True}

    @app.get("/api/runs/{run_id}/log/{job_id}")
    @_guarded
    async def log(run_id: str, job_id: str):
        if job_id not in [j["job_id"] for j in m.status(run_id)["jobs"]]:
            raise KeyError(job_id)
        return 200, {"Content-Type": "text/plain; charset=utf-8"}, \
            m.log(m.run_dir(run_id) / "jobs" / job_id)[-200_000:].encode()

    def _html(run_id: str) -> bytes:
        reports = m.report_paths(run_id)
        if not reports:
            raise ValueError("Noch kein Bericht fertig")
        return Dashboard.generate([json.loads(p.read_text(encoding="utf-8")) for p in reports],
                                  f"Benchmark {run_id}").encode()

    @app.get("/api/runs/{run_id}/dashboard.html")
    @_guarded
    async def dashboard(run_id: str, laden: str = ""):
        if laden:
            return _download(_html(run_id), "text/html; charset=utf-8", f"bench-{run_id}.html")
        return 200, {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}, _html(run_id)

    @app.get("/api/compare.html")
    @_guarded
    async def compare(jobs: str = "", laden: str = ""):
        """Auftraege aus beliebigen Laeufen in einem Bericht: jobs=<lauf>/<auftrag>,…"""
        wanted = list(dict.fromkeys(x for x in jobs.split(",") if x))
        if len(wanted) < 2:
            raise ValueError("Zum Vergleichen mindestens zwei Berichte waehlen")
        picked = []
        for x in wanted:
            run_id, _, job_id = x.partition("/")
            path = {p.parent.name: p for p in m.report_paths(run_id)}.get(job_id)
            if path is None:
                raise KeyError(x)
            picked.append((run_id, json.loads(path.read_text(encoding="utf-8"))))
        names = [r["model"] for _, r in picked]
        for run_id, r in picked:
            if names.count(r["model"]) > 1:  # dasselbe Modell aus zwei Laeufen
                r["model"] += f" ({run_id})"
        html = Dashboard.generate([r for _, r in picked], f"Vergleich: {len(picked)} Berichte").encode()
        if laden:
            return _download(html, "text/html; charset=utf-8", "bench-vergleich.html")
        return 200, {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}, html

    @app.get("/api/runs/{run_id}/reports.zip")
    @_guarded
    async def reports_zip(run_id: str):
        buf = io.BytesIO()
        html = _html(run_id)
        jobs = {j["job_id"]: j for j in m.status(run_id)["jobs"]}
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("dashboard.html", html)
            for p in m.report_paths(run_id):
                job = jobs[p.parent.name]
                z.write(p, f"{safe_name(job['model_id'])}-{job['job_id'][:2]}.json")
        return _download(buf.getvalue(), "application/zip", f"bench-{run_id}.zip")

    @app.get("/api/calibrate")
    @_guarded
    async def calibration():
        return calib

    @app.post("/api/calibrate")
    @_guarded
    async def calibrate_judge():
        """Startet nur. FastTB beendet jede Anfrage nach 15 s, eine Kalibrierung darf laenger dauern."""
        from toolboxv2.mods.isaa.base.bench.calibrator import calibrate
        tasks = load_tasks_checked(paths.PKG_TASKS / "calibration")
        with review_lock:
            if calib["running"]:
                raise ValueError("Die Kalibrierung laeuft schon")
            calib.update(running=True, done=0, total=0, error="", profile=None)

        async def work():
            profile = await calibrate(tasks, on_progress=lambda done, total: calib.update(done=done, total=total))
            if not profile.unreachable:
                paths.save_judge_profile(profile)
            calib["profile"] = profile.to_dict()
        _background(work, calib)
        return calib

    return app


def local_only(handler, port: int):
    """Nur eigene Seiten, nur eigene Routen. Host-Pruefung gegen DNS-Rebinding, Origin gegen fremde Seiten."""
    wsgi = handler.as_wsgi_app(enable_ws=False)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def guarded(environ, start_response):
        origin = environ.get("HTTP_ORIGIN")
        if environ.get("HTTP_HOST", "").lower() not in hosts or \
                (origin and origin.lower() not in {f"http://{h}" for h in hosts}):
            code, msg = "403 Forbidden", b"nur von diesem Rechner"
        elif not handler.has_route(environ.get("PATH_INFO", "/"), environ.get("REQUEST_METHOD", "GET")):
            code, msg = "404 Not Found", b"gibt es nicht"
        else:
            return wsgi(environ, start_response)
        start_response(code, [("Content-Type", "text/plain; charset=utf-8"), ("Content-Length", str(len(msg)))])
        return [msg]
    return guarded


def _scheduler(m: RunManager, stop: threading.Event):
    from toolboxv2 import get_logger
    while not stop.wait(0.4):
        try:
            m.tick()
        except Exception:  # ein kaputter Lauf-Ordner darf die anderen Laeufe nicht anhalten
            get_logger().exception("isaa bench: Starten von Auftraegen fehlgeschlagen")
            stop.wait(5)


def serve(port: int = PORT) -> None:
    from waitress import serve as waitress_serve

    from toolboxv2.utils.workers.fast_tb_handler import FastTBHandler
    app = build_app()
    stop = threading.Event()
    threading.Thread(target=_scheduler, args=(app.bench, stop), daemon=True).start()
    print(f"  isaa bench: http://127.0.0.1:{port}  (Strg+C beendet die UI; laufende Aufträge laufen weiter)", flush=True)
    try:
        wsgi = local_only(FastTBHandler(app), port)
        with ctrl_c():
            waitress_serve(wsgi, host="127.0.0.1", port=port, threads=8, _quiet=True)
        print("  Beendet.", flush=True)
    finally:
        stop.set()
