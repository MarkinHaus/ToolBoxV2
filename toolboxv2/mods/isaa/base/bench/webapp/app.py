"""Web-UI des Bench: Laeufe starten, live zusehen, Berichte vergleichen und laden. Nur dieser Rechner."""
from __future__ import annotations

import io
import json
import os
import threading
import zipfile
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import llm, own, paths, sandbox
from toolboxv2.mods.isaa.base.bench.adapters import BUILTIN, adapter_names, check_target
from toolboxv2.mods.isaa.base.bench.core import MAX_REPEAT, PROMPTS
from toolboxv2.mods.isaa.base.bench.dashboard import Dashboard, render
from toolboxv2.mods.isaa.base.bench.loader import load_tasks
from toolboxv2.mods.isaa.base.bench.runs import RunManager, ctrl_c, safe_name
from toolboxv2.tb_core.lang import T

PORT = 8791


def _task_sets() -> dict[str, Path]:
    return {"paket": paths.PKG_TASKS, "eigene": paths.own_tasks_dir()}


def _describe_tasks(d: Path) -> dict:
    out = {"tasks": [], "path": str(d), "error": ""}
    if d.is_dir() and any(d.iterdir()):
        try:
            out["tasks"] = [{"id": t.id, "level": t.level, "title": t.title, "title_en": t.title_en, "timeout": t.timeout,
                             "behavior": bool(t.behavior)}
                            for t in load_tasks(d)]
        except ValueError as e:     # kaputte Aufgabe: im UI zeigen, UI bleibt bedienbar
            out["error"] = str(e)
    return out


def _adapters() -> list[dict]:
    out = []
    for name in adapter_names():
        why = ""
        if name not in BUILTIN:
            try:
                check_target(name, "")
            except ValueError as e:
                why = str(e)
        out.append({"name": name, "ok": not why, "why": why, "local": name not in BUILTIN})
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
            return 404, {"error": T("{0} gibt es nicht", e.args[0])}
        except (ValueError, OSError) as e:
            return 400, {"error": str(e)}
    return wrapper


def build_app(manager: RunManager | None = None):
    from toolboxv2.tb_web import FastTB
    app = FastTB(title="isaa bench")
    app.inject_style = False
    app.hot_reload = False
    m = app.bench = manager or RunManager()

    @app.get("/")
    async def index():
        return 200, {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}, \
            render("index.html").encode()

    @app.get("/api/config")
    @_guarded
    async def config():
        why = sandbox.docker_problem()
        return {"adapters": _adapters(), "providers": llm.known_providers(),
                "tasks": {k: _describe_tasks(d) for k, d in _task_sets().items()},
                "guide": own.guide(), "max_repeat": MAX_REPEAT,
                "docker": {"ok": not why, "why": why},
                "agent": {"fast": os.getenv("FASTMODEL", ""), "complex": os.getenv("COMPLEXMODEL", "")},
                "models": list(dict.fromkeys(filter(None, (os.getenv(k) for k in (
                    "FASTMODEL", "COMPLEXMODEL", "BLITZMODEL", "SUMMARYMODEL")))))}

    @app.post("/api/tasks")
    @_guarded
    async def example_task():
        """Eine lauffaehige VFS-Aufgabe als Anfang."""
        return {"path": str(own.new_task(own.EXAMPLE, vfs=True))}

    @app.get("/api/runs")
    @_guarded
    async def runs():
        return {"runs": m.list()}

    @app.post("/api/runs")
    @_guarded
    async def start(request):
        d = request.json_data
        if not isinstance(d, dict):
            raise ValueError(T("JSON-Objekt erwartet"))
        models = {}
        for x in d.get("models") or []:
            mid, model = (str(x.get(k) or "").strip() for k in ("id", "model"))
            if not mid or not model or mid in models:
                raise ValueError(T("Modell ohne Namen oder doppelt: {0}", x))
            models[mid] = llm.join_models(model, str(x.get("complex") or "").strip())
        task_dir = _task_sets().get(d.get("tasks") or "paket")
        if task_dir is None:
            raise ValueError(T("Aufgaben: mitgeliefert (paket) oder eigene"))
        rid = m.create(models, [str(a) for a in d.get("adapters") or []], task_dir,
                       [str(x) for x in d.get("only") or []], d.get("timeout") or None, d.get("sandbox") or "docker",
                       PROMPTS if d.get("prompt") == "both" else [str(d.get("prompt") or "good")],
                       parallel=False if d.get("parallel") is False else None, repeat=d.get("repeat") or 1)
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

    @app.post("/api/runs/{run_id}/retry")
    @_guarded
    async def retry(run_id: str):
        m.retry(run_id)
        m.tick()
        return m.status(run_id)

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
            raise ValueError(T("Noch kein Bericht fertig"))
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
            raise ValueError(T("Zum Vergleichen mindestens zwei Berichte wählen"))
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
        html = Dashboard.generate([r for _, r in picked], T("Vergleich: {0} Berichte", len(picked))).encode()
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

    return app


def _scheduler(m: RunManager, stop: threading.Event):
    from toolboxv2 import get_logger
    while not stop.wait(0.4):
        try:
            m.tick()
        except Exception:  # ein kaputter Lauf-Ordner darf die anderen Laeufe nicht anhalten
            get_logger().exception("isaa bench: could not start jobs")
            stop.wait(5)


def serve(port: int = PORT) -> None:
    app = build_app()
    stop = threading.Event()
    threading.Thread(target=_scheduler, args=(app.bench, stop), daemon=True).start()
    print("  " + T("isaa bench: {0}  (Strg+C beendet die UI; laufende Aufträge laufen weiter)", f"http://127.0.0.1:{port}"),
          flush=True)
    try:
        with ctrl_c():                  # before the port opens: Ctrl+C has to work from the first moment
            # tb_web lets localhost in without login and checks host and origin itself
            app.serve(host="127.0.0.1", port=port, blocking=False, allow_specialist=False).run()
    except KeyboardInterrupt:
        print("  " + T("Beendet."), flush=True)
    finally:
        stop.set()
        app.close()
