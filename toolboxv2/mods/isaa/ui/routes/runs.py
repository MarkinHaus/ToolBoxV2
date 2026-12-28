"""Agent runs in the background worker: they go on when the browser closes and survive a restart."""
from toolboxv2.mods.isaa import agent_run
from toolboxv2.tb_web import runs


def _look(run) -> dict:
    return {"id": run.id, "status": run.status, "text": run.text, "result": run.result, "error": run.error}


def register(app, ctx):
    agent_run.register(ctx["isaa"])

    def own(session, run_id):
        try:
            run = runs.get(run_id)
        except KeyError:
            return None
        return run if run.user == (session.user_id if session and session.is_authenticated else "") else None    # 404, not 403: tells nothing

    @app.post("/api/agent_runs")
    async def start(request):
        body = request.json_data or {}
        if not body.get("text"):
            return 400, {"error": "text is missing"}
        return _look(runs.start(agent_run.NAME, agent=body.get("agent") or "self", text=str(body["text"]),
                                session=str(body.get("session") or "default")))

    @app.post("/api/chats/{chat_id}/to_background")
    async def to_background(chat_id: str):
        try:
            return _look(await ctx["bridge"].to_background(chat_id))
        except (KeyError, RuntimeError) as e:
            return 409, {"error": str(e.args[0])}

    @app.post("/api/agent_runs/{run_id}/take_back")
    async def take_back(run_id: str, session):
        run = own(session, run_id)
        if not run:
            return 404, {"error": "no such run"}
        try:
            await agent_run.take_back(await ctx["bridge"].agent(run.args["agent"]), run)
        except RuntimeError as e:
            return 409, {"error": str(e)}
        return _look(run)

    @app.get("/api/agent_runs/{run_id}")
    async def look(run_id: str, session):
        run = own(session, run_id)
        return _look(run) if run else (404, {"error": "no such run"})

    @app.post("/api/agent_runs/{run_id}/{action}")
    async def act(run_id: str, action: str, session):
        run = own(session, run_id)
        if not run or action not in ("cancel", "pause", "resume"):
            return 404, {"error": "no such run or action"}
        getattr(run, action)()
        return _look(run)
