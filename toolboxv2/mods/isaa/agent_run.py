"""An agent run as background work (tb_web runs): start it, hand a running one over, take it back.

    run = runs.start(NAME, agent="self", text="...", session="chat-1")      # any process
    run = await hand_over(agent, run_id, session, ended)                    # one that is going on in this process
    await take_back(agent, run)                                             # a paused one goes on here

The state is the checkpoint of the engine after every iteration, so another worker goes on where the
last one stopped. An iteration that was cut off by a crash runs again.
"""
import asyncio
import json
import threading

from toolboxv2.tb_web import runs

NAME = "isaa_agent"


def register(isaa, parallel: int = 2) -> None:
    busy: dict = {}         # (agent, session) -> lock: a second run would only talk to the first one

    async def work(run, agent, text, session):
        async with busy.setdefault((agent, session), asyncio.Lock()):
            engine_agent = await isaa.get_agent(agent)
            return await _go(run, engine_agent, text, session)

    async def agent_run(run, agent, text, session):
        # Agents hold locks and tasks, so all of them live on one loop.
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(work(run, agent, text, session), _loop()))

    runs.register(NAME, agent_run, parallel=parallel)


async def _go(run, agent, text, session) -> dict:
    engine = agent._get_execution_engine()
    start = (run.state or {}).get("ctx")
    if start:
        got = await engine.resume_from_checkpoint(start, stream=True)
        if isinstance(got, str):
            raise RuntimeError(got)
        stream, run_id = got[0](got[1]), got[1].run_id
    else:
        stream, run_id = agent.a_stream(query=text, session_id=session), None
    answer, iteration = "", None
    try:
        async for chunk in stream:
            kind = chunk.get("type", "")
            if chunk.get("is_sub"):
                continue
            run_id = chunk.get("run_id") or run_id          # only the engine names it: never that of another run
            if kind == "iteration_start" and chunk.get("iter") != iteration:
                iteration = chunk.get("iter")
                if run_id and (now := agent.get_execution_state(run_id)):
                    run.save({"ctx": _plain(now)})
                run.progress(0.0, f"Schritt {iteration}")
            elif kind == "tool_start":
                run.progress(0.0, f"Schritt {iteration}: {chunk.get('name', '')}")
            elif kind == "error":
                raise RuntimeError(chunk.get("error") or "agent run failed")
            elif kind in ("final_answer", "done"):
                answer = chunk.get("answer") or chunk.get("final_answer") or answer
                if kind == "done" and chunk.get("success") is False:
                    raise RuntimeError(answer or "agent run failed")
    except BaseException:
        if run_id:                              # paused, cancelled or lost: this process lets go of it
            await engine.cancel(run_id)
        raise
    finally:
        await stream.aclose()
    return {"answer": answer, "run_id": run_id or ""}


async def hand_over(agent, run_id: str, session: str, ended) -> "runs.Run":
    """Stop the running execution here; a background worker goes on from its checkpoint.
    ended: awaitable, how the stream ended ("paused", "done", ...). Only then is the checkpoint complete."""
    if await agent.pause_execution(run_id) is None:
        raise KeyError(f"no running execution {run_id!r}")
    how = await ended
    checkpoint = agent.get_execution_state(run_id)
    if how != "paused" or checkpoint is None:       # the last round was already on its way
        raise RuntimeError(f"execution {run_id} was over before it could be handed over")
    run = runs.adopt(NAME, {"ctx": _plain(checkpoint)}, agent=agent.amd.name, text="", session=session)
    await agent.cancel_execution(run_id)            # or the next message here would go on with it a second time
    return run


async def take_back(agent, run) -> str:
    """Put a paused run into this process. The next message in its session goes on with it."""
    if run.status != runs.PAUSED:
        raise RuntimeError(f"run {run.id} is {run.status}: call run.pause() and wait for {runs.PAUSED!r}")
    if not (run.state or {}).get("ctx"):
        raise RuntimeError(f"run {run.id} has no state yet: resume or cancel it")
    run_id = await agent._get_execution_engine().adopt_checkpoint(run.state["ctx"])
    run.cancel()
    return run_id


def _plain(checkpoint: dict) -> dict:
    return json.loads(json.dumps(checkpoint, default=str))


_the_loop, _loop_lock = None, threading.Lock()


def _loop() -> asyncio.AbstractEventLoop:
    global _the_loop
    with _loop_lock:
        if _the_loop is None:
            _the_loop = asyncio.new_event_loop()
            threading.Thread(target=_the_loop.run_forever, daemon=True, name="isaa-agent-runs").start()
    return _the_loop
