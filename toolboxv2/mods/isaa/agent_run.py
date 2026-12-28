"""An agent run as background work (tb_web runs): start it, hand a running one over, take it back.

    run = runs.start(NAME, agent="self", text="...", session="chat-1")      # any process
    run = await hand_over(agent, run_id, session, task)                     # one that is going on in this process
    await take_back(agent, run)                                             # a paused one goes on here

The state is the checkpoint of the engine after every iteration, so another worker goes on where the
last one stopped. An iteration that was cut off by a crash runs again.
"""
import asyncio
import json

from toolboxv2.tb_web import runs

NAME = "isaa_agent"


def register(isaa, parallel: int = 2) -> None:
    async def agent_run(run, agent, text, session):
        engine_agent = await isaa.get_agent(agent)
        engine = engine_agent._get_execution_engine()
        start = (run.state or {}).get("ctx")
        if start:
            got = await engine.resume_from_checkpoint(start, stream=True)
            if isinstance(got, str):
                raise RuntimeError(got)
            stream = got[0](got[1])
            run_id = got[1].run_id
        else:
            stream, run_id = engine_agent.a_stream(query=text, session_id=session), None
        answer, iteration = "", None
        try:
            async for chunk in stream:
                kind = chunk.get("type", "")
                run_id = chunk.get("run_id") or run_id or engine._session_last_run.get(session)
                if kind == "iteration_start" and chunk.get("iter") != iteration:
                    iteration = chunk.get("iter")
                    if run_id and (now := engine_agent.get_execution_state(run_id)):
                        run.save({"ctx": _plain(now)})
                    run.progress(0.0, f"Schritt {iteration}")
                elif kind == "tool_start":
                    run.progress(0.0, f"Schritt {iteration}: {chunk.get('name', '')}")
                elif kind == "error":
                    raise RuntimeError(chunk.get("error") or "agent run failed")
                elif kind in ("final_answer", "done"):
                    answer = chunk.get("answer") or chunk.get("final_answer") or answer
        except BaseException:
            if run_id:                              # paused, cancelled or lost: this process lets go of it
                await engine.cancel(run_id)
            raise
        finally:
            await stream.aclose()
        return {"answer": answer, "run_id": run_id or ""}

    runs.register(NAME, agent_run, parallel=parallel)


async def hand_over(agent, run_id: str, session: str, stream_ended) -> "runs.Run":
    """Stop the running execution here; a background worker goes on from its checkpoint.
    stream_ended: the task that reads the stream. Only when it is over is the checkpoint complete."""
    if await agent.pause_execution(run_id) is None:
        raise KeyError(f"no running execution {run_id!r}")
    await asyncio.wait({stream_ended})
    checkpoint = agent.get_execution_state(run_id)
    if checkpoint is None or checkpoint["status"] != "paused":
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
