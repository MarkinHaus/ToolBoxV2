"""A tool call that outlives its round: isaa hands out its tools as coroutines around a thread."""
import asyncio
import threading
import unittest

from toolboxv2.mods.IsaaLoop.agent import Agent


class Calls(unittest.TestCase):
    def test_the_round_knows_of_a_call_until_it_is_really_over(self):
        agent = Agent.__new__(Agent)
        agent.closed, agent.busy = False, set()
        go, ran = threading.Event(), []

        async def tool(**kw):                               # like ToolManager._ensure_async
            return await asyncio.to_thread(lambda: go.wait(10) and (ran.append(1) or kw["x"]))

        async def play():
            call = agent._threaded(tool)
            cut = asyncio.create_task(call(x=1))
            await asyncio.sleep(0.2)
            cut.cancel()
            await asyncio.wait({cut})
            held = len(agent.busy)                          # cut off, but its thread still works
            go.set()
            got = await call(x=2)
            agent.closed = True
            return held, got, await call(x=3)
        held, got, late = asyncio.run(play())
        self.assertEqual((1, 2, "Error: the round is over", [1, 1], set()), (held, got, late, ran, agent.busy))


if __name__ == "__main__":
    unittest.main()
