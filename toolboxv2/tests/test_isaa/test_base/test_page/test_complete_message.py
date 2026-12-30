"""Page-Engine mit Ollama: a_run_llm_completion schaltet dort das Streaming ab und liefert die fertige Nachricht."""
import asyncio
import unittest
from types import SimpleNamespace

from toolboxv2.mods.isaa.base.Agent.page.isaa import FlowAgentLLM


def reply(content, tool_calls):
    class Agent:
        async def a_run_llm_completion(self, **_):
            return SimpleNamespace(content=content, tool_calls=tool_calls)

    async def collect():
        return [c async for c in FlowAgentLLM(Agent()).stream([], [])]
    parts = asyncio.run(collect())
    text = "".join(p for p in parts if isinstance(p, str))
    return text, [(c.name, c.args) for p in parts if not isinstance(p, str) for c in p.calls]


class CompleteMessageTest(unittest.TestCase):

    def test_text_and_tool_calls_arrive_once(self):
        call = SimpleNamespace(id="1", function=SimpleNamespace(name="look", arguments='{"id": 3}'))
        for content, calls, expected in (("Hallo", None, ("Hallo", [])), ("Hallo", [call], ("Hallo", [("look", {"id": 3})])),
                                         (None, [call], ("", [("look", {"id": 3})])), (None, None, ("", []))):
            with self.subTest(content=content, calls=bool(calls)):
                self.assertEqual(expected, reply(content, calls))


if __name__ == "__main__":
    unittest.main()
