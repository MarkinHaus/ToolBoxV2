"""web_search: Perplexity over OpenRouter, without it the free search. Replaced are only the provider and the free search."""
import os
import unittest
from unittest import mock

from toolboxv2.mods.isaa.base.llm_router.router import CompletionRouter
from toolboxv2.mods.isaa.extras import adapter
from toolboxv2.mods.isaa.extras.web_helper import web_search as ws

FOUND = [{"title": "TITEL", "url": "https://example.com", "content": "INHALT"}]


class WebSearch(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.asked, self.free = [], []
        for p in (mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}), mock.patch.object(CompletionRouter, "complete", self.complete),
                  mock.patch.object(ws, "_web_search", lambda *a: self.free)):
            p.start()
            self.addCleanup(p.stop)
        self.answer = "ANTWORT"

    async def complete(self, *, model, messages, **kw):
        self.asked.append(model)
        if isinstance(self.answer, Exception):
            raise self.answer
        return mock.Mock(content=self.answer)

    async def test_the_answer_of_the_provider(self):
        self.assertEqual("ANTWORT", await ws.web_search("frage"))
        self.assertEqual(1, len(self.asked))

    async def test_without_the_provider_the_free_search(self):
        self.free, self.answer = FOUND, RuntimeError("KAPUTT")
        out = await ws.web_search("frage")
        for text in ("TITEL", "https://example.com", "INHALT"):
            self.assertIn(text, out)
        self.asked.clear()
        with mock.patch.dict(os.environ):
            del os.environ["OPENROUTER_API_KEY"]
            self.assertIn("TITEL", await ws.web_search("frage"))
        self.assertEqual([], self.asked)

    async def test_when_nothing_works_it_says_why(self):
        self.answer = RuntimeError("KAPUTT")
        self.assertRegex(await ws.web_search("frage"), "❌.*KAPUTT")

    async def test_the_adapter_reaches_the_provider(self):
        self.assertEqual("ANTWORT", await adapter.litellm_complete("frage", model_name="openrouter/x/y"))
        self.answer = RuntimeError("KAPUTT")
        self.assertEqual("", await adapter.llm_complete(model="openrouter/x/y", messages=[]))


if __name__ == "__main__":
    unittest.main()
