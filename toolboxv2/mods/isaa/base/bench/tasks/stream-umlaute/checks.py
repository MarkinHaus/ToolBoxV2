import asyncio
import json

from bench_grade import check, equal, tests_green

TEXT = "Grüße, 日本 🎉 – fertig"


class Net:
    """Eine Anbieter-Antwort, die in genau diesen Stuecken ankommt."""
    status, headers = 200, {}

    def __init__(self, parts):
        self.parts, self.content = parts, self

    def post(self, *_, **__):
        return self

    async def iter_any(self):
        for p in self.parts:
            yield p

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


def events(*items):
    return "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in items)


def complete(adapter, raw):
    async def read(parts):
        return "".join([c.content or "" async for c in adapter.stream(
            Net(parts), "key", "model", [{"role": "user", "content": "x"}], None)])
    for size in (1, 2, 3, 5, 7, len(raw)):
        equal(TEXT, asyncio.run(read([raw[i:i + size] for i in range(0, len(raw), size)])))


@check("openai")
def openai():
    from toolboxv2.mods.isaa.base.llm_router.adapters.openai_compat import OpenAICompatAdapter
    raw = events({"choices": [{"index": 0, "delta": {"content": TEXT}}]}) + "data: [DONE]\n\n"
    complete(OpenAICompatAdapter("http://127.0.0.1"), raw.encode())


@check("anthropic")
def anthropic():
    from toolboxv2.mods.isaa.base.llm_router.adapters.anthropic import AnthropicAdapter
    raw = events({"type": "message_start", "message": {"usage": {"input_tokens": 1}}},
                 {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                 {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": TEXT}},
                 {"type": "message_stop"})
    complete(AnthropicAdapter(), raw.encode())


@check("tests", timeout=600)
def tests():
    d, a, r = "toolboxv2/tests/test_isaa/test_base/", "test_adapters.py", "test_llm_router.py"
    red_at_start = (f"{a}::TestSetupDefaultAdapters::test_ollama_always_registered",
                    f"{a}::TestSetupDefaultAdapters::test_registers_only_available_providers",
                    f"{r}::TestRouter::test_resolve_unknown_fallback", f"{r}::TestModelInfo::test_ctx_limit_known",
                    f"{r}::TestModelInfo::test_ctx_limit_unknown_default", f"{r}::TestModelInfo::test_ctx_limit_wildcard")
    tests_green(d + a, d + r, *(x for t in red_at_start for x in ("--deselect", d + t)))
