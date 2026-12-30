"""Factory for registering default provider adapters."""
from __future__ import annotations
import os

from ..router import CompletionRouter
from .openai_compat import OpenAICompatAdapter
from .zai import ZAIAdapter
from .anthropic import AnthropicAdapter
from .deepseek import DeepSeekAdapter
from .minimax import MiniMaxAdapter
from .mistral import MistralAdapter
from .cactuscompute import CactusComputeAdapter
from .strata import StrataAdapter


def setup_default_adapters(router: CompletionRouter, env: dict | None = None):
    """Register all known providers from environment variables.

    Only registers adapters for providers where keys are present.
    Ollama is always registered (localhost).
    env: optional mapping used instead of os.environ (tests, isolated setups).
    """
    _get = env.get if env is not None else os.getenv   # env wurde bisher angenommen, aber ignoriert

    # 9Router
    if _get("NINEROUTER_KEY"):
        adapter = OpenAICompatAdapter(_get("NINEROUTER_URL", "http://localhost:20128/v1"))
        if _get("NINEROUTER_URL", "").count("https://9router.") == 1:

            def build_headers(api_key: str) -> dict:
                """Default: Bearer token. Subclass overrides for x-api-key etc."""
                import base64
                auth_str = f'{_get("NINEROUTER_USER", "")}:{_get("NINEROUTER_PASSWORD", "")}'
                auth_b64 = base64.b64encode(auth_str.encode("utf-8")).decode("utf-8")

                headers = {"Content-Type": "application/json", **adapter.default_headers}

                headers["Authorization"] = f"Basic {auth_b64}"
                if api_key:
                    headers["X-API-Key"] = api_key

                return headers

            adapter.build_headers = build_headers

        router.register("9rou", adapter=adapter, env_key_name="NINEROUTER_KEY")

    # Groq
    if _get("GROQ_API_KEY"):
        router.register("groq", OpenAICompatAdapter("https://api.groq.com/openai/v1"), env_key_name="GROQ_API_KEY")

    # Gemini (OpenAI-compat endpoint)
    if _get("GEMINI_API_KEY"):
        router.register("gemini", OpenAICompatAdapter(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            keeps=("extra_content",)), env_key_name="GEMINI_API_KEY")

    # ZAI Free + Coding
    if _get("ZAI_API_KEY"):
        router.register("zai", ZAIAdapter(use_coding_plan=False), env_key_name="ZAI_API_KEY")
        router.register("zglm", ZAIAdapter(use_coding_plan=True), env_key_name="ZAI_API_KEY")

    # Anthropic
    if _get("ANTHROPIC_API_KEY"):
        router.register("anthropic", AnthropicAdapter(), env_key_name="ANTHROPIC_API_KEY")

    # MiniMax
    if _get("MINIMAX_API_KEY"):
        router.register("minimax", MiniMaxAdapter("https://api.minimax.io/v1"), env_key_name="MINIMAX_API_KEY")

    # Needle
    # Cactus Compute Needle 3 — a LOCAL, on-device tool-calling model.
    # No API key: the cactus-needle package is pip-installed on first use and
    # the engine + weights download themselves. Naming a model `needle/needle3`
    # routes here. Always registered (like Ollama).
    router.register("needle", CactusComputeAdapter())

    # Local Strata server. No key required. Reasoning level via model suffix :off/:low/:high/:xhigh
    router.register("strata", StrataAdapter(os.getenv("STRATA_BASE_URL")), env_key_name="STRATA_API_KEY")

    # Ollama (always available)
    ollama_base = _get("OLLAMA_BASE_URL", "http://localhost:11434")
    router.register("ollama", OpenAICompatAdapter(ollama_base.rstrip("/") + "/v1"), env_key_name="OLLAMA_API_KEY")

    # All other OpenAI-compatible providers
    OPENAI_COMPAT: dict[str, tuple[str, str]] = {
        "openai":      ("OPENAI_API_KEY",      _get("OPENAI_API_BASE") or "https://api.openai.com/v1"),
        "cerebras":    ("CEREBRAS_API_KEY",    "https://api.cerebras.ai/v1"),
        "openrouter":  ("OPENROUTER_API_KEY",  "https://openrouter.ai/api/v1"),
        "xai":         ("XAI_API_KEY",         "https://api.x.ai/v1"),
        "nvidia_nim":  ("NVIDIA_NIM_API_KEY",  "https://integrate.api.nvidia.com/v1"),
        "together_ai": ("TOGETHER_API_KEY",    "https://api.together.xyz/v1"),
        "cohere":      ("COHERE_API_KEY",      "https://api.cohere.ai/compatibility/v1"),
    }
    for prefix, (env_key, base_url) in OPENAI_COMPAT.items():
        if _get(env_key):
            router.register(prefix, OpenAICompatAdapter(base_url), env_key_name=env_key)
    if _get("DEEPSEEK_API_KEY"):
        router.register("deepseek", DeepSeekAdapter(), env_key_name="DEEPSEEK_API_KEY")
    if _get("MISTRAL_API_KEY"):
        router.register("mistral", MistralAdapter(), env_key_name="MISTRAL_API_KEY")

    # Gateway (custom LLM proxy)
    gw_url = _get("TB_LLM_GATEWAY_URL")
    if gw_url:
        router.register("gateway", OpenAICompatAdapter(gw_url), env_key_name="TB_LLM_GATEWAY_URL")
