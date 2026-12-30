"""
FlowAgent V2 - Production-ready Agent System

Refactored architecture:
- SessionManager: Session lifecycle with ChatSession integration
- ToolManager: Unified tool registry (local, MCP, A2A)
- CheckpointManager: Full state persistence
- BindManager: Agent-to-agent binding
- ExecutionEngine: MAKER/RLM inspired orchestration with Pause/Continue

Author: FlowAgent V2
"""
import asyncio
import copy
import hashlib
import logging
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Generator, Union

import yaml
from pydantic import BaseModel

from toolboxv2 import Style, get_logger, get_app
from toolboxv2.mods.isaa.base.Agent.chain import Chain, ConditionalChain
from toolboxv2.mods.isaa.base.Agent.types import (
    AgentModelData, _ToolCall, _ToolFunction, _AssistantMessage,
)
from toolboxv2.mods.isaa.base.patch.power_vfs import grep_vfs, search_vfs, find_files
from toolboxv2.mods.isaa.base.audio_io.audioIo import (
    setup_isaa_audio, LocalPlayer, WebPlayer, NullPlayer, AudioStreamPlayer
)
from toolboxv2.mods.isaa.base.Agent.observability import ObservabilityLayer
from toolboxv2.mods.isaa.base.Agent.sub_agent import current_sub
from toolboxv2.mods.isaa.base.audio_io.Tts import TTSConfig, TTSBackend

# Layer 2 Router
from toolboxv2.mods.isaa.base.llm_router.router import CompletionRouter
from toolboxv2.mods.isaa.base.llm_router.adapters.setup import setup_default_adapters
from toolboxv2.mods.isaa.base.llm_router.compat import (
    completion_result_to_message,
    completion_result_to_model_response,
    stream_chunk_to_shim,
    _Usage,
)
from toolboxv2.mods.isaa.base.llm_router.model_info import ctx_limit, supports_tools

AGENT_VERBOSE = os.environ.get("AGENT_VERBOSE", "false").lower() == "true"
# Framework imports
try:
    A2A_AVAILABLE = False
    if os.getenv("A2A_AVAILABLE", "false") == "true":
        from python_a2a import A2AServer, AgentCard

        A2A_AVAILABLE = True
except ImportError:
    A2A_AVAILABLE = False
    class A2AServer:
        pass

    class AgentCard:
        pass

try:
    from mcp.server.mcpserver import MCPServer  # mcp>=2: FastMCP was renamed
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False

try:
    gmail_toolkit = None
    calendar_toolkit = None
    _google_auth_mgr = None
    if os.getenv("WITH_GOOGLE_TOOLS", "false") == "true":
        from toolboxv2.mods.isaa.extras.toolkit.google_calendar_toolkit import CalendarToolkit
        from toolboxv2.mods.isaa.extras.toolkit.google_gmail_toolkit import GmailToolkit
        from toolboxv2.mods.isaa.extras.toolkit.google_auth_manager import GoogleAuthManager
        _google_auth_mgr = GoogleAuthManager()
        gmail_toolkit = GmailToolkit(_google_auth_mgr)
        calendar_toolkit = CalendarToolkit(_google_auth_mgr)
except ImportError as e:
    gmail_toolkit = None
    calendar_toolkit = None
    _google_auth_mgr = None
    if os.getenv("WITH_GOOGLE_TOOLS", "false") == "true":
        print(f"⚠️ Google tools not available: {e}")

logger = get_logger()

MAX_CONTINUATIONS = os.environ.get("AGENT_INTERN_MAX_CONTINUATIONS", 5)


# ===== MEDIA PARSING UTILITIES =====
def parse_media_from_query(query: str) -> tuple[str, list[dict]]:
    """
    Parse [media:(path/url)] tags from query and convert to litellm vision format

    Args:
        query: Text query that may contain [media:(path/url)] tags

    Returns:
        tuple: (cleaned_query, media_list)
            - cleaned_query: Query with media tags removed
            - media_list: List of dicts in litellm vision format

    Examples:
        >>> parse_media_from_query("Analyze [media:image.jpg] this image")
        ("Analyze  this image", [{"type": "image_url", "image_url": {"url": "image.jpg", "format": "image/jpeg"}}])

    Note:
        litellm uses the OpenAI vision format: {"type": "image_url", "image_url": {"url": "...", "format": "..."}}
        The "format" field is optional but recommended for explicit MIME type specification.
    """
    media_pattern = r"\[media:([^\]]+)\]"
    media_matches = re.findall(media_pattern, query)

    media_list = []
    for media_path in media_matches:
        media_path = media_path.strip()

        # Determine media type from extension or URL
        media_type = _detect_media_type(media_path)

        # litellm uses image_url format for vision models
        # Format: {"type": "image_url", "image_url": {"url": "...", "format": "image/jpeg"}}
        if media_type == "image":
            # Web-URLs und Data-URIs direkt übernehmen, lokale Pfade als Base64 einbetten
            if media_path.startswith(("http://", "https://", "data:image/")):
                media_list.append({"type": "image_url", "image_url": {"url": media_path}})
            else:
                encoded_url = _encode_local_image_to_data_uri(media_path)
                if encoded_url:
                    # 'format' entfernt, da von Zhipu/OpenAI API nicht erlaubt
                    media_list.append({"type": "image_url", "image_url": {"url": encoded_url}})
                elif AGENT_VERBOSE:
                    print(f"Warning: Bilddatei '{media_path}' nicht gefunden oder lesbar.")
        elif media_type in ["audio", "video", "pdf"]:
            if not media_path.startswith(("http://", "https://", "data:")):
                encoded_url = _encode_local_file_to_data_uri(media_path, media_type)
                if encoded_url:
                    media_list.append({"type": "image_url", "image_url": {"url": encoded_url}})
            else:
                media_list.append({"type": "image_url", "image_url": {"url": media_path}})
        else:
            if os.path.exists(media_path):
                encoded_url = _encode_local_image_to_data_uri(media_path)
                if encoded_url:
                    media_list.append({"type": "image_url", "image_url": {"url": encoded_url}})
            else:
                media_list.append({"type": "image_url", "image_url": {"url": media_path}})

    # Remove media tags from query
    cleaned_query = re.sub(media_pattern, "", query).strip()
    return cleaned_query, media_list


def _encode_local_image_to_data_uri(file_path: str) -> str | None:
    """Liest ein lokales Bild ein und wandelt es in data:<mime>;base64,<data> um."""
    import base64
    from pathlib import Path
    path = Path(file_path)
    if not path.is_file():
        return None
    try:
        mime_type = _get_image_mime_type(str(path)) or "image/png"
        with open(path, "rb") as f:
            encoded_bytes = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_bytes}"
    except Exception:
        return None


def _encode_local_file_to_data_uri(file_path: str, media_type: str) -> str | None:
    """Fallback für non-image Medien als Data-URI."""
    import base64
    from pathlib import Path
    path = Path(file_path)
    if not path.is_file():
        return None
    try:
        mime_map = {"pdf": "application/pdf", "audio": "audio/mp3", "video": "video/mp4"}
        mime_type = mime_map.get(media_type, "application/octet-stream")
        with open(path, "rb") as f:
            encoded_bytes = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_bytes}"
    except Exception:
        return None

def _detect_media_type(path: str) -> str:
    """Detect media type from file extension or URL"""
    path_lower = path.lower()

    # Image extensions
    if any(
        path_lower.endswith(ext)
        for ext in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".svg"]
    ):
        return "image"

    # Audio extensions
    if any(
        path_lower.endswith(ext)
        for ext in [".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac"]
    ):
        return "audio"

    # Video extensions
    if any(
        path_lower.endswith(ext)
        for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"]
    ):
        return "video"

    # PDF
    if path_lower.endswith(".pdf"):
        return "pdf"

    return "unknown"


def _get_image_mime_type(path: str) -> str:
    """
    Get MIME type for image based on file extension

    Args:
        path: Image file path or URL

    Returns:
        str: MIME type (e.g., "image/jpeg") or empty string if unknown
    """
    path_lower = path.lower()

    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".ico": "image/x-icon",
    }

    for ext, mime in mime_map.items():
        if path_lower.endswith(ext):
            return mime

    return ""


# Muti media Extention
MEDIA_ERROR_PATTERNS = [
    r"unsupported.*(?:media|image|file).*type",
    r"(?:media|image|file).*type.*(?:not supported|unsupported)",
    r"cannot process.*(?:media|image|file)",
    r"invalid.*(?:media|image|file).*format",
    r"(?:media|image).*(?:could not be|cannot be).*processed",
    r"unable to.*(?:read|process|decode).*(?:media|image|file)",
    r"(?:400|422).*(?:media|image)",
    r"content.*type.*not.*(?:allowed|supported|valid)",
    r"(?:pdf|audio|video).*not.*supported",

    r"1210",
    r"图片输入格式",
    r"解析错误",
    r"messages\.content\.type.*(?:text|非法)",
    r"不支持.*(?:图片|音频|视频)",
]


def _merge_stream_usage(acc: Any, chunk_usage: Any) -> Any:
    """usage ueber alle Stream-Chunks zusammenfuehren (je Feld das Maximum).

    Anbieter verteilen usage verschieden: OpenAI schickt sie im letzten Chunk,
    Anthropic prompt/cache in message_start und completion in message_delta.
    Nur den letzten Chunk zu lesen verliert bei Anthropic die Prompt-Tokens."""
    if chunk_usage is None:
        return acc
    fields = ("prompt_tokens", "completion_tokens", "total_tokens",
              "cache_read_tokens", "cache_creation_tokens")
    if acc is None:
        return _Usage(**{f: int(getattr(chunk_usage, f, 0) or 0) for f in fields},
                      cache_reported=bool(getattr(chunk_usage, "cache_reported", False)))
    for f in fields:
        val = int(getattr(chunk_usage, f, 0) or 0)
        if val > getattr(acc, f):
            setattr(acc, f, val)
    acc.cache_reported = acc.cache_reported or bool(getattr(chunk_usage, "cache_reported", False))
    return acc


def _is_media_error(error: Exception) -> bool:
    """Prüft ob ein Fehler ein Media-Verarbeitungsfehler ist"""
    error_str = str(error).lower()
    return any(re.search(p, error_str, re.IGNORECASE) for p in MEDIA_ERROR_PATTERNS)


def _extract_failed_media_type(error: Exception) -> str | None:
    """Extrahiert den fehlgeschlagenen Medientyp aus der Fehlermeldung"""
    error_str = str(error).lower()
    if any(k in error_str for k in ["图片", "1210", "image", "png", "jpeg", "jpg"]):
        return "image"
    for media_type in ["pdf", "audio", "video", "mp3", "wav", "mp4", "avi"]:
        if media_type in error_str:
            return media_type
    return None


def _remove_media_by_type(
    messages: list[dict], types_to_remove: list[str]
) -> tuple[list[dict], list[dict]]:
    """Entfernt bestimmte Medientypen aus den Messages"""
    cleaned = []
    removed = []

    type_extensions = {
        "pdf": [".pdf"],
        "audio": [".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac"],
        "video": [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"],
        "image": [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".svg"],
    }

    def should_remove(url: str) -> tuple[bool, str]:
        url_lower = url.lower()
        if "image" in types_to_remove:
            # Data-URIs oder bekannte Bildendungen oder generische URLs sofort als Image werten
            if url_lower.startswith("data:image/") or any(url_lower.split("?")[0].endswith(ext) for ext in type_extensions["image"]):
                return True, "image"
        for media_type, extensions in type_extensions.items():
            if media_type in types_to_remove:
                if url_lower.startswith(f"data:{media_type}/") or any(url_lower.split("?")[0].endswith(ext) for ext in extensions):
                    return True, media_type
        # Fallback: Wenn image entfernt werden soll und es im image_url-Block steckt
        if "image" in types_to_remove:
            return True, "image"
        return False, ""

    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            cleaned.append(msg)
            continue

        new_content = []
        for part in content:
            if part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                remove, media_type = should_remove(url)
                if remove:
                    removed.append({"path": url, "media_type": media_type})
                else:
                    new_content.append(part)
            else:
                new_content.append(part)

        if new_content:
            if len(new_content) == 1 and new_content[0].get("type") == "text":
                cleaned.append({"role": msg["role"], "content": new_content[0]["text"]})
            else:
                cleaned.append({"role": msg["role"], "content": new_content})

    return cleaned, removed


def _llm_patience() -> float:
    """Sekunden, die ein Aufruf bei Ausfall oder Rate-Limit des Anbieters weiter versucht wird."""
    try:
        return max(0.0, float(os.getenv("ISAA_LLM_PATIENCE", "60")))
    except ValueError:
        return 60.0


def _inject_media_notice(messages: list[dict], removed: list[dict]) -> list[dict]:
    """Fügt einen Hinweis über entfernte Medien ein"""
    if not removed:
        return messages

    notice_items = [f"  - {m['path']} (Typ: {m['media_type']})" for m in removed]
    notice = (
        f"\n\n[System-Hinweis: Folgende Medientypen werden nicht automatisch unterstützt "
        f"und wurden entfernt:\n{chr(10).join(notice_items)}\n"
        f"Für diese Dateien sind zusätzliche Tools/Schritte erforderlich "
        f"(z.B. PDF-Extraktion, Audio-Transkription, Video-Frame-Analyse).]"
    )

    result = copy.deepcopy(messages)
    for i in range(len(result) - 1, -1, -1):
        if result[i]["role"] == "user":
            content = result[i]["content"]
            if isinstance(content, str):
                result[i]["content"] = content + notice
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        part["text"] += notice
                        break
            break
    return result

def _args_state(text: str) -> str:
    """Argumente eines Tool-Aufrufs: "ok", "cut" = hoert mittendrin auf, "broken" = zu Ende geschrieben, aber kein JSON."""
    try:
        json.loads(text)
        return "ok"
    except ValueError:
        pass
    depth, in_string, escaped = 0, False, False
    for ch in text:
        if escaped:
            escaped = False
        elif in_string:
            escaped, in_string = ch == "\\", ch != '"'
        elif ch == '"':
            in_string = True
        else:
            depth += (ch in "{[") - (ch in "}]")
    return "cut" if in_string or depth > 0 or not text.strip() else "broken"


def _join_args(head: str, more: str) -> str:
    """Abgerissene Argumente mit der Fortsetzung. Manche Modelle schicken statt des Rests alles noch einmal."""
    if more.lstrip().startswith("```"):
        more = more.strip().strip("`").removeprefix("json").strip("\n")
    if _args_state(head + more) != "ok":
        try:
            if isinstance(json.loads(more), dict):
                return more
        except ValueError:
            pass
    return head + more


def _is_code_truncated(text: str) -> bool:
    """Heuristic: unclosed code fences or unbalanced braces/tags."""
    # Unclosed markdown code blocks
    if text.count("```") % 2 != 0:
        return True
    # Unbalanced braces (JS/Python)
    if text.count("{") - text.count("}") > 2:
        return True
    # Unclosed HTML tags (simple heuristic)
    for tag in ["<script>", "<style>", "<html>", "<body>"]:
        close = tag.replace("<", "</")
        if tag in text and close not in text:
            return True
    return False

# reach the files or the memory of other agents
_SHARED_TOOLS = frozenset({"index_global_memory", "vfs_share_create", "vfs_share_list", "vfs_share_mount"})

def _choose_session_tools(amd: AgentModelData, tools: list[dict]) -> list[dict]:
    """Only the session tools this agent may have (amd.keep_tools, amd.private_global)."""
    if amd.private_global is not None:
        tools = [t for t in tools if t["name"] not in _SHARED_TOOLS]
    if amd.keep_tools is None:
        return tools
    wanted = set(amd.keep_tools)
    unknown = wanted - {t["name"] for t in tools}
    if unknown:
        raise ValueError(f"agent '{amd.name}': unknown built-in tools {sorted(unknown)}")
    # chosen on purpose, so in the schema of every request and not behind load_tools
    return [{**t, "category": [*_as_list(t.get("category")), "core"]} for t in tools if t["name"] in wanted]


def _as_list(value) -> list:
    return [value] if isinstance(value, str) else [*(value or [])]


class FlowAgent:
    """Production-ready autonomous agent with session isolation."""

    def __init__(
        self,
        amd: AgentModelData,
        verbose: bool = False,
        max_parallel_tasks: int = 3,
        auto_load_checkpoint: bool = True,
        rule_config_path: str | None = None,
        stream_callback: Callable | None = None,
        stream: bool = True,
        **kwargs,
    ):
        self._dreamer = None
        self._vison = {"fast":None, "coplex":None}
        self.amd : AgentModelData= amd
        self.verbose = verbose
        self.stream = stream
        self.stream_callback = stream_callback
        self._rule_config_path = rule_config_path

        self.active_session: str | None = None
        self.active_execution_id: str | None = None

        # Statistics
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self.total_cost_accumulated = 0.0
        self.total_llm_calls = 0

        # Servers
        self.a2a_server: A2AServer | None = None
        self.mcp_server: "MCPServer | None" = None

        # Execution engine instance (lazy loaded)
        self._execution_engine_cache = None

        self._config_chash = None
        self.obs = None

        self.llm_handler= None
        self._router: CompletionRouter | None = None


        self._init_managers(auto_load_checkpoint)
        self._init_rate_limiter()
        self._init_obs()

        logger.info(f"FlowAgent '{amd.name}' initialized")

    def _init_obs(self):
        """
        INSERT this block into _init_managers after checkpoint_manager init.
        """

        # obs_cfg comes from AgentConfig.obs (set by builder)
        obs_cfg = getattr(self.amd, 'obs_config', None)
        if obs_cfg is None:
            # Default: enabled with defaults
            class _defaults:
                enabled = True
                max_runs = 3
                snapshot_interval = 5
                enable_audit = True

            obs_cfg = _defaults()

        if obs_cfg.enabled:
            from toolboxv2 import get_app
            obs_dir = os.path.join(
                str(get_app().data_dir), 'Agents', self.amd.name, 'obs'
            )
            audit = getattr(get_app(), 'audit_logger', None) if obs_cfg.enable_audit else None
            self.obs = ObservabilityLayer(
                agent_name=self.amd.name,
                obs_dir=obs_dir,
                max_runs=obs_cfg.max_runs,
                snapshot_interval=obs_cfg.snapshot_interval,
                audit_logger=audit,
            )
        else:
            self.obs = None

    # Neue Methode:
    def set_obs_callback(self, callback):
        """Set async callback for live obs streaming (SSE/WS)."""
        self.obs.on_step = callback

    def _init_managers(self, auto_load_checkpoint: bool):
        from toolboxv2.mods.isaa.base.Agent.bind_manager import BindManager
        from toolboxv2.mods.isaa.base.Agent.checkpoint_manager import CheckpointManager
        from toolboxv2.mods.isaa.base.Agent.docker_vfs import DockerConfig
        from toolboxv2.mods.isaa.base.Agent.session_manager import SessionManager
        from toolboxv2.mods.isaa.base.Agent.tool_manager import ToolManager

        self.session_manager = SessionManager(
            agent_name=self.amd.name,
            default_max_history=int(os.getenv("DEFAULT_MAX_HISTORY_LENGTH", 100)),
            vfs_max_window_lines=self.amd.vfs_max_window_lines,
            rule_config_path=self._rule_config_path,
            summarizer=self._create_summarizer(),
            enable_lsp=self.amd.enable_lsp,
            enable_docker=self.amd.enable_docker,
            docker_config=self.amd.docker_config
            or DockerConfig(memory_limit="4g", timeout_seconds=600),
            toolboxv2_wheel_path=os.getenv(
                "TOOLBOXV2_WHEEL_PATH",
                "../dist/toolboxv2-0.1.24-py2.py3-none-any.whl",
            ),

            enable_web=self.amd.web_config.enable_web,
            web_headless=self.amd.web_config.web_headless,
            web_single_site=self.amd.web_config.web_single_site,
            web_trusted_sites=self.amd.web_config.web_trusted_sites,
            private_global=self.amd.private_global,
            sandbox=self.amd.sandbox,
        )

        self.tool_manager = ToolManager()

        self.checkpoint_manager = CheckpointManager(
            agent=self, auto_load=auto_load_checkpoint
        )
        # GAP 3: Load skills from VFS checkpoint fallback
        try:
            self._load_skills_from_vfs_checkpoint()
        except Exception as _e:
            pass



        self.bind_manager = BindManager(agent=self)

    def _init_rate_limiter(self):
        from toolboxv2.mods.isaa.base.IntelligentRateLimiter.intelligent_rate_limiter import (
            LiteLLMRateLimitHandler,
            create_handler_from_config,
            load_handler_from_file,
        )

        if isinstance(self.amd.handler_path_or_dict, dict):
            self.llm_handler = create_handler_from_config(self.amd.handler_path_or_dict)
        elif isinstance(self.amd.handler_path_or_dict, str) and os.path.exists(
            self.amd.handler_path_or_dict
        ):
            self.llm_handler = load_handler_from_file(self.amd.handler_path_or_dict)
        else:
            self.llm_handler = LiteLLMRateLimitHandler(max_retries=3)

    def _resolve_api_key_env(self, model: str) -> str:
        """Given a model string like 'groq/llama-3.3-70b', return the env var name."""
        _MAP = {
            "groq": "GROQ_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "zai": "ZAI_API_KEY",
            "zglm": "ZAI_API_KEY",
            "cerebras": "CEREBRAS_API_KEY",
            "mistral": "MISTRAL_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "xai": "XAI_API_KEY",
            "nvidia_nim": "NVIDIA_NIM_API_KEY",
            "together_ai": "TOGETHER_API_KEY",
            "minimax": "MINIMAX_API_KEY",
            "9rou": "NINEROUTER_KEY",
            "ollama": "",
        }
        prefix = model.split("/", 1)[0] if "/" in model else ""
        return _MAP.get(prefix, "OPENROUTER_API_KEY")

    @property
    def router(self) -> CompletionRouter:
        """Lazy-init CompletionRouter with all configured adapters."""
        if self._router is None:
            rate_limiter = getattr(self, 'llm_handler', None)
            if rate_limiter is not None:
                rate_limiter = rate_limiter.rate_limiter
            self._router = CompletionRouter(
                rate_limiter=rate_limiter,
                strict_mode=False,  # fallback to litellm for unmapped providers
                patience=_llm_patience(),
            )
            setup_default_adapters(self._router)
        return self._router

    def _create_summarizer(self) -> Callable:
        async def summarize(content: str) -> str:
            try:
                result = await self.a_run_llm_completion(
                    messages=[
                        {
                            "role": "user",
                            "content": f"Summarize in 1-2 sentences:\n\n{content[:8000]}",
                        }
                    ],
                    max_tokens=100,
                    temperature=0.3,
                    with_context=False,
                    model_preference="fast",
                    task_id="vfs_summarize",
                )
                return result.strip()
            except Exception:
                return f"[{len(content)} chars]"

        return summarize

    # =========================================================================
    # CORE: a_run_llm_completion
    # =========================================================================

    @staticmethod
    def _process_media_in_messages(messages: list[dict]) -> list[dict]:
        """
        Process messages to extract and convert [media:(path/url)] tags to litellm format

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            list[dict]: Processed messages with media content properly formatted
        """
        processed_messages = []

        for msg in messages:
            content = msg.get("content")

            # Fall 1: Bereits formatierte Nachrichten aus alter History bereinigen
            if isinstance(content, list):
                sanitized_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        img_dict = part.get("image_url", {})
                        raw_url = img_dict.get("url", "")
                        # Illegale Keys wie 'format' strippen
                        clean_img = {"url": raw_url}
                        if "detail" in img_dict:
                            clean_img["detail"] = img_dict["detail"]

                        # Lokale Pfade aus History nachträglich in Base64 Data-URI wandeln
                        if raw_url and not raw_url.startswith(("http://", "https://", "data:")):
                            encoded = _encode_local_image_to_data_uri(raw_url)
                            if encoded:
                                clean_img["url"] = encoded
                                sanitized_parts.append({"type": "image_url", "image_url": clean_img})
                            else:
                                sanitized_parts.append({"type": "text", "text": f"[Bild nicht verfügbar: {raw_url}]"})
                        else:
                            sanitized_parts.append({"type": "image_url", "image_url": clean_img})
                    else:
                        sanitized_parts.append(part)
                processed_messages.append({"role": msg["role"], "content": sanitized_parts})
                continue

            if not isinstance(content, str):
                processed_messages.append(msg)
                continue

            if not content:
                # Empty content but message may carry tool_calls — preserve it
                processed_messages.append(msg)
                continue

            # Check if content contains media tags
            if "[media:" in content:
                cleaned_content, media_list = parse_media_from_query(content)

                if media_list:
                    # Convert to multi-modal message format for litellm
                    # Format: content becomes a list with text and media items
                    content_parts = []

                    # Add text part if there's any text left
                    if cleaned_content.strip():
                        content_parts.append({"type": "text", "text": cleaned_content})

                    # Add media parts
                    content_parts.extend(media_list)

                    processed_messages.append(
                        {"role": msg["role"], "content": content_parts}
                    )
                else:
                    # No valid media found, keep original
                    processed_messages.append(msg)
            else:
                # No media tags, keep original
                processed_messages.append(msg)
        return processed_messages

    async def save_supports_vision(self, messages: list | None = None, model_preference="fast"):
        if hasattr(self, "_vison"):
            cached = self._vison.get(model_preference)
            if isinstance(cached, bool):
                return cached

        model = self.amd.fast_llm_model if model_preference == "fast" else self.amd.complex_llm_model
        # Heuristic: all modern providers support vision except ollama base models
        self._vison = getattr(self, "_vison", {})
        self._vison[model_preference] = not model.startswith("ollama/")
        return self._vison[model_preference]

    async def _resolve_image_source(self, source: str) -> str:
        """Resolve any image source to a local file path.

        Supports: URLs, real FS, VFS, sandbox paths.
        Returns: local file path (tempfile if downloaded/VFS).
        Raises: FileNotFoundError if source cannot be resolved.
        """
        import os
        from pathlib import Path
        import tempfile

        # 1. URL
        if source.startswith(("http://", "https://")):
            import httpx
            suffix = "." + source.rsplit(".", 1)[-1].split("?")[0][:4] if "." in source else ".png"
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False, mode="wb")
            tmp.close()
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(source, follow_redirects=True)
                resp.raise_for_status()
                with open(tmp.name, "wb") as f:
                    f.write(resp.content)
            return tmp.name

        # 2. Real FS (check first for self-agent)
        is_self = getattr(self.amd, 'name', '') == 'self'
        if is_self and Path(source).exists():
            return source

        # 3. Sandbox (sbox: prefix)
        if source.startswith("sbox:"):
            clean = source[5:].lstrip("/")
            for base in ["/work", "/tmp", "/root"]:
                candidate = f"{base}/{clean}"
                if Path(candidate).exists():
                    return candidate
            raise FileNotFoundError(f"Sandbox path not found: {source}")

        # 4. VFS
        try:
            session = await self.session_manager.get_or_create(
                self.active_session or "default")
            vfs = session.vfs
            norm = vfs._normalize_path(source)
            if vfs._is_file(norm):
                f = vfs.files.get(norm)
                local = getattr(f, "local_path", None) if f else None
                if local and os.path.exists(str(local)):
                    return str(local)
                result = vfs.read(norm)
                if result.get("success"):
                    suffix = Path(norm).suffix or ".png"
                    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False, mode="wb")
                    data = result["content"]
                    tmp.write(data.encode() if isinstance(data, str) else data)
                    tmp.close()
                    return tmp.name
        except Exception:
            pass

        # 5. Real FS fallback (non-self agents)
        if Path(source).exists():
            return source

        raise FileNotFoundError(f"Cannot resolve image source: {source}")

    async def look_at(
        self,
        source: str,
        question: str = "Beschreibe was du siehst",
        mode: str = "vision",
    ) -> str:
        """Analyze an image from any source. Modes: vision, ocr.
        Source can be: URL, real FS path, VFS path, sandbox path."""
        import os

        # --- Resolve source ---
        try:
            resolved = await self._resolve_image_source(source)
        except FileNotFoundError as e:
            return str(e)

        # --- Mode: OCR using existing OCRRouter ---
        if mode == "ocr":
            try:
                from toolboxv2.mods.isaa.extras.ocr_engine import OCRRouter, get_ocr_config
                config = get_ocr_config()
                if not config.enabled:
                    raise RuntimeError("OCR config disabled")
                router = OCRRouter(config)
                result = await router.ocr(resolved)
                return result.text  # ponytail: OCRResult.text joins pages
            except Exception:
                question = "Extract ALL text from this image. Return raw text only."

        # --- Mode: vision using IMAGEMODEL ---
        image_model = os.getenv("IMAGEMODEL", "")
        if not image_model:
            try:
                from toolboxv2 import get_app
                isaa = get_app().get_mod("isaa")
                image_model = isaa.config.get("IMAGEMODEL", "")
            except Exception:
                pass
        if not image_model:
            image_model = self.amd.fast_llm_model

        content = f"[media:{resolved}]\n\n{question}"
        return await self.a_run_llm_completion(
            messages=[{"role": "user", "content": content}],
            model=image_model,
            stream=False,
            with_context= False,
        )

    async def a_run_llm_completion(
        self,
        messages: list[dict],
        model_preference: str = "fast",
        with_context: bool = True,
        stream: bool | None = None,
        get_response_message: bool = False,
        task_id: str = "unknown",
        session_id: str | None = None,
        do_tool_execution: bool = False,
        stream_callback: Callable = False,
        _media_retry: int = 0,
        _removed_types: list[str] | None = None,
        max_iterations: int = 1,
        **kwargs,
    ) -> str | Any:

        _removed_types = _removed_types or []

        model = kwargs.pop("model", None) or (
            self.amd.fast_llm_model
            if model_preference == "fast"
            else self.amd.complex_llm_model
        )

        use_stream  = stream if stream is not None else (bool(stream_callback) or self.stream)

        if kwargs.get("tool_choice") is None and (model.startswith("ollama") or model.startswith("cerebras")):
            _tool_choice = None
            if model.startswith("ollama"):
                _tool_choice = "auto"
                use_stream = False
            elif model.startswith("cerebras"):
                _tool_choice = "required"
            kwargs["tool_choice"] = _tool_choice
            # if use_stream:
            #     raise ValueError(f"{model} is not supported. wit this args and tools use in non streaming mode (litellm error)")

        # Verarbeite Media in Messages
        if await self.save_supports_vision(messages, model_preference):
            processed_messages = self._process_media_in_messages(messages.copy())
        else:
            # optional mutate media to text only ???
            processed_messages = messages.copy()

        # Entferne bereits bekannte problematische Typen
        if _removed_types:
            processed_messages, newly_removed = _remove_media_by_type(
                processed_messages, _removed_types
            )
            if newly_removed:
                processed_messages = _inject_media_notice(
                    processed_messages, newly_removed
                )

        true_stream = kwargs.pop("true_stream", False)
        # max_tokens = kwargs.pop("max_tokens", 2000)

        llm_kwargs = {
            "model": model,
            "messages": processed_messages,
            "stream": use_stream,
            # "max_tokens": max_tokens,
            # "request_timeout": 300,
            **kwargs,
        }
        if use_stream:
            llm_kwargs["stream_options"] = {"include_usage": True}
        # Ollama ignoriert tool_choice='auto' bei einigen Modellen
        if model.startswith("ollama") and llm_kwargs.get("tool_choice") == "auto":
            llm_kwargs.pop("tool_choice", None)

        session_id = session_id or self.active_session

        if with_context:
            session = self.session_manager.get(session_id) if session_id else None
            session_context = None
            if session:
                await session.initialize()
                session_context = session.build_vfs_context()

            static_sys = self.amd.get_system_message()  # cacheable
            from toolboxv2.mods.isaa.base.Agent.builder import world_model_block
            _wm = world_model_block(self)
            if _wm:                                     # Weltmodell ans Ende des statischen Teils
                static_sys = f"{static_sys}\n\n{_wm}"
            dynamic_sys = session_context or ""  # NOT cached

            sysmsg = [{"role": "system", "content": static_sys}]
            if dynamic_sys.strip():
                sysmsg.append({"role": "system", "content": dynamic_sys})

            if session:
                full_history = session.get_history(kwargs.get("history_size", 6))
                current_msg = llm_kwargs["messages"]
                for msg in full_history:
                    if not current_msg:
                        break
                    if msg["role"] != "user":
                        continue
                    content = msg["content"]
                    if (
                        current_msg[0]["role"] == "user"
                        and current_msg[0]["content"] == content
                    ):
                        current_msg = current_msg[1:]
                        break
                    if (
                        len(current_msg) > 1
                        and current_msg[-1]["role"] == "user"
                        and current_msg[-1]["content"] == content
                    ):
                        current_msg = current_msg[:-1]
                        break
                llm_kwargs["messages"] = sysmsg + full_history + current_msg
            else:
                llm_kwargs["messages"] = sysmsg  + llm_kwargs["messages"]

        # Repair orphaned tool messages (required by Cerebras strict template validation)
        known_tool_ids = set()
        for m in llm_kwargs["messages"]:
            if m.get("role") == "assistant":
                tcs = []
                for tc in m.get("tool_calls", []) or []:
                    if not isinstance(tc, dict):
                        tc = tc.to_dict() if hasattr(tc, "to_dict") else {
                                "id": tc.id,
                                "function": {"name":tc.function.name,"arguments": tc.function.arguments},
                                "type": tc.type
                            }
                    tcs.append(tc)
                    tc_id = tc.get("id")
                    if tc_id:
                        known_tool_ids.add(tc_id)
                if any(new is not old for new, old in zip(tcs, m.get("tool_calls") or [])):
                    m["tool_calls"] = tcs          # only if converted: the list object marks known messages

        for i, m in enumerate(llm_kwargs["messages"]):
            if m.get("role") == "tool" and m.get("tool_call_id") not in known_tool_ids:
                tool_content = m.get("content", "")
                tool_id = m.get("tool_call_id", "unknown")
                # transmute into user message – keeps information instead of dropping it
                llm_kwargs["messages"][i] = {
                    "role": "user",
                    "content": f"[Orphaned tool result (call_id={tool_id})]: {tool_content}"
                }
                if AGENT_VERBOSE or os.getenv("AGENT_VERBOSE", "false") == "true":
                    logger.warning(
                        f"Repair: orphaned tool message (id={tool_id}) converted to user message. {known_tool_ids}"
                    )
        # print(
        #     f"known_ids={known_tool_ids}, orphan_count={sum(1 for m in llm_kwargs['messages'] if m.get('role') == 'tool' and m.get('tool_call_id') not in known_tool_ids)}")

        def safe_serializer(obj):
            # If OpenAI tool call object
            if hasattr(obj, "model_dump"):
                return obj.model_dump()

            # Fallback: convert object to dict if possible
            if hasattr(obj, "__dict__"):
                return obj.__dict__

            # Final fallback
            return str(obj)

        prompt_content = json.dumps(llm_kwargs["messages"], sort_keys=True, default=safe_serializer)
        prompt_hash = hashlib.sha256(prompt_content.encode()).hexdigest()[:16]
        start_time = time.time()


        # --- Obs: LLM call start ---
        _obs = getattr(self, 'obs', None)
        if _obs:
            _obs.record_llm_start(model=model, messages=llm_kwargs["messages"])

        # Get user_id from session if available
        user_id = "anonymous"
        if session_id:
            session = self.session_manager.get(session_id)
            if session and hasattr(session, 'user_id'):
                user_id = session.user_id
            elif session and hasattr(session, 'session_id'):
                user_id = session.session_id

        async def internal_stream():

            try:
                original_messages = llm_kwargs["messages"].copy()
                original_tools = llm_kwargs.get("tools")

                continuation_count = 0

                final_text_content = ""
                final_reasoning = ""
                final_tool_calls_raw = []
                accumulated_usage = None
                # Kontextgroesse laut Provider fuer GENAU die gesendeten Nachrichten
                # (erste Runde; Continuations senden zusaetzlich Teil-Output).
                first_context_tokens = None
                cache_usage: dict[str, int] = {}        # bleibt leer, wenn der Anbieter nichts zum Cache meldet
                len_final_text_content = 0

                active_cut_off_tool = None
            # Edge Case für True-Streaming (wird vom UI-Streaming direkt an Nutzer geleitet)
            #if use_stream and true_stream:
            #    llm_kwargs["stream_options"] = {"include_usage": True}
            #    return await self.llm_handler.completion_with_rate_limiting(litellm, **llm_kwargs)

            # --- AUTO-RESUME SCHLEIFE (bis zu MAX_CONTINUATIONS x Output Limit!) ---

                while continuation_count < MAX_CONTINUATIONS:

                    current_progress = len(final_text_content) + sum(
                        len(tc.get("args", "")) for tc in final_tool_calls_raw
                    )
                    if active_cut_off_tool:
                        current_progress += len(active_cut_off_tool.get("args", ""))

                    if self.verbose:
                        print("MX ITTER COPLETION :", continuation_count, "delta",
                              current_progress - len_final_text_content)
                    len_final_text_content = current_progress


                    if self.verbose:
                        print(f"[DEBUG] max_tokens={llm_kwargs.get('max_tokens')}, "
                              f"input_msg_count={len(llm_kwargs['messages'])}, "
                              f"tools_count={len(llm_kwargs.get('tools') or [])}, "
                              f"estimated_input_tokens={len(str(llm_kwargs['messages']))//3.5}")

                    if not use_stream:
                        _result = await self.router.complete(
                            model=llm_kwargs["model"],
                            messages=llm_kwargs["messages"],
                            tools=llm_kwargs.get("tools"),
                            api_key=os.environ.get(self._resolve_api_key_env(llm_kwargs["model"]), ""),
                            cache=self.amd.caching,
                            **{k: v for k, v in llm_kwargs.items()
                               if k not in ("model", "messages", "tools", "stream", "stream_options")},
                        )
                        response = completion_result_to_model_response(_result)



                    chunk_text = ""
                    chunk_tool_calls = []
                    finish_reason = None
                    current_usage = None
                    # Datenextrahierung abhängig davon, ob es ein Stream ist oder nicht
                    if use_stream:
                        _api_key = os.environ.get(self._resolve_api_key_env(llm_kwargs["model"]), "")
                        _stream_kw = {k: v for k, v in llm_kwargs.items()
                                      if k not in ("model", "messages", "tools", "stream", "stream_options")}

                        async def _router_stream_wrapper():
                            """Wrap router.stream() to yield litellm-compatible chunks."""
                            async for chunk in self.router.stream(
                                model=llm_kwargs["model"],
                                messages=llm_kwargs["messages"],
                                tools=llm_kwargs.get("tools"),
                                api_key=_api_key,
                                collect_metrics=True,
                                **_stream_kw,
                            ):
                                yield stream_chunk_to_shim(chunk)

                        response = _router_stream_wrapper()

                        result_obj, current_usage, finish_reason = None, None, None
                        async for data in self._process_streaming_response(
                            response, get_response_message=True, row=true_stream
                        ):
                            if isinstance(data, tuple):
                                result_obj, current_usage, finish_reason = data
                            else:
                                chunk = data
                                if _obs and _obs.needs_first_token():
                                    _obs.record_llm_first_token()

                                if active_cut_off_tool is None:     # der Rest der Argumente ist kein Text fuer den Nutzer
                                    yield chunk
                        if result_obj is None:
                            raise RuntimeError("Response result_obj is None")
                        chunk_text = result_obj.content or ""
                        chunk_tool_calls = getattr(result_obj, "tool_calls", []) or []
                        final_reasoning += result_obj.reasoning_content or ""
                    else:
                        msg_obj = response.choices[0].message
                        chunk_text = msg_obj.content or ""
                        chunk_tool_calls = msg_obj.tool_calls or []
                        final_reasoning += getattr(msg_obj, "reasoning_content", None) or ""
                        finish_reason = response.choices[0].finish_reason
                        current_usage = response.usage
                    if self.verbose:
                        print(f"[DEBUG] finish_reason={finish_reason}, chunk_len={len(chunk_text)}, "
                              f"accumulated_len={len(final_text_content)}")
                    # --- 1. USAGE MERGEN ---
                    if current_usage and first_context_tokens is None:
                        first_context_tokens = self._usage_context_tokens(
                            llm_kwargs["model"], current_usage
                        )
                    if getattr(current_usage, "cache_reported", False):
                        cache_usage["cache_read"] = cache_usage.get("cache_read", 0) + current_usage.cache_read_tokens
                        cache_usage["cache_total"] = cache_usage.get("cache_total", 0) + self._usage_context_tokens(
                            llm_kwargs["model"], current_usage
                        )
                    if current_usage:
                        if accumulated_usage is None:
                            accumulated_usage = current_usage
                        else:
                            if hasattr(current_usage, "prompt_tokens"):
                                accumulated_usage.prompt_tokens += current_usage.prompt_tokens
                                accumulated_usage.completion_tokens += current_usage.completion_tokens
                                accumulated_usage.total_tokens += current_usage.total_tokens

                    # --- 2. CONTENT & TOOL CALLS MERGEN (unified) ---

                    hit_token_limit = finish_reason in ["length", "max_tokens"]
                    if active_cut_off_tool is not None:
                        # Fortsetzung eines abgerissenen Aufrufs. Verlangt ist Text (tools=None), manche rufen das Tool
                        # trotzdem noch einmal auf.
                        native = "".join(tc.function.arguments or "" for tc in chunk_tool_calls[:1])
                        active_cut_off_tool["args"] = _join_args(active_cut_off_tool["args"], native or chunk_text)
                        if _args_state(active_cut_off_tool["args"]) != "cut":
                            final_tool_calls_raw.append(active_cut_off_tool)
                            active_cut_off_tool = None
                    else:
                        final_text_content += chunk_text
                        for idx, tc in enumerate(chunk_tool_calls):
                            tc_dict = {"id": tc.id or f"call_{uuid.uuid4().hex[:8]}", "name": tc.function.name,
                                       "args": tc.function.arguments or "", "extra": getattr(tc, "extra_content", None)}
                            # Abgerissen sein kann nur der letzte. Kaputt, aber zu Ende geschrieben: weitergeben,
                            # die Ausfuehrung meldet dem Modell den Fehler.
                            is_last_tc = idx == len(chunk_tool_calls) - 1
                            if not tc_dict["args"].strip() and not (is_last_tc and hit_token_limit):
                                tc_dict["args"] = "{}"          # Aufruf ohne Argumente
                            if is_last_tc and _args_state(tc_dict["args"]) == "cut":
                                active_cut_off_tool = tc_dict
                            else:
                                final_tool_calls_raw.append(tc_dict)

                    # --- 3. STOPP ODER FORTSETZUNG? ---
                    has_truncated_text = _is_code_truncated(final_text_content)
                    has_truncated_tool = active_cut_off_tool is not None

                    # Fertige Aufrufe laufen jetzt. Wer hier weiterfragt, bekommt sie noch einmal und fuehrt sie doppelt aus.
                    needs_resume = has_truncated_tool or (
                        not final_tool_calls_raw and (hit_token_limit or has_truncated_text))

                    if not needs_resume:
                        break

                    # Delta guard: if last iteration produced nothing, stop looping
                    new_progress = len(final_text_content) + sum(
                        len(tc.get("args", "")) for tc in final_tool_calls_raw
                    )
                    if active_cut_off_tool:
                        new_progress += len(active_cut_off_tool.get("args", ""))

                    if continuation_count > 0 and new_progress <= len_final_text_content:
                        logger.warning("Resume produced no progress, stopping.")
                        break

                    continuation_count += 1
                    if continuation_count >= MAX_CONTINUATIONS:
                        logger.warning(f"Hit MAX_CONTINUATIONS ({MAX_CONTINUATIONS})")
                        break

                    if not hit_token_limit:
                        logger.info(f"Premature stop detected, forcing resume ({continuation_count})")

                    if AGENT_VERBOSE:
                        logger.info(
                            f"Auto-Resume ({continuation_count}/{MAX_CONTINUATIONS}) "
                            f"[reason={finish_reason}, trunc_text={has_truncated_text}, trunc_tool={has_truncated_tool}]"
                        )

                    # --- 4. RESUME MESSAGES BAUEN ---
                    if active_cut_off_tool is not None:
                        # Ein Tool-Call ist abgerissen → LLM soll fehlende JSON-Teile als Text ausgeben
                        resume_msg = (
                            f"Du hast das Output-Token-Limit erreicht, während du das Tool '{active_cut_off_tool['name']}' ausgeführt hast. "
                            f"Hier ist der JSON-Argument-String, den du bisher geschrieben hast:\n`{active_cut_off_tool['args']}`\n\n"
                            f"Bitte antworte AUSSCHLIESSLICH mit den fehlenden Zeichen, um das JSON zu vervollständigen. "
                            f"Gib keine Erklärungen und keinen Code-Block ab. Mache genau da weiter, wo der String abgerissen ist."
                        )
                        llm_kwargs["tools"] = None  # Verhindert native tool-call Kapselung

                        llm_kwargs["messages"] = original_messages + [
                            {"role": "assistant",
                             "content": final_text_content + f"\n[Starte Tool: {active_cut_off_tool['name']}]"},
                            {"role": "user", "content": resume_msg}
                        ]
                    else:
                        # Text-Output ist abgerissen → strukturelle Hinweise geben
                        last_words = final_text_content[-200:]

                        missing_hints = []
                        if final_text_content.count("```") % 2 != 0:
                            missing_hints.append("unclosed code fence (```)")
                        open_braces = final_text_content.count("{") - final_text_content.count("}")
                        if open_braces > 2:
                            missing_hints.append(f"{open_braces} unclosed braces")
                        for tag in ["<script>", "<style>", "<html>", "<body>", "<div>"]:
                            close = tag.replace("<", "</")
                            if final_text_content.count(tag) > final_text_content.count(close):
                                missing_hints.append(f"unclosed {tag}")

                        structural_hint = ""
                        if missing_hints:
                            structural_hint = (
                                f"\n\nStructural issues detected: {', '.join(missing_hints)}. "
                                f"You MUST complete these before stopping."
                            )

                        resume_msg = (
                            f"Your output was cut off. Continue EXACTLY where you stopped. "
                            f"Last 200 chars for orientation:\n'...{last_words}'\n\n"
                            f"Continue seamlessly, no preamble, no repetition.{structural_hint}"
                        )
                        llm_kwargs["tools"] = original_tools
                        llm_kwargs["messages"] = original_messages + [
                            {"role": "assistant", "content": final_text_content},
                            {"role": "user", "content": resume_msg}
                        ]

                # --- NACH DER SCHLEIFE: ZUSAMMENFÜHREN ---
                if active_cut_off_tool is not None:     # nicht verschweigen: das Modell soll erfahren, dass er nicht lief
                    final_tool_calls_raw.append(active_cut_off_tool)
                reconstructed_tool_calls = [
                    _ToolCall(
                        id=tc["id"],
                        type="function",
                        function=_ToolFunction(name=tc["name"], arguments=tc["args"]),
                        extra_content=tc["extra"],
                    )
                    for tc in final_tool_calls_raw
                ]

                final_message = _AssistantMessage(
                    content=final_text_content or None,
                    tool_calls=reconstructed_tool_calls or None,
                    reasoning_content=final_reasoning or None,
                    history_extras={"reasoning_content": final_reasoning}
                    if final_reasoning and self._keeps_reasoning(llm_kwargs["model"]) else None,
                    usage={
                        "context_tokens": first_context_tokens or 0,
                        "completion_tokens": getattr(accumulated_usage, "completion_tokens", 0) or 0,
                        **cache_usage,
                    },
                )

                # Statistik Update
                input_tokens = accumulated_usage.prompt_tokens if accumulated_usage else 0
                output_tokens = accumulated_usage.completion_tokens if accumulated_usage else 0
                cost = self.calculate_llm_cost(model, input_tokens, output_tokens, None)

                self.total_tokens_in += input_tokens
                self.total_tokens_out += output_tokens
                self.total_cost_accumulated += cost
                self.total_llm_calls += (continuation_count + 1)
                sub = current_sub.get()
                if sub is not None:
                    sub.tokens_used += input_tokens + output_tokens

                # --- Obs: LLM call end ---
                if _obs:
                    _obs.record_llm_end(
                        tokens_in=accumulated_usage.prompt_tokens if accumulated_usage and hasattr(accumulated_usage,
                                                                                                   'prompt_tokens') else 0,
                        tokens_out=accumulated_usage.completion_tokens if accumulated_usage and hasattr(accumulated_usage,
                                                                                                        'completion_tokens') else 0,
                        model=model,
                        output_text=final_text_content
                    )

                # Wenn Tool-Ausführung in FlowAgent verlangt war
                if do_tool_execution and max_iterations >= 1 and original_tools and reconstructed_tool_calls:
                    tool_response = await self.run_tool_response(final_message, session_id)
                    followup_messages = original_messages + [
                        {
                            "role": "assistant",
                            "content": final_text_content,
                            "tool_calls": final_message.tool_calls
                        }
                    ] + tool_response

                    # In der letzten erlaubten Runde die Tools entfernen, damit das
                    # Modell zwingend eine finale Textantwort liefert (statt erneut
                    # ein Tool aufzurufen, das nicht mehr ausgeführt wird -> sonst
                    # leere Antwort bzw. nur eine Leerzeile).
                    followup_kwargs = dict(kwargs)
                    if max_iterations - 1 <= 0:
                        followup_kwargs.pop("tools", None)
                        followup_kwargs.pop("tool_choice", None)

                    result_to_return_or_internal_stream = await self.a_run_llm_completion(
                        messages=followup_messages,
                        model_preference=model_preference,
                        with_context=with_context,
                        stream=stream,
                        get_response_message=get_response_message,
                        task_id=task_id,
                        session_id=session_id,
                        do_tool_execution=do_tool_execution,
                        stream_callback=stream_callback,
                        _media_retry=_media_retry,
                        _removed_types=_removed_types,
                        max_iterations=max_iterations - 1,
                        **followup_kwargs,
                    )
                    if use_stream:
                        # Die Rekursion yieldet Streaming-Chunks UND als LETZTEN Wert
                        # ihr terminales Ergebnis. Nur echte Chunks weiterreichen/
                        # callbacken; der letzte Wert ist das Ergebnis und darf NICHT
                        # als Chunk in Stream/Callback leaken (sonst falscher last-Wert).
                        _sentinel = object()
                        _prev = _sentinel
                        async for _chunk in result_to_return_or_internal_stream():
                            if _prev is not _sentinel:
                                yield _prev
                                if stream_callback:
                                    _pos_coro = stream_callback(_prev)
                                    if asyncio.iscoroutine(_pos_coro):
                                        await _pos_coro
                            _prev = _chunk
                        rec_result = _prev if _prev is not _sentinel else None
                    else:
                        rec_result = result_to_return_or_internal_stream

                        # Die finale Rekursions-Antwort (nach Tool-Ausführung) ERSETZT den
                        # transienten Vor-Tool-Text ("Ich hole gerade ..."). Nur wenn die
                        # Rekursion nichts liefert, bleibt der bisherige Text (Fallback ->
                        # nie leere Rückgabe).
                    _rec_text = rec_result if isinstance(rec_result, str) else (
                            getattr(rec_result, "content", "") or "")
                    if _rec_text.strip():
                        final_text_content = _rec_text
                        final_message.content = _rec_text
                    if get_response_message and getattr(rec_result, "tool_calls", None):
                        final_message.tool_calls = (final_message.tool_calls or []) + rec_result.tool_calls

                result_to_return = final_message if get_response_message else (final_text_content or "")

                # NEU: Audit-Log Success (mit echten Kosten aus der Response)
                try:
                    execution_time = time.time() - start_time

                    # Echte Kosten und Token aus der Response holen
                    input_tokens = 0
                    output_tokens = 0
                    cost = 0

                    if accumulated_usage:
                        if hasattr(accumulated_usage, "prompt_tokens"):
                            input_tokens = accumulated_usage.prompt_tokens or 0
                            output_tokens = accumulated_usage.completion_tokens or 0
                        elif hasattr(accumulated_usage, "_asdict"):
                            # Dict-Form probieren
                            usage_dict = accumulated_usage._asdict() if hasattr(accumulated_usage, "_asdict") else {}
                            input_tokens = usage_dict.get("prompt_tokens", 0)
                            output_tokens = usage_dict.get("completion_tokens", 0)

                    # Prüfe auf LiteLLM _hidden_params für echte Kosten
                    if "result_to_return" in locals() and result_to_return and hasattr(result_to_return, "_hidden_params"):
                        hidden_params = getattr(result_to_return, "_hidden_params", None) or {}
                        if hidden_params:
                            input_tokens = hidden_params.get("prompt_tokens", input_tokens)
                            output_tokens = hidden_params.get("completion_tokens", output_tokens)
                            cost = hidden_params.get("llm_cost", 0) or 0

                    get_app("audit-isaa").audit_logger.log_action(
                        user_id=user_id,
                        action="llm.call.success",
                        resource=f"/llm/{model}",
                        status="SUCCESS",
                        model=model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cost=cost,
                        duration=round(execution_time, 2),
                        prompt_hash=prompt_hash,
                        continuation_count=continuation_count,
                        session_id=session_id or "none",
                    )
                except Exception:
                    pass  # Audit-Errors dürfen nicht crashen

                yield result_to_return

            except Exception as e:
                # =====================================================================
                # NEU: Intelligente Media-Fehlerbehandlung mit Auto-Retry
                # =====================================================================
                if _is_media_error(e) and _media_retry < 3:
                    logger.warning(f"Media-Fehler erkannt (Versuch {_media_retry + 1}): {e}")

                    # Bestimme welchen Typ entfernen
                    failed_type = _extract_failed_media_type(e)

                    if failed_type:
                        new_types = list(set(_removed_types + [failed_type]))
                    else:
                        # Entferne schrittweise: erst pdf, dann audio, dann video
                        priority_order = ["pdf", "audio", "video", "image"]
                        for ptype in priority_order:
                            if ptype not in _removed_types:
                                new_types = _removed_types + [ptype]
                                break
                        else:
                            new_types = _removed_types + ["image"]  # Fallback

                    logger.info(f"Retry ohne Media-Typen: {new_types}")

                    retry_res = await self.a_run_llm_completion(
                        messages,  # Original messages!
                        model_preference,
                        with_context,
                        stream,
                        get_response_message,
                        task_id,
                        session_id,
                        do_tool_execution,
                        stream_callback,
                        _media_retry=_media_retry + 1,
                        _removed_types=new_types,
                        **kwargs,
                    )
                    if use_stream and callable(retry_res):
                        async for chunk in retry_res():
                            yield chunk
                    else:
                        yield retry_res
                    return  # Verhindert, dass der Code weiter in das nachfolgende 'raise' läuft!
                # =====================================================================
                import traceback
                logger.error(f"LLM call failed: {e} || {traceback.format_exc()}")
                if _obs:
                    _obs.record_llm_end(tokens_in=0, tokens_out=0, model=model)

                # NEU: Audit-Log Error (vollständige Fehlermeldung)
                try:
                    execution_time = time.time() - start_time
                    error_msg = str(e)

                    # Erste 200 + letzte 200 Zeichen für vollständiges Bild
                    if len(error_msg) > 400:
                        error_msg_truncated = error_msg[:200] + " [...] " + error_msg[-200:]
                    else:
                        error_msg_truncated = error_msg

                    get_app("audit-isaa").audit_logger.log_action(
                        user_id=user_id,
                        action="llm.call.error",
                        resource=f"/llm/{model}",
                        status="FAILURE",
                        model=model,
                        error_type=type(e).__name__,
                        error_message=error_msg_truncated,
                        error_length=len(error_msg),
                        duration=round(execution_time, 2),
                        prompt_hash=prompt_hash,
                        session_id=session_id or "none",
                    )
                except Exception:
                    pass  # Audit-Errors dürfen nicht crashen

                raise

        if use_stream:
            return internal_stream

        last = ""
        async for chunk in internal_stream():
            if chunk:
                last = chunk
            if stream_callback:
                pos_coro = stream_callback(chunk)
                if asyncio.iscoroutine(pos_coro):
                    await pos_coro
        return last

    def _usage_context_tokens(self, model: str, usage: Any) -> int:
        """Kontextgroesse des Aufrufs laut Provider.

        prompt_tokens; bei Adaptern, deren prompt_tokens den Cache nicht enthaelt
        (PROMPT_TOKENS_INCLUDE_CACHE=False, z. B. Anthropic), plus cache_read und
        cache_creation."""
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        cached = int(getattr(usage, "cache_read_tokens", 0) or 0) + int(
            getattr(usage, "cache_creation_tokens", 0) or 0
        )
        resolve = getattr(self.router, "resolve", None)
        if cached and resolve is not None:
            adapter = resolve(model)[0]
            if not getattr(adapter, "PROMPT_TOKENS_INCLUDE_CACHE", True):
                return prompt + cached
        return prompt

    @staticmethod
    def calculate_llm_cost(
        model: str,
        input_tokens: int,
        output_tokens: int,
        completion_response: Any = None,
    ) -> float:
        """Calculate approximate LLM cost"""
        cost = None
        if hasattr(completion_response, "_hidden_params"):
            cost = completion_response._hidden_params.get("response_cost", 0)
        return cost or (input_tokens / 1000) * 0.002 + (output_tokens / 1000) * 0.01

    def _keeps_reasoning(self, model: str) -> bool:
        """Will der Anbieter seine Gedanken im Verlauf zurueckhaben?"""
        resolve = getattr(self.router, "resolve", None)
        return resolve is not None and "reasoning_content" in getattr(resolve(model)[0], "KEEPS", ())

    async def _process_streaming_response(self, response, get_response_message, row=True):
        result = reasoning = ""
        tool_calls_acc: dict[int, _ToolCall] = {}
        final_chunk = None
        finish_reason = None
        usage = None

        async for chunk in response:
            if row:
                yield chunk
            res = self.stream_callback(chunk) if self.stream_callback is not None else None
            if asyncio.iscoroutine(res) or asyncio.isfuture(res):
                await res
            delta = chunk.choices[0].delta
            content = delta.content or ""
            result += content
            reasoning += getattr(delta, "reasoning_content", None) or ""

            if not row:
                yield content

            if getattr(delta, "tool_calls", None):
                for tc in delta.tool_calls:
                    idx = tc.index if hasattr(tc, "index") else tc.get("index", 0)
                    if idx not in tool_calls_acc:
                        tc_id = tc.id if hasattr(tc, "id") else tc.get("id", "")
                        tool_calls_acc[idx] = _ToolCall(
                            id=tc_id or "",
                            type="function",
                            function=_ToolFunction(name="", arguments=""),
                        )
                    if not hasattr(tc, "function") and tc.get("extra_content"):
                        tool_calls_acc[idx].extra_content = tc["extra_content"]
                    func = tc.function if hasattr(tc, "function") else tc.get("function")
                    if func:
                        name = func.name if hasattr(func, "name") else func.get("name")
                        args = func.arguments if hasattr(func, "arguments") else func.get("arguments")
                        if name:
                            tool_calls_acc[idx].function.name += name
                        if args:
                            tool_calls_acc[idx].function.arguments += args

            if hasattr(chunk.choices[0], "finish_reason") and chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

            final_chunk = chunk
            usage = _merge_stream_usage(usage, getattr(chunk, "usage", None))

        if get_response_message:
            result = _AssistantMessage(
                content=result or None,
                tool_calls=list(tool_calls_acc.values()) if tool_calls_acc else None,
                reasoning_content=reasoning or None,
            )

        yield (result, usage, finish_reason)

    async def run_tool_response(self, response, session_id):
        tool_calls = response.tool_calls
        session = None
        if session_id:
            session = self.session_manager.get(session_id)
        all_results = []
        for tc in tool_calls:
            tool_name = tc.function.name
            try:
                tool_args = json.loads(tc.function.arguments or "{}")
                result = await self.arun_function(tool_name, _session_id=session_id, **tool_args)
            except Exception as e:
                result = f"Error: {str(e)}"
            tool_response = {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            }
            all_results.append(tool_response)
            if session:
                await session.add_message(tool_response)
        return all_results

    # =========================================================================
    # CORE: arun_function
    # =========================================================================

    async def arun_function(self, function_name: str, _session_id: str | None = None, **kwargs) -> Any:
        """Tool ausfuehren - in der Session des aufrufenden Laufs.

        _session_id: Session des Laufs (die Engine gibt ctx.session_id mit). Nur ohne
        Angabe gilt agent.active_session; das ist agent-global und zeigt bei parallelen
        Laeufen (Job + Chat) auf den zuletzt gestarteten Lauf, nicht auf den Aufrufer."""
        session_id = _session_id or self.active_session
        if session_id:
            session = self.session_manager.get(session_id)
            if session and not session.is_tool_allowed(function_name):
                raise PermissionError(
                    f"Tool '{function_name}' restricted in session '{session_id}'"
                )

        result = await self.tool_manager.execute(
            function_name, _session_id=session_id, **kwargs
        )

        return result

    # =========================================================================
    # CORE: a_format_class
    # =========================================================================

    async def a_format_class(
        self,
        pydantic_model: type[BaseModel],
        prompt: str,
        message_context: list[dict] | None = None,
        max_retries: int = 1,
        model_preference: str = "fast",
        auto_context: bool = False,
        max_tokens: int | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        schema = pydantic_model.model_json_schema()
        model_name = pydantic_model.__name__

        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        fields_desc = [
            f"  {name}{'*' if name in required else ''}: {info.get('type', 'string')}"
            for name, info in props.items()
        ]

        enhanced_prompt = f"{prompt}"

        try:

            for mp in [
                model_preference,
                "complex" if model_preference == "fast" else "fast",
            ]:
                data = await self.a_run_llm_completion(
                    messages=(message_context or [])
                    + [{"role": "user", "content": enhanced_prompt}],
                    model_preference=mp,
                    stream=False,
                    with_context=auto_context,
                    max_tokens=max_tokens,
                    task_id=f"format_{model_name.lower()}",
                    response_format=pydantic_model,
                )

                if isinstance(data, str):
                    data = json.loads(data)
                validated = pydantic_model.model_validate(data)
                return validated.model_dump()

        except ImportError as e:
            logger.error(f"LLM call failed: {e}")
            print("LLM call failed:", e, "falling back to YAML")

        messages = (message_context or []) + [
            {
                "role": "system",
                "content": "You are a YAML formatter. format the input to valid YAML.",
            },
            {"role": "user", "content": enhanced_prompt},
            {
                "role": "system",
                "content": "Return YAML with fields:\n" + "\n".join(fields_desc),
            },
        ]

        for attempt in range(max_retries + 1):
            try:
                response = await self.a_run_llm_completion(
                    messages=messages,
                    model_preference=model_preference,
                    stream=False,
                    with_context=auto_context,
                    temperature=0.1 + (attempt * 0.1),
                    max_tokens=max_tokens,
                    task_id=f"format_{model_name.lower()}_{attempt}",
                )

                if not response or not response.strip():
                    raise ValueError("Empty response")

                yaml_content = self._extract_yaml_content(response)
                if not yaml_content:
                    raise ValueError("No YAML found")

                parsed_data = yaml.safe_load(yaml_content)
                if not isinstance(parsed_data, dict):
                    raise ValueError(f"Expected dict, got {type(parsed_data)}")

                validated = pydantic_model.model_validate(parsed_data)
                return validated.model_dump()

            except Exception as e:
                if attempt < max_retries:
                    messages[-1]["content"] = enhanced_prompt + f"\n\nFix error: {str(e)}"
                else:
                    raise RuntimeError(f"Failed after {max_retries + 1} attempts: {e}")

    @staticmethod
    def _extract_yaml_content(response: str) -> str:
        if "```yaml" in response:
            try:
                return response.split("```yaml")[1].split("```")[0].strip()
            except IndexError:
                pass
        if "```" in response:
            parts = response.split("```")
            for i, part in enumerate(parts):
                if i % 2 == 1:
                    lines = part.strip().split("\n")
                    if len(lines) > 1:
                        return (
                            "\n".join(lines[1:]).strip()
                            if lines[0].strip().isalpha()
                            else part.strip()
                        )
        if ":" in response and not response.strip().startswith("<"):
            return response.strip()
        return ""

    # =========================================================================
    # CORE: a_run - ExecutionEngine based with Pause/Continue
    # =========================================================================
    def _get_execution_engine(
        self,
        human_online: bool = None,
    ) -> "ExecutionEngine":
        """
        Get or create ExecutionEngine instance.

        Caches the engine for reuse within the same agent instance.
        Creates a new engine only if parameters change significantly.

        Args:
            human_online: Allow human-in-the-loop

        Returns:
            ExecutionEngine instance
        """
        from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionEngine

        # Engine switch: when amd.engine == "page", return the bounded page+tail
        # PageExecutionEngine drop-in instead of the V3 ExecutionEngine. The helper
        # honors _execution_engine_cache so the engine is reused across calls.
        try:
            from toolboxv2.mods.isaa.base.Agent.page.isaa import (
                get_execution_engine_for,
            )

            page_engine = get_execution_engine_for(self)
            if page_engine is not None:
                return page_engine
        except Exception as _e:  # page engine optional: never break V3 path
            get_logger().debug(f"[Engine] page engine switch skipped: {_e}")

        # Check if we can reuse cached engine
        if self._execution_engine_cache is not None:
            # Update dynamic parameters
            if human_online is not None:
                self._execution_engine_cache.human_online = human_online
            return self._execution_engine_cache

        # Create new engine
        engine = ExecutionEngine(
            agent=self,
            human_online=human_online,
            is_sub_agent=False,
        )

        self._execution_engine_cache = engine
        return engine

    # =========================================================================
    # MAIN ENTRY POINT (your existing a_run should work with this)
    # =========================================================================

    def _live_run_ctx(self, engine, session_id: str):
        """ctx des laufenden Laufs der Session - nur wenn ein lebender Task ihn ausfuehrt (F2).

        Ein ctx mit status 'running' ohne lebenden _owner_task ist ein Ghost (Abbruch,
        Crash, nie iterierter Generator): er wird geheilt und die Nachricht laeuft ueber
        den normalen Auto-Resume-/Neustart-Pfad statt in den Sidecar."""
        rid = engine._session_last_run.get(session_id)
        ctx = engine._active_executions.get(rid) if rid else None
        if ctx is None or ctx.status != "running":
            return None
        task = getattr(ctx, "_owner_task", None)
        if task is not None and not task.done():
            return ctx
        pending = rid in getattr(engine, "_pending_finalize_tasks", {})
        logger.warning(f"[Sidecar] ghost run {rid} in session {session_id} healed")
        ctx.status = "learning" if pending else "paused"
        return None

    def steer(self, session_id: str, text: str) -> bool:
        """Hand a hint to the running run of this session; its next iteration reads it.
        False: no run that can take it is live."""
        engine = self._get_execution_engine()
        rid = getattr(engine, "_session_last_run", {}).get(session_id)
        # Asked before _live_run_ctx: the page engine has no queue, and its contexts look like ghosts there.
        if not hasattr(getattr(engine, "_active_executions", {}).get(rid), "steering"):
            return False
        ctx = self._live_run_ctx(engine, session_id)
        if ctx is None:
            return False
        ctx.steering.append(text)
        return True

    async def _sidecar_ping(self, _run_ctx, query: str, session_id: str, session=None):
        """Ping running session: answer from live ctx. Model has exactly ONE tool: steering.
        steering queues an instruction; the run reads it as a user message in its next iteration.
        The raw query is also persisted to the linear session history (source of truth),
        so the interaction is never lost even if the live run commits without it."""
        if session is not None:
            try:
                await session.add_message({"role": "user", "content": query})
            except Exception as _pe:
                logger.warning(f"Sidecar persist to session history failed: {_pe}")
        steering_tool = {"type": "function", "function": {"name": "steering",
            "description": ("Send an instruction to your OWN main task running in parallel. "
                "It is injected into the running context as a user message so the main run can adapt. "
                "Use ONLY when the ping requires changing/adjusting the ongoing run."),
            "parameters": {"type": "object", "properties": {"instruction": {"type": "string",
                "description": "Instruction for the running task, phrased as a user request."}},
                "required": ["instruction"]}}}
        _msgs = list(_run_ctx.working_history) + [
            {"role": "system", "content": ("SIDECAR: the user pinged you WHILE your main task runs in parallel. "
                "Answer using the full history above, concisely. If the ping requires adjusting the ongoing run, "
                "call the steering tool ONCE with a clear instruction; otherwise just answer in text. Never call other tools.")},
            {"role": "user", "content": query}]
        try:
            resp = await self.a_run_llm_completion(messages=_msgs, model_preference="fast",
                with_context=False, stream=False, do_tool_execution=False, get_response_message=True,
                session_id=session_id, tools=[steering_tool], tool_choice="auto")
        except Exception as _e:
            logger.warning(f"Sidecar ping failed: {_e}")
            return ("", False)
        def _g(o, k):
            return getattr(o, k, None) if not isinstance(o, dict) else o.get(k)
        tool_calls = _g(resp, "tool_calls")
        reply_text = ""
        steered = False
        for tc in (tool_calls or []):
            fn = _g(tc, "function")
            if (_g(fn, "name") if fn is not None else None) != "steering":
                continue
            raw_args = _g(fn, "arguments") or ""
            try:
                instr = (json.loads(raw_args).get("instruction", "") if raw_args else "").strip()
            except Exception:
                instr = str(raw_args).strip()
            if instr:
                _run_ctx.steering.append(instr)
                steered = True
                reply_text = f"Steering-Anweisung an den laufenden Run gesendet: {instr}"
        if not reply_text:
            reply_text = _g(resp, "content") or (resp if isinstance(resp, str) else "")
        return (reply_text or "", steered)

    async def a_run(
        self,
        query: str,
        session_id: str | None = None,
        execution_id: str | None = None,
        human_online: bool = False,
        max_iterations: int = int(os.getenv("DEFAULT_MAX_ITERATIONS",100)),
        get_ctx: bool = False,
        persist_blocking: bool = False,
        **kwargs,
    ) -> str | tuple[str, Any]:
        """
        Main entry point for agent execution.

        Args:
            query: User query
            session_id: Session identifier
            execution_id: For continuing paused execution
            human_online: Allow human-in-the-loop
            max_iterations: Max ReAct iterations (default 100)
            get_ctx: Return (result, ExecutionContext) tuple
            **kwargs: Additional options

        Returns:
            Response string, or (response, ctx) if get_ctx=True
        """
        # Handle defaults: nur eine FEHLENDE session_id folgt der aktiven Session.
        # Ein explizites "default" bleibt "default" (sonst landet z.B. der icli-Chat
        # nach einem Job in der Job-Session).
        if not session_id:
            session_id = getattr(self, "active_session", None) or "default"

        self.active_session = session_id

        is_new_ctx = False
        if query.strip().endswith("#new-ctx"):
            query = query.strip()[:-len("#new-ctx")]
            is_new_ctx = True

        session = await self.session_manager.get_or_create(session_id)
        self.init_session_tools(session)

        engine = self._get_execution_engine(human_online=human_online)

        # Sidecar: session actively running -> answer from live ctx, do NOT disturb the run
        if not execution_id and not is_new_ctx:
            _run_ctx = self._live_run_ctx(engine, session_id)
            if _run_ctx is not None:
                _reply, _ = await self._sidecar_ping(_run_ctx, query, session_id, session=session)
                return (_reply, _run_ctx) if get_ctx else _reply

        # Tolerantes Auto-Resume
        if not execution_id and not is_new_ctx:
            last_run_id = engine._session_last_run.get(session_id)
            if last_run_id:
                try:
                    res = await engine.resume(
                        execution_id=last_run_id,
                        max_iterations=max_iterations,
                        content=query,
                        stream=False
                    )
                    if isinstance(res, str) and res.startswith("Error:"):
                        pass  # Tolerant fallback: Neuer Context wird erstellt
                    else:
                        return (res, engine.get_execution(last_run_id)) if get_ctx else res
                except Exception:
                    pass  # Tolerant fallback

        # Check for resume
        ctx = None
        if execution_id:
            ctx = engine.get_execution(execution_id)

        try:

            # Execute
            result = await engine.execute(
                query=query,
                session_id=session_id,
                max_iterations=max_iterations,
                ctx=ctx,
                get_ctx=get_ctx,
                persist_blocking=persist_blocking,
            )

            return result

        except Exception as e:
            import logging
            import traceback

            logging.error(f"a_run failed: {e}")
            traceback.print_exc()
            return f"Error: {str(e)}"
        finally:
            await self.save()

    # =========================================================================
    # PAUSE / CANCEL / LIST (these should work as-is)
    # =========================================================================

    async def pause_execution(self, execution_id: str) -> dict | None:
        """
        Pause a running execution.

        Args:
            execution_id: The run_id to pause

        Returns:
            Checkpoint dict or None
        """
        engine = self._get_execution_engine()
        ctx = await engine.pause(execution_id)
        return ctx.to_checkpoint() if ctx else None

    async def cancel_execution(self, execution_id: str) -> bool:
        """
        Cancel an execution.

        Args:
            execution_id: The run_id to cancel

        Returns:
            True if cancelled
        """
        engine = self._get_execution_engine()
        return await engine.cancel(execution_id)

    def list_executions(self) -> list[dict]:
        """
        List all active/paused executions.

        Returns:
            List of execution summaries
        """
        engine = self._get_execution_engine()
        return engine.list_executions()

    async def resume_execution(self, execution_id: str, max_iterations: int = int(os.getenv("DEFAULT_MAX_ITERATIONS", 100)),
                               content="", stream=False) -> str:
        """
        Resume a paused execution.

        Args:
            execution_id: The run_id to resume
            max_iterations: Max additional iterations

        Returns:
            Final response
        """
        engine = self._get_execution_engine()
        return await engine.resume(execution_id, max_iterations, content=content, stream=stream)

    def get_execution_state(self, execution_id: str) -> dict | None:
        """
        Get current state of an execution.

        Args:
            execution_id: The run_id

        Returns:
            Checkpoint dict or None
        """
        engine = self._get_execution_engine()
        ctx = engine.get_execution(execution_id)
        return ctx.to_checkpoint() if ctx else None

    def get_resumable_executions(self) -> list[dict]:
        """
        List all paused/max_iterations executions that can be resumed.

        Returns:
            List of execution summaries with run_id, query, status, iteration
        """
        engine = self._get_execution_engine()
        return engine.list_executions()

    def get_all_resumable(self) -> dict:
        """
        Get ALL resumable executions: hot (in-memory) + cold (on disk).
        Total capped to obs.max_runs (default 3). Most recent first.

        Returns:
            {
                "hot": [...],   # in-memory paused executions
                "cold": [...],  # disk-based interrupted runs
                "max_resumable": int,
            }
        """
        engine = self._get_execution_engine()

        hot = [
            {
                "run_id": eid,
                "session_id": ctx.session_id,
                "query": ctx.query[:80],
                "status": ctx.status,
                "iteration": ctx.current_iteration,
                "source": "memory",
            }
            for eid, ctx in engine._active_executions.items()
            if ctx.status in ("paused", "max_iterations")
        ]
        # Sort hot by iteration desc (most progress first)
        hot.sort(key=lambda x: x["iteration"], reverse=True)

        max_total = engine.max_resumable
        remaining = max_total - len(hot)

        cold = []
        if remaining > 0:
            all_cold = engine.get_interrupted_runs()
            for c in all_cold:
                c["source"] = "disk"
            # Sort cold by last_step_id desc (most progress first)
            all_cold.sort(key=lambda x: x["last_step_id"], reverse=True)
            # Exclude any that are already in hot (same run_id)
            hot_ids = {h["run_id"] for h in hot}
            cold = [c for c in all_cold if c["run_id"] not in hot_ids][:remaining]

        return {"hot": hot[:max_total], "cold": cold, "max_resumable": max_total}

    async def resume_last_execution(
        self,
        content: str = "",
        max_iterations: int = int(os.getenv("DEFAULT_MAX_ITERATIONS", 100)),
        stream: bool = False,
        execution_id: str | None = None,
    ):
        """
        Resume last paused/max_iterations execution, or a specific one by ID.

        Args:
            content: Additional user context/prompt for the resumed execution
            max_iterations: Max additional iterations
            stream: If True, return (stream_func, ctx) tuple
            execution_id: Specific execution to resume (None = most recent resumable)

        Returns:
            str or tuple[Callable, ExecutionContext] depending on stream
        """
        engine = self._get_execution_engine()
        resumable = []
        if execution_id is None:
            # Find most recent resumable
            resumable = [
                (eid, ctx) for eid, ctx in engine._active_executions.items()
                if ctx.status in ("paused", "max_iterations")
            ]
        if resumable:
            # Sort by iteration count desc (most progressed = most recent)
            resumable.sort(key=lambda x: x[1].current_iteration, reverse=True)
            execution_id = resumable[0][0]

            return await engine.resume(
                execution_id, max_iterations, content=content, stream=stream
            )

        # 2. Try cold (disk)
        interrupted = engine.get_interrupted_runs()
        if interrupted:
            # Pick the one with most progress
            interrupted.sort(key=lambda x: x["last_step_id"], reverse=True)
            best = interrupted[0]
            if not best["has_snapshot"]:
                return (
                    f"Interrupted run {best['run_id']} found ({best['step_count']} steps) "
                    f"but has no ctx_snapshot. Cannot resume."
                )
            return await engine.resume_from_disk(
                best["run_id"], max_iterations, content=content, stream=stream
            )

        return "Keine resumable Execution gefunden (weder in-memory noch auf Disk)."

    # =========================================================================
    # CORE: a_stream - Voice-First Intelligent Streaming
    # =========================================================================

    async def a_stream(
        self,
        query: str,
        session_id: str | None = None,
        execution_id: str | None = None,
        human_online: bool = False,
        max_iterations: int = int(os.getenv("DEFAULT_MAX_ITERATIONS", 100)),
        user_lightning_model: bool | None = None,
        persist_blocking: bool = False,
        **kwargs,
    ) -> AsyncGenerator[dict, None]:
        """
        Streaming execution - yields chunks during execution.

        Yields:
            dict with 'type' key:
            - {"type": "content", "chunk": "..."}
            - {"type": "tool_start", "name": "..."}
            - {"type": "tool_result", "name": "...", "result": "..."}
            - {"type": "final_answer", "answer": "..."}
            - {"type": "paused", "run_id": "..."}
            - {"type": "done", "success": bool, "final_answer": "..."}
            - {"type": "status", "status_msg": "..."}
        """
        # Nur eine FEHLENDE session_id folgt der aktiven Session (siehe a_run).
        if not session_id:
            session_id = self.active_session or "default"

        self.active_session = session_id

        is_new_ctx = False
        if query.strip().endswith("#new-ctx"):
            query = query.strip()[:-len("#new-ctx")]
            is_new_ctx = True

        # TTFU: Sofortiges Status-Signal an UI (vor jeglichem I/O)
        yield {
            "type": "status",
            "status_msg": "Initializing session",
            "agent": getattr(self.amd, "name", "?"),
        }

        session = await self.session_manager.get_or_create(session_id)
        self.init_session_tools(session)

        # Engine einmalig holen (war vorher doppelt)
        engine = self._get_execution_engine(human_online=human_online)

        # Sidecar: session actively running -> stream answer from live ctx, run untouched
        if not execution_id and not is_new_ctx:
            _run_ctx = self._live_run_ctx(engine, session_id)
            if _run_ctx is not None:
                yield {"type": "status", "status_msg": "Sidecar: answering while main run continues"}
                _reply, _steered = await self._sidecar_ping(_run_ctx, query, session_id, session=session)
                if _steered:
                    yield {"type": "status", "status_msg": "Steering-Anweisung in laufenden Run injiziert"}
                yield {"type": "content", "chunk": _reply}
                yield {"type": "final_answer", "success": True, "answer": _reply}
                return

        # Tolerantes Auto-Resume
        if not execution_id and not is_new_ctx:
            last_run_id = engine._session_last_run.get(session_id)
            if last_run_id:
                try:
                    res = await engine.resume(
                        execution_id=last_run_id,
                        max_iterations=max_iterations,
                        content=query,
                        stream=True
                    )
                    if isinstance(res, tuple) and len(res) == 2 and callable(res[0]):
                        stream_func, resume_ctx = res
                        async for chunk in stream_func(resume_ctx):
                            yield chunk
                        return
                    else:
                        yield {"type": "status", "status_msg": f"Auto-resume info: {res}. Starting fresh."}
                except Exception as e:
                    yield {"type": "status", "status_msg": f"Auto-resume failed: {e}. Starting fresh."}

        # Check for resume
        ctx = None
        if execution_id:
            ctx = engine.get_execution(execution_id)

        try:
            yield {"type": "status", "status_msg": "Preparing execution"}
            # Get stream generator
            stream_func, ctx = await engine.execute_stream(
                query=query,
                session_id=session_id,
                max_iterations=max_iterations,
                ctx=ctx,
                model=os.getenv("LIGHNIGMODEL", self.amd.fast_llm_model) if user_lightning_model else None,
                persist_blocking=persist_blocking,
            )

            # Yield all chunks
            async for chunk in stream_func(ctx):
                yield chunk

        except Exception as e:
            import traceback
            traceback.print_exc()
            yield {"type": "error", "error": str(e)}
        finally:
            await self.save()

    async def a_stream_verbose(
        self,
        query: str,
        session_id: str | None = None,
        execution_id: str | None = None,
        human_online: bool = False,
        max_iterations: int = 100,
        term_width: int = 80,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """
        Zen Terminal CLI Output -- Beautifully formatted streaming agent output.

        Yields ANSI-colored strings for terminal display.
        Zero external dependencies -- pure Python + ANSI escape codes.

        Design: TBJS Terminal v3.0 -- Dark Terminal Variant
        - Monospace aesthetic throughout
        - Phosphor-bright accents on true black
        - Box-drawing frames and semantic glyphs
        - Information-dense, scanline-aware layout
        """

        from toolboxv2.mods.isaa.extras.zen.zen_renderer import ZenRenderer
        renderer = ZenRenderer(term_width=term_width)

        # -- User query header -------------------------------------------------
        yield renderer.render_user_input(query)

        # -- Agent response frame start ----------------------------------------
        yield "\n\n"
        yield renderer.render_agent_start()

        need_new_line = False
        try:
            async for chunk in self.a_stream(
                query=query,
                session_id=session_id,
                execution_id=execution_id,
                human_online=human_online,
                max_iterations=max_iterations,
                **kwargs,
            ):
                chunk_type = chunk.get("type", "")

                # -- Content (LLM token stream) ------------------------------------
                if chunk_type == "content":
                    if need_new_line:
                        yield "\n"
                        need_new_line = False
                    yield renderer.render_content(chunk.get("chunk", ""))

                # -- Reasoning / CoT -----------------------------------------------
                elif chunk_type == "reasoning":
                    need_new_line = True
                    yield renderer.render_reasoning(chunk.get("chunk", ""))

                elif chunk_type == "context_step":
                    yield renderer.render_context_step(
                        mode=chunk.get("mode", "action"),
                        iteration=chunk.get("iter", chunk.get("iteration", 0)),
                        page_version=chunk.get("page_version", 0),
                        tokens_used=chunk.get("tokens_used", 0),
                        tokens_max=chunk.get("tokens_max", 0),
                    )

                # -- Tool start ----------------------------------------------------
                elif chunk_type == "tool_start":
                    yield renderer.render_tool_start(
                        name=chunk.get("name", "unknown"),
                        args=chunk.get("args")
                    )

                # -- Tool result ---------------------------------------------------
                elif chunk_type == "tool_result":
                    result = chunk.get("result", "")
                    duration = chunk.get("duration_ms")
                    yield renderer.render_tool_result(result, duration)

                # -- Tool error ----------------------------------------------------
                elif chunk_type == "tool_error":
                    yield renderer.render_tool_error(chunk.get("error", "Unknown error"))

                # -- Final answer --------------------------------------------------
                elif chunk_type == "final_answer":
                    yield renderer.render_final_answer(chunk.get("answer", ""))

                # -- Paused (human-in-the-loop) ------------------------------------
                elif chunk_type == "paused":
                    yield renderer.render_paused(chunk.get("run_id", "unknown"))

                # -- Max iterations ------------------------------------------------
                elif chunk_type == "max_iterations":
                    yield renderer.render_max_iterations(chunk.get("answer", ""))

                # -- Error ---------------------------------------------------------
                elif chunk_type == "error":
                    yield renderer.render_error(chunk.get("error", "Unknown error"))

                # -- Status update -------------------------------------------------
                elif chunk_type == "status":
                    msg = chunk.get("status_msg", "")
                    if msg:
                        yield renderer.render_status(msg)

                # -- Post-processing -----------------------------------------------
                elif chunk_type == "post_processing":
                    msg = chunk.get("status_msg", "")
                    if msg:
                        yield renderer.render_post_processing(msg)

                # -- Narrator (inline thoughts) ------------------------------------
                elif chunk_type == "narrator":
                    nm = chunk.get("narrator_msg", "")
                    if nm:
                        yield renderer.render_narrator(nm)

                # -- Iteration start -----------------------------------------------
                elif chunk_type == "iteration_start":
                    need_new_line = True
                    yield renderer.render_iteration_start(
                        iteration=chunk.get("iteration", 0),
                        max_iter=chunk.get("max_iter", max_iterations),
                        tokens_used=chunk.get("tokens_used", 0),
                        tokens_max=chunk.get("tokens_max", 0),
                        cache_pct=chunk.get("cache_pct"),
                    )

                # -- Done / Complete -----------------------------------------------
                elif chunk_type == "done":
                    success = chunk.get("success", False)
                    meta = chunk.get("meta", {})
                    meta = {
                        **meta, **chunk
                    }
                    yield renderer.render_done(success, meta)

                # -- Unknown chunk type --------------------------------------------
                else:
                    # Silently skip unknown types or log debug
                    raw = str(chunk)[:200]
                    yield f"\n  {Style.GREY('?')} {Style.GREYBG(f'unknown chunk: {raw}')}\n"
        finally:
            await self.save()

    # =========================================================================
    # CODING: write_patch / write_file (delegated to ExecutionEngine)
    # =========================================================================

    async def write_patch(
        self,
        file_path: str,
        task: str,
        session_id: str = None,
        context_files: list[str] | None = None,
    ) -> str:
        """
        Apply a patch to an existing VFS file using the coding LLM.

        Args:
            file_path: VFS path of the file to patch
            task: Description of what to change and why
            session_id: Session for VFS access
            context_files: Optional additional VFS paths for context

        Returns:
            Result message
        """
        session = await self.session_manager.get_or_create(session_id or self.active_session or "default")
        self.init_session_tools(session)
        engine = self._get_execution_engine()
        engine._current_session = session

        from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionContext
        ctx = ExecutionContext()
        ctx.session_id = session_id

        return await engine._tool_write_patch(
            ctx, file_path=file_path, task=task, context_files=context_files or []
        )

    async def write_file(
        self,
        file_path: str,
        task: str,
        session_id: str = None,
        context_files: list[str] | None = None,
    ) -> str:
        """
        Create a new file in VFS using the coding LLM.

        Args:
            file_path: VFS path for the new file
            task: Spec of what the file should contain
            session_id: Session for VFS access
            context_files: Optional VFS paths for reference

        Returns:
            Result message
        """
        session = await self.session_manager.get_or_create(session_id or self.active_session or "default")
        self.init_session_tools(session)
        engine = self._get_execution_engine()
        engine._current_session = session

        from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionContext
        ctx = ExecutionContext()
        ctx.session_id = session_id

        return await engine._tool_write_new_file(
            ctx, file_path=file_path, task=task, context_files=context_files or []
        )

    # =========================================================================
    # Dreaming - Agent-based Meta-Learning
    # =========================================================================
    async def a_dream(self, config=None) -> dict:
        """
        Run a meta-learning dream cycle (blocking).

        Collects the stream internally and returns the final report dict.

        Usage:
            report = await agent.a_dream(DreamConfig(max_budget=50000))
            report = await agent.a_dream()  # defaults
        """
        final_answer = ""
        async for chunk in self.a_dream_stream(config):
            if chunk.get("type") == "final_answer":
                final_answer = chunk.get("answer", "")
        return {"report": final_answer}

    async def a_dream_stream(self, config=None):
        """
        Streaming dream cycle — identical interface to a_stream().

        Yields the same chunk format (type, agent, iter, tool_start, etc.)
        so icli, TaskView, and any other consumer works unchanged.

        Usage:
            async for chunk in agent.a_dream_stream(DreamConfig()):
                handle(chunk)
        """
        from toolboxv2.mods.isaa.base.dreamer.types import DreamConfig as DreamConfigV3

        if config is None:
            config = DreamConfigV3()
        elif not isinstance(config, DreamConfigV3):
            # Support old DreamConfig by converting
            config = DreamConfigV3(**{k: v for k, v in config.__dict__.items()
                                      if k in DreamConfigV3.__dataclass_fields__})

        dreamer_agent = await self._get_or_create_dreamer_agent()

        # Pre-harvest: parse logs + snapshot current state (no LLM needed)
        from toolboxv2.mods.isaa.base.dreamer.harvest import (
            harvest_from_vfs, get_cutoff,
        )
        from toolboxv2.mods.isaa.base.dreamer.agent import (
            build_dream_query, prepare_dreamer_vfs,
        )
        from toolboxv2.mods.isaa.base.dreamer.prompts import (
            build_dreamer_system_prompt,
        )

        # Get parent session for log access
        parent_session = await self.session_manager.get_or_create(
            self.active_session or "default"
        )
        vfs = parent_session.vfs

        # Harvest logs
        cutoff = get_cutoff(
            max_history_time=config.max_history_time,
            last_run_ts=None,  # TODO: read from VFS /global/.memory/dreamer/last_run
        )
        records = harvest_from_vfs(vfs, "/global/.memory/logs", cutoff)
        if not records:
            # Alte Logs liegen meist VOR dem 72h-Default-Cutoff (es entstehen
            # keine neuen .md mehr) — einmalig ohne Cutoff laden.
            records = harvest_from_vfs(vfs, "/global/.memory/logs", None)

        # Einmalige Migration: alte .md-Logs → Task Map (letzter parse_log-Einsatz).
        # Fuzzy-only Klassifizierung (kein LLM): billig, Unklares landet in 'new'.
        _mig_marker = "/global/.memory/taskmap/.migrated"
        if records and not vfs.read(_mig_marker).get("success"):
            try:
                from toolboxv2.mods.isaa.base.dreamer.run_aggregator import RunAggregator
                _mig_agg = RunAggregator(vfs=vfs, llm_completion_func=None)
                _mig_n = 0
                for _rec in records:
                    _rr = {
                        "run_id": _rec.run_id, "success": _rec.success,
                        "duration_s": 0.0, "total_iterations": 0,
                        "files_modified": [], "skills_matched": [],
                        "parent_run_id": "", "sub_agent_runs": [],
                        "steps": [{"tool_calls": [
                            {"name": _t, "duration_s": 0.0, "status": "ok"}
                            for _t in _rec.tools_used
                        ], "is_resume_point": False, "user_provided_content": ""}],
                    }
                    await _mig_agg.aggregate(_rr, query=_rec.query)
                    _mig_n += 1
                vfs.write(_mig_marker, json.dumps(
                    {"migrated": _mig_n, "ts": time.time()}))
            except Exception as _mig_err:
                logging.getLogger("isaa.dreamer_v3").warning(
                    f"taskmap migration failed: {_mig_err}")

        # Snapshots
        sm = self.session_manager.skills_manager if hasattr(self.session_manager, 'skills_manager') else None
        rule_set = getattr(parent_session, 'rule_set', None)

        harvest_data = {
            "records": records,
            "skill_snapshot": sm.to_checkpoint() if sm else {},
            "rule_snapshot": rule_set.to_checkpoint() if rule_set else {},
            "persona_snapshot": {},  # loaded from VFS by dreamer tools
        }

        # Report: before-snapshot (counts + capabilities) for the dashboard
        from toolboxv2.mods.isaa.base.dreamer.report import (
            collect_system_snapshot, collect_taskmap_overview,
            build_dream_report_html, write_dream_report,
        )
        import time as _rtime
        _report_before = collect_system_snapshot(sm, rule_set, {})
        _dream_t0 = _rtime.time()

        # Setup dreamer session + VFS
        import time as _time
        dreamer_session_id = f"dreamer_{self.amd.name}_{int(_time.time())}"
        dreamer_session = await dreamer_agent.session_manager.get_or_create(dreamer_session_id)
        dreamer_agent.init_session_tools(dreamer_session)
        prepare_dreamer_vfs(dreamer_session.vfs, harvest_data)

        # Build system prompt with context
        skill_count = len(sm.skills) if sm else 0
        active_count = sum(1 for s in sm.skills.values() if s.is_active()) if sm else 0
        rule_count = len(rule_set.situation_rules) if rule_set else 0

        system_prompt = build_dreamer_system_prompt(
            parent_agent_name=self.amd.name,
            budget=config.max_budget,
            harvest_window=f"last {config.max_history_time or 72}h",
            record_count=len(records),
            skill_count=skill_count,
            active_count=active_count,
            rule_count=rule_count,
            persona_count=0,
        )

        # Override dreamer agent system message for this run
        dreamer_agent.amd.system_message = system_prompt

        # Build the dream query
        query = build_dream_query(
            config=config,
            record_count=len(records),
            skill_count=skill_count,
            rule_count=rule_count,
        )

        # Stream the dream run like any other agent run
        _final_answer = ""
        async for chunk in dreamer_agent.a_stream(
            query=query,
            session_id=dreamer_session_id,
            max_iterations=150,
        ):
            # Enrich chunks with dream metadata
            chunk["_dream"] = True
            chunk["_dream_id"] = dreamer_session_id
            chunk["_parent_agent"] = self.amd.name
            if chunk.get("type") == "final_answer":
                _final_answer = chunk.get("answer", "") or _final_answer
            elif chunk.get("type") == "done":
                _final_answer = chunk.get("final_answer", "") or _final_answer
            yield chunk

        # ── End-of-dream HTML dashboard report for the user ──
        try:
            from datetime import datetime as _dt
            _handler = getattr(self, "_dreamer_tool_handler", None)
            _actions = dict(getattr(_handler, "_report", {}) or {}) if _handler else {}
            _report_after = collect_system_snapshot(sm, rule_set, {})
            _taskmap = collect_taskmap_overview(vfs)
            _html = build_dream_report_html(
                meta={
                    "agent": self.amd.name,
                    "timestamp": _dt.now().strftime("%Y-%m-%d %H:%M"),
                    "duration_s": _rtime.time() - _dream_t0,
                },
                before=_report_before,
                after=_report_after,
                actions_report=_actions,
                taskmap=_taskmap,
                final_answer=_final_answer,
            )
            _report_path = write_dream_report(vfs, _html, agent_name=self.amd.name)
            yield {
                "type": "dream_report",
                "path": _report_path,
                "_dream": True,
                "_dream_id": dreamer_session_id,
                "_parent_agent": self.amd.name,
            }
        except Exception as _rep_err:
            yield {
                "type": "dream_report",
                "path": "",
                "error": str(_rep_err),
                "_dream": True,
                "_dream_id": dreamer_session_id,
                "_parent_agent": self.amd.name,
            }


        # ── GAP 1: Post-dream auto-checkpoint ──
        try:
            await self._post_dream_checkpoint(dreamer_session_id)
        except Exception as _post_err:
            logger.warning(f"[Dreamer] Post-dream checkpoint hook failed: {_post_err}")

    async def _post_dream_checkpoint(self, dreamer_session_id: str):
        """
        Propagate dreamer-evolved skills back to parent SkillsManager
        and save an auto-checkpoint after the dream cycle.

        GAP 1 fix: ensures evolved/created/deleted skills survive restarts.
        Called automatically at the end of a_dream_stream().
        """
        import time as _t
        _cp_start = _t.time()

        # ── Step 1: Propagate Dreamer handler._skills → parent SkillsManager ──
        _handler = getattr(self, "_dreamer_tool_handler", None)
        if _handler and hasattr(self.session_manager, "skills_manager"):
            sm = self.session_manager.skills_manager
            evolved = 0
            created = 0

            # Dreamer handler._skills is a dict[str, Skill] (or duck-typed)
            for skill_id, dream_skill in getattr(_handler, "_skills", {}).items():
                existing = sm.skills.get(skill_id)

                if existing is None:
                    # New skill created by Dreamer → import into parent
                    if hasattr(dream_skill, "to_dict"):
                        from toolboxv2.mods.isaa.base.Agent.skills import Skill
                        try:
                            sm.skills[skill_id] = Skill.from_dict(dream_skill.to_dict())
                            created += 1
                        except Exception:
                            pass
                else:
                    # Existing skill evolved → copy instruction + stats back
                    if getattr(dream_skill, "instruction", None) != existing.instruction:
                        existing.instruction = getattr(dream_skill, "instruction", existing.instruction)
                        existing._version = getattr(dream_skill, "_version", getattr(existing, "_version", 1))
                        evolved += 1

                    # Sync stats
                    for attr in ("confidence", "success_count", "failure_count", "total_uses"):
                        val = getattr(dream_skill, attr, None)
                        if val is not None:
                            setattr(existing, attr, val)

            if hasattr(sm, "_skill_embeddings_dirty"):
                sm._skill_embeddings_dirty = True

            logger.info(
                f"[Dreamer] Post-dream skill propagation: {created} new, {evolved} evolved"
            )

        # ── Step 2: Auto-Checkpoint ──
        if hasattr(self, "checkpoint_manager") and self.checkpoint_manager:
            try:
                cp_path = await self.checkpoint_manager.save_current()
                logger.info(
                    f"[Dreamer] Auto-checkpoint saved after dream "
                    f"({round(_t.time() - _cp_start, 2)}s): {cp_path}"
                )
            except Exception as _cp_err:
                logger.warning(f"[Dreamer] Auto-checkpoint failed: {_cp_err}")
        else:
            logger.warning("[Dreamer] No checkpoint_manager available — post-dream state NOT saved")


    def _load_skills_from_vfs_checkpoint(self):
        """
        GAP 3: Load skills from /global/.memory/skills_checkpoint.json
        if it exists and is newer than the last .pkl checkpoint.

        This is a fallback mechanism for when the Dreamer wrote a VFS
        checkpoint but the parent auto-checkpoint (GAP 1) failed or
        was not reached (crash).
        """
        try:
            session = self.session_manager.get(self.active_session or "default")
            vfs = getattr(session, "vfs", None)
            if not vfs:
                return

            import json as _json
            from pathlib import Path as _Path
            from datetime import datetime as _dt

            # Check if VFS checkpoint exists
            checkpoint_data = None
            try:
                raw = vfs.read("/global/.memory/skills_checkpoint.json")
                if raw:
                    checkpoint_data = _json.loads(raw)
            except Exception:
                return  # No VFS checkpoint file

            if not checkpoint_data or "skills" not in checkpoint_data:
                return

            sm = self.session_manager.skills_manager if hasattr(self.session_manager, "skills_manager") else None
            if not sm:
                return

            vfs_skills = checkpoint_data.get("skills", {})
            imported = 0

            from toolboxv2.mods.isaa.base.Agent.skills import Skill
            for skill_id, skill_data in vfs_skills.items():
                # Skip predefined skills (they are loaded from code)
                if skill_data.get("source") == "predefined":
                    continue
                # Only import if not already in memory
                if skill_id not in sm.skills:
                    try:
                        sm.skills[skill_id] = Skill.from_dict(skill_data)
                        imported += 1
                    except Exception:
                        pass

            if imported > 0:
                if hasattr(sm, "_skill_embeddings_dirty"):
                    sm._skill_embeddings_dirty = True
                logger.info(f"[Dreamer] Loaded {imported} skills from VFS checkpoint fallback")
        except Exception as _e:
            logger.debug(f"[Dreamer] VFS skills checkpoint load skipped: {_e}")

    async def _get_or_create_dreamer_agent(self):
        """Get or create the DreamerAgent (a standalone FlowAgent)."""
        if hasattr(self, '_dreamer_agent') and self._dreamer_agent is not None:
            return self._dreamer_agent

        from toolboxv2.mods.isaa.base.dreamer.agent import create_dreamer_agent_config
        from toolboxv2.mods.isaa.base.dreamer.tools import get_all_dream_tool_definitions
        from toolboxv2.mods.isaa.base.dreamer.tool_handler import DreamerToolHandler

        # Get ISAA module for builder access
        try:
            from toolboxv2 import get_app
            isaa = get_app().get_mod("isaa")
        except Exception:
            isaa = None

        agent_config = create_dreamer_agent_config(
            parent_name=self.amd.name,
            parent_fast_model=self.amd.fast_llm_model,
        )

        if isaa:
            # Use ISAA builder pattern (gets memory, web search, etc.)
            builder = isaa.get_agent_builder(
                name=agent_config["name"],
                add_base_tools=True,
                with_dangerous_shell=False,
            )
            builder.with_models(
                agent_config["fast_llm_model"],
                agent_config["complex_llm_model"],
            )
            builder.with_stream(True)

            # Set dreamer-specific temperature
            persona_cfg = agent_config.get("persona", {})
            if persona_cfg.get("temperature") is not None:
                builder.with_temperature(persona_cfg["temperature"])

            # Build the agent
            dreamer_agent = await builder.build()

            # Register in ISAA so it's visible
            await isaa.register_agent(builder)
        else:
            # Standalone fallback (no ISAA module)
            from toolboxv2.mods.isaa.base.Agent.builder import FlowAgentBuilder, AgentConfig
            config = AgentConfig(
                name=agent_config["name"],
                fast_llm_model=agent_config["fast_llm_model"],
                complex_llm_model=agent_config["complex_llm_model"],
            )
            dreamer_agent = await FlowAgentBuilder(config=config).build()

        # Apply dreamer persona so PersonaRouter doesn't override with product_owner
        from toolboxv2.mods.isaa.base.dreamer.agent import (
            DREAMER_PERSONA_PROFILE, DREAMER_PERSONA_KEYWORDS,
        )
        try:
            from toolboxv2.mods.isaa.base.Agent.personas import PersonaProfile
            dreamer_persona = PersonaProfile(
                name=DREAMER_PERSONA_PROFILE["name"],
                prompt_modifier=DREAMER_PERSONA_PROFILE["prompt_modifier"],
                model_preference=DREAMER_PERSONA_PROFILE["model_preference"],
                temperature=DREAMER_PERSONA_PROFILE["temperature"],
                max_iterations_factor=DREAMER_PERSONA_PROFILE["max_iterations_factor"],
                verification_level=DREAMER_PERSONA_PROFILE["verification_level"],
                source="default",
            )
            # Set as the default persona on the dreamer's engine
            # This prevents PersonaRouter from matching "product_owner" or other personas
            if hasattr(dreamer_agent, '_execution_engine_cache') and dreamer_agent._execution_engine_cache:
                engine = dreamer_agent._execution_engine_cache
                engine._persona_router.personas["dreamer_analyst"] = dreamer_persona
            # Also register keywords so if the router runs, it picks dreamer_analyst
            if hasattr(dreamer_agent, 'amd'):
                dreamer_agent.amd._dreamer_persona = dreamer_persona
                dreamer_agent.amd._dreamer_keywords = DREAMER_PERSONA_KEYWORDS
        except ImportError:
            pass  # PersonaProfile not available — persona will be "default"

        # Register dream_* tools as callable functions on the agent
        # The tool handler holds references to parent's skills/rules/personas
        # and will be re-initialized on each dream run with fresh harvest data
        self._dreamer_agent = dreamer_agent
        self._register_dream_tools(dreamer_agent)

        return dreamer_agent

    def _register_dream_tools(self, dreamer_agent):
        """Register ONLY the master dream_act tool — defeats slot eviction."""

        from toolboxv2.mods.isaa.base.dreamer.tool_handler import DreamerToolHandler
        from toolboxv2.mods.isaa.base.dreamer.tools import DREAM_ACT_TOOL

        sm = self.session_manager.skills_manager if hasattr(self.session_manager, 'skills_manager') else None

        def _taskmap_vfs():
            try:
                session = self.session_manager.get(self.active_session or "default")
                return getattr(session, "vfs", None)
            except Exception:
                return None
        def _memory_instance():
            try:
                session = self.session_manager.get(self.active_session or "default")
                return getattr(session, "_memory", None)
            except Exception:
                return None

        handler = DreamerToolHandler(
            skills = dict(sm.skills) if sm else {},
            rules = {},
            patterns = [],
            personas = {},
            records = [],
            vfs_provider = _taskmap_vfs,
            session_manager_provider = lambda: self.session_manager,
            memory_provider = _memory_instance,
            agent_name = self.amd.name,
        )
         # Handler für dream() Dashboard zugänglich machen
        self._dreamer_tool_handler = handler
         # EIN Wrapper → EIN Master-Tool

        async def dream_act_wrapper(action: str, payload: dict | None = None):
            # async: memory actions (query_memory, crystallize_memory,
            # create_memories) need await; all others route to sync handle_act.
            return await handler.handle_act_async(action, payload)


        dreamer_agent.add_tool(
            tool_func = dream_act_wrapper,
            name = DREAM_ACT_TOOL["function"]["name"],  # "dream_act"
            description = DREAM_ACT_TOOL["function"]["description"],
            category = ["dream"],
        )

    # =========================================================================
    # audio processing
    # =========================================================================
    def setup_audio(
        self,
        tts_config: TTSConfig | None = None,
        player: str = "null",  # "local" | "web" | "null"
        web_queue_size: int = 50,
        enable_enhancement: bool = False,
    ) -> AudioStreamPlayer:
        """
        Aktiviert Audio-Output für diesen Agent.

        Nach dem Call:
          - speak() Tool ist registriert
          - System-Prompt hat den Audio-Contract
          - self._audio_player ist gesetzt

        Args:
            tts_config:  TTSConfig, default = GROQ_TTS "autumn"
            player:      "local"  → sounddevice Hardware
                         "web"    → WebPlayer relay für WS-Streaming
                         "null"   → NullPlayer (testing / headless)
            web_queue_size: Max queue depth für WebPlayer

        Returns:
            AudioStreamPlayer — `await player.start()` muss danach gecallt werden.

        Example (lokal):
            player = agent.setup_audio(player="local")
            await player.start()

        Example (WebSocket relay):
            web = WebPlayer(max_queue=50)
            player = agent.setup_audio(player="web")
            # player.player ist der WebPlayer
            await player.start()
            async for chunk, meta in web.iter_chunks():
                await ws.send_bytes(chunk)
        """
        backend_map = {
            "local": LocalPlayer(),
            "web": WebPlayer(max_queue=web_queue_size),
            "null": NullPlayer(),
        }
        player_backend = backend_map.get(player, NullPlayer())

        self._audio_player = setup_isaa_audio(
            agent=self,
            tts_config=tts_config,
            player_backend=player_backend,
            enable_enhancement=enable_enhancement,
            session_id=self.active_session or "default",
        )
        return self._audio_player

    @property
    def audio_player(self) -> AudioStreamPlayer | None:
        return getattr(self, "_audio_player", None)

    def set_audio_player_device(self, device=-1):
        if device == -1:
            import sounddevice as sd
            for i, dev in enumerate(sd.query_devices()):
                if dev["max_output_channels"] > 0:
                    print(f"[{i}] {dev['name']}  ({dev['default_samplerate']}Hz)")
        else:
            player = self.audio_player
            if player is None:
                if AGENT_VERBOSE:
                    print("first run setup_audio")
                    return
            if hasattr(player.player, "device"):
                player.player.device = device
            else:
                print(f"not local player player is {player.player.__class__.__name__}")

    async def a_stream_audio(
        self,
        audio_chunks: Generator[bytes, None, None],
        session_id: str = "default",
        language: str = "en",
        **kwargs,
    ) -> AsyncGenerator[bytes, None]:
        """
        Process a stream of audio chunks through the agent.

        Use this for real-time audio processing where you want
        to yield audio output as soon as possible.

        Args:
            audio_chunks: Generator yielding audio byte chunks
            session_id: Session identifier
            language: Response language ("en", "de")
            **kwargs: Additional options

        Yields:
            Audio bytes chunks for immediate playback
        """
        from toolboxv2.mods.isaa.base.audio_io.audioIo import process_audio_stream

        # futool wrp wit arg log user_lightning_model=True for self.a_stream_verbose
        self.active_session = session_id
        async for chunk in process_audio_stream(
            audio_chunks, self.a_stream_verbose, language=language, **kwargs
        ):
            yield chunk

    async def a_audio(
        self,
        audio: Union[bytes, Path, str],
        session_id: str = "default",
        language: str = "en",
        **kwargs,
    ) -> tuple[bytes | None, str, list, dict]:
        """
        Process a complete audio file/buffer through the agent.

        This function handles the full pipeline:
        1. Audio input (file, bytes, or path)
        2. Understanding (STT or native audio model)
        3. Processing (your agent logic via processor callback)
        4. Response generation (TTS or native audio model)

        Args:
            audio: Audio input (bytes, file path, or Path object)
            session_id: Session identifier
            language: Response language ("en", "de")
            **kwargs: Additional options

        Returns:
            Audio bytes for playback
        """
        from toolboxv2.mods.isaa.base.audio_io.audioIo import process_audio_raw

        self.active_session = session_id
        result = await process_audio_raw(
            audio, self.a_stream_verbose, language=language, **kwargs
        )
        # text_input = result.text_input
        text_output = result.text_output
        audio_output = result.audio_output
        tool_calls = result.tool_calls
        metadata = result.metadata

        return audio_output, text_output, tool_calls, metadata

    @staticmethod
    async def tts(text: str, language: str = "en", **kwargs) -> "TTSResult":
        from toolboxv2.mods.isaa.base.audio_io.Tts import TTSResult, synthesize

        return synthesize(text, language=language, **kwargs)

    @staticmethod
    async def stt(
        audio: Union[bytes, Path, str], language: str = "en", **kwargs
    ) -> "STTResult":
        from toolboxv2.mods.isaa.base.audio_io.Stt import STTResult, transcribe

        return transcribe(audio, language=language, **kwargs)

    # =========================================================================
    # TOOL MANAGEMENT
    # =========================================================================

    def add_tool(
        self,
        tool_func: Callable,
        name: str | None = None,
        description: str | None = None,
        category: list[str] | str | None = None,
        flags: dict[str, bool] | None = None,
        live_test_inputs=None,
        cleanup_func=None,

        result_contract=None,
        allow_none: bool = "None",
        allow_empty_string: bool = "None",
        expected_type: type = "None" ,
        semantic_check_hint: str = "None",
        session_id: str | None = None,
        **kwargs,
    ):
        """Register a tool."""
        # Audit-Log: Tool Added to Agent
        try:
            tool_name = name or (tool_func.__name__ if hasattr(tool_func, '__name__') else "unknown")
            get_app("audit-isaa").audit_logger.log_action(
                user_id="system",
                action="agent.tool_added",
                resource=f"/agent/agents/{self.amd.name}/tools",
                status="SUCCESS",
                agent_name=self.amd.name,
                tool_name=tool_name,
                category=category if isinstance(category, list) else [category] if category else [],
            )
        except Exception:
            pass

        if result_contract is None:
            result_contract = {}
            if allow_none != "None":
                result_contract["allow_none"] = allow_none
            if allow_empty_string != "None":
                result_contract["allow_empty_string"] = allow_empty_string
            if expected_type != "None":
                result_contract["expected_type"] = expected_type
            if semantic_check_hint != "None":
                result_contract["semantic_check_hint"] = semantic_check_hint
        self.tool_manager.register(
            func=tool_func,
            name=name,
            description=description,
            category=category,
            flags=flags,
            live_test_inputs=live_test_inputs,
            cleanup_func=cleanup_func,
            result_contract=result_contract,
            session_id=session_id,
        )

    def remove_tool(self, name: str):
        """Remove a tool."""
        self.tool_manager.un_register(name)

    @property
    def system_knowledge(self) -> bool:
        """Does this agent know the ToolBox and build mods and flows? (extras/system_knowledge)"""
        from toolboxv2.mods.isaa.extras.system_knowledge import effective
        return effective(self.amd.name, self.amd.system_knowledge)

    def set_system_knowledge(self, enabled: bool | None) -> bool:
        """Switch it on or off, or back to the default with None. Counts from the next run on and is saved with the
        agent. Returns what is in effect."""
        from toolboxv2.mods.isaa.extras import system_knowledge
        self.amd.system_knowledge = system_knowledge.valid(enabled)
        save = getattr(self, "_save_system_knowledge", None)  # set by the isaa module
        if save is not None:
            save(enabled)
        system_knowledge.sync(self)
        return self.system_knowledge

    @property
    def npx_skills(self) -> bool:
        """Does this agent read the skills installed with ``npx skills add``? (extras/npx_skills)"""
        from toolboxv2.mods.isaa.extras.npx_skills import effective
        return effective(self.amd.name, self.amd.npx_skills)

    def set_npx_skills(self, enabled: bool | None) -> bool:
        """Switch it on or off, or back to the default with None. Counts from the next run on and is saved with the
        agent. Returns what is in effect."""
        from toolboxv2.mods.isaa.extras import npx_skills
        self.amd.npx_skills = npx_skills.valid(enabled)
        save = getattr(self, "_save_npx_skills", None)  # set by the isaa module
        if save is not None:
            save(enabled)
        return self.npx_skills

    def add_tools(self, tools: list[dict]):
        """Register multiple tools."""
        for tool in tools:
            self.add_tool(**tool)

    def remove_tools(self, names: list[str]):
        """Remove multiple tools."""
        if names is None:
            return
        for name in names:
            if isinstance(name, dict):
                name = name.get("name")
            if name:
                self.remove_tool(name)

    def get_tool(self, name: str) -> Callable | None:
        """Get tool function by name."""
        return self.tool_manager.get_function(name)

    # =========================================================================
    # SESSION TOOLS INITIALIZATION
    # =========================================================================

    def clear_session_history(self, session_id: str = None):
        session_id = session_id or self.active_session
        _session = self.session_manager.get(session_id)
        if _session:
            _session.clear_history()

    def init_session_tools(self, session: "AgentSessionV2"):
        """
        Register VFS tools for the agent session.

        Primary tools (cover ~18 former individual tools):
          vfs_shell — all filesystem operations
          vfs_view — context window / scroll control

        Specialist tools (kept separate — complex params or async/flagged):
          mount/unmount/refresh/sync  |  share  |  docker
          fs_copy (real filesystem) | vfs_diagnostics (async LSP)
          history  |  situation/rules  |  local code execution
        """
        # Persona des Agenten in JEDE Session (vfs_guide.md), nicht nur in 'default' - auch in
        # Sessions, deren Tools schon stehen
        persona = getattr(self, "_persona_section", "")
        vfs = getattr(session, "vfs", None)
        if isinstance(persona, str) and persona and vfs is not None \
                and getattr(vfs, "_persona_section", "") != persona and hasattr(vfs, "set_persona_section"):
            vfs.set_persona_section(persona)
        if hasattr(session, "sync_vault"):
            session.sync_vault()

        if session.tools_initialized:
            return

        from toolboxv2.mods.isaa.base.patch.vfs_shell_tool import (
            make_vfs_shell,
            make_vfs_view,
        )

        # ── Build the two primary tools ────────────────────────────────────
        vfs_shell_fn = make_vfs_shell(session)
        vfs_view_fn = make_vfs_view(session)

        from functools import partial
        _raw_search_vfs = partial(search_vfs, vfs=session.vfs)

        async def search_vfs_fn(query: str = "", **kw):
            """search_vfs upgrade:
            1. exact substring/regex search (fast, unchanged)
            2. semantic fallback via VFSIndex memory space when exact search
               finds nothing (same machinery as agent recall)
            3. never returns a bare [] — an empty result includes the VFS
               top-level structure so the agent has a next step instead of
               retrying query variants into a dead end.
            """
            from dataclasses import asdict, is_dataclass

            results = _raw_search_vfs(query=query, **kw)
            out = [asdict(r) if is_dataclass(r) else dict(r) for r in results]
            if out:
                return out

            # semantic fallback over indexed session files
            try:
                from toolboxv2.mods.isaa.base.Agent.vfs_memory_bridge import (
                    vfs_index_space,
                )

                space = vfs_index_space(session.agent_name, session.session_id)
                sem = await session._memory.query(
                    query, space, query_params={"k": 5, "min_similarity": 0.25}
                )
                seen = set()
                for block in sem or []:
                    for h in block.get("hits", []):
                        meta = h.get("meta", {}) if isinstance(h.get("meta"), dict) else {}
                        vpath = meta.get("vfs_path") or (meta.get("source") or "")[4:]
                        if not vpath or vpath in seen:
                            continue
                        seen.add(vpath)
                        snippet = (h.get("content") or "").strip()[:200]
                        out.append({
                            "path": vpath,
                            "filename": vpath.rsplit("/", 1)[-1],
                            "match_type": "semantic",
                            "snippet": snippet,
                            "score": round(float(h.get("score", 0) or 0), 3),
                        })
            except Exception:
                pass
            if out:
                return out

            # empty → return structure + guidance, not a dead end
            try:
                top = sorted({
                    "/" + p.strip("/").split("/", 1)[0]
                    for p in list(session.vfs.files.keys())
                    + list(getattr(session.vfs, "directories", {}) or {})
                    if p and p != "/"
                })[:20]
            except Exception:
                top = []
            return [{
                "path": "/",
                "match_type": "hint",
                "hint": (
                    f"No exact or semantic matches for '{query}'. "
                    "Try a broader/shorter query, mode='filename', or "
                    "find_files('*') to list files. Top-level structure below."
                ),
                "structure": top,
            }]

        async def index_global_memory_fn(only_new: bool = True):
            from toolboxv2.mods.isaa.base.Agent.vfs_memory_bridge import (
                index_global_memory,
            )

            return await index_global_memory(session._memory, only_new=only_new)

        # ── Web Shell (optional) ──────────────────────────────────────────
        web_shell_fn = None
        parent = vars(session).get("parent_session")       # sub-agent: shares the web shell too
        if self.amd.web_config.enable_web and parent is None:
            try:
                from toolboxv2.mods.isaa.base.patch.web_shell_tool import make_web_shell
                web_shell_fn = make_web_shell(
                    session,
                    headless=self.amd.web_config.web_headless,
                    single_site=self.amd.web_config.web_single_site,
                    trusted_sites=self.amd.web_config.web_trusted_sites,
                    enable_ocr=True,
                )
                session._web_shell_fn = web_shell_fn
            except Exception as e:
                logger.error(e)
                self.amd.web_config.enable_web = False

        # ── Filesystem copy helpers (real FS ↔ VFS) ───────────────────────
        def fs_copy_to_vfs(
            local_path: str,
            vfs_path: str | None = None,
            allowed_dirs: list[str] | None = None,
            max_size_bytes: int = 1024 * 1024,
        ) -> dict:
            """Copy a file from the real filesystem into VFS.
            Security: only reads from allowed_dirs if specified."""
            return session.vfs.load_from_local(
                local_path=local_path,
                vfs_path=vfs_path,
                allowed_dirs=allowed_dirs,
                max_size_bytes=max_size_bytes,
            )

        def fs_copy_from_vfs(
            vfs_path: str,
            local_path: str,
            allowed_dirs: list[str] | None = None,
            overwrite: bool = False,
            create_dirs: bool = True,
        ) -> dict:
            """Copy a file from VFS to the real filesystem.
            Security: only writes to allowed_dirs if specified."""
            return session.vfs.save_to_local(
                vfs_path=vfs_path,
                local_path=local_path,
                allowed_dirs=allowed_dirs,
                overwrite=overwrite,
                create_dirs=create_dirs,
            )

        def fs_copy_dir_from_vfs(
            vfs_path: str,
            local_path: str,
            overwrite: bool = False,
            allowed_dirs: list[str] | None = None,
        ) -> str:
            """Recursively export a VFS directory to the real filesystem."""
            if not session.vfs._is_directory(vfs_path):
                return f"VFS path is not a directory: `{vfs_path}`"
            vfs_path = session.vfs._normalize_path(vfs_path)
            prefix = vfs_path.rstrip("/") + "/"
            files_to_copy = [
                (fp, fp[len(prefix):])
                for fp in session.vfs.files
                if fp.startswith(prefix)
            ]
            if not files_to_copy:
                return f"No files found in `{vfs_path}`"
            ok_count, errors = 0, []
            os.makedirs(local_path, exist_ok=True)
            for vfs_fp, rel_path in files_to_copy:
                target = os.path.join(local_path, rel_path.replace("/", os.sep))
                r = session.vfs.save_to_local(
                    vfs_path=vfs_fp, local_path=target,
                    allowed_dirs=allowed_dirs, overwrite=overwrite, create_dirs=True,
                )
                if r["success"]:
                    ok_count += 1
                else:
                    errors.append(f"{rel_path}: {r['error']}")
            if errors:
                return (
                    f"⚠️ Partial: {ok_count} files copied\\n"
                    + "\\n".join(f"  - {e}" for e in errors[:5])
                )
            return f"Exported {ok_count} files from `{vfs_path}` → `{local_path}`"

        # ── Mount / unmount / sync ─────────────────────────────────────────
        def vfs_mount(
            local_path: str,
            vfs_path: str = "/project",
            allowed_extensions: list[str] | None = None,
            exclude_patterns: list[str] | None = None,
            readonly: bool = False,
            auto_sync: bool = True,
        ) -> dict:
            """Mount a local folder as a shadow into VFS (lazy loading — no content until opened)."""
            return session.vfs.mount(
                local_path=local_path, vfs_path=vfs_path,
                allowed_extensions=allowed_extensions, exclude_patterns=exclude_patterns,
                readonly=readonly, auto_sync=auto_sync,
            )

        def vfs_unmount(vfs_path: str, save_changes: bool = True) -> dict:
            """Unmount a shadow mount, optionally saving all dirty files to disk."""
            return session.vfs.unmount(vfs_path, save_changes=save_changes)

        def vfs_refresh_mount(vfs_path: str, skip_rescan: bool = False) -> dict:
            """Re-scan a mount to detect new / deleted files on disk."""
            return session.vfs.refresh_mount(vfs_path, skip_rescan)

        def vfs_sync_all() -> dict:
            """Sync all modified VFS files back to disk."""
            return session.vfs.sync_all()

        # ── Sharing ───────────────────────────────────────────────────────
        def vfs_share_create(
            vfs_path: str,
            readonly: bool = False,
            expires_hours: float | None = None,
        ) -> dict:
            """Create a shareable ID for a VFS directory."""
            from toolboxv2.mods.isaa.base.patch.power_vfs import get_sharing_manager
            return get_sharing_manager().create_share(session.vfs, vfs_path, readonly, expires_hours)

        def vfs_share_list() -> list:
            """List all VFS directories currently shared with this agent."""
            from toolboxv2.mods.isaa.base.patch.power_vfs import get_sharing_manager
            shares = get_sharing_manager().list_shares_for_agent(session.agent_name)
            return [{"id": s.share_id, "path": s.source_path, "owner": s.source_agent} for s in shares]

        def vfs_share_mount(share_id: str, mount_point: str | None = None) -> dict:
            """Mount a shared directory from another agent/session into your VFS."""
            from toolboxv2.mods.isaa.base.patch.power_vfs import get_sharing_manager
            return get_sharing_manager().mount_share(session.vfs, share_id, mount_point)

        # ── VFS Revert ────────────────────────────────────────────────
        def vfs_revert(
            mode: str = "all",
            path: str | None = None,
            step_id: int | None = None,
            delta_index: int | None = None,
            run_id: str | None = None,
        ) -> dict:
            """Revert VFS changes tracked by the observability layer.

            Modes:
              delta  — revert a single change by delta_index
              step   — revert all changes from one execution step
              file   — revert all changes to a specific file (optionally since step_id)
              dir    — revert all changes under a directory prefix
              all    — revert everything (optionally since step_id)

            If run_id is given, loads deltas from a persisted obs run first
            (useful for reverting changes from a previous execution).
            All reverts auto-sync to disk for mounted files.

            Args:
                mode:        'delta' | 'step' | 'file' | 'dir' | 'all'
                path:        Required for file/dir modes
                step_id:     Required for step mode, optional filter for others
                delta_index: Required for delta mode
                run_id:      Optional — load deltas from a past run before reverting
            """
            vfs = session.vfs

            # If run_id given, use obs to load + revert
            if run_id is not None:
                obs = getattr(self, 'obs', None) or getattr(getattr(self, 'agent', None), 'obs', None)
                if obs is None:
                    return {"success": False, "error": "ObservabilityLayer not available"}
                return obs.revert_from_run(
                    run_id=run_id, vfs=vfs, mode=mode,
                    path=path, step_id=step_id, delta_index=delta_index,
                )

            # Direct VFS revert (current run deltas)
            if mode == "delta":
                if delta_index is None:
                    return {"success": False, "error": "delta_index required"}
                return vfs.revert_delta(delta_index)
            elif mode == "step":
                if step_id is None:
                    return {"success": False, "error": "step_id required"}
                return vfs.revert_step(step_id)
            elif mode == "file":
                if path is None:
                    return {"success": False, "error": "path required"}
                return vfs.revert_file(path, to_step=step_id)
            elif mode == "dir":
                if path is None:
                    return {"success": False, "error": "path required"}
                return vfs.revert_dir(path, to_step=step_id)
            elif mode == "all":
                return vfs.revert_all(to_step=step_id)
            return {"success": False, "error": f"Unknown mode: {mode}"}

        def vfs_change_log(
            path: str | None = None,
            step_id: int | None = None,
            run_id: str | None = None,
            compact: bool = True,
        ) -> list[dict]:
            """View the VFS change log — all tracked file mutations.

            Args:
                path:     Filter by file path
                step_id:  Filter by execution step
                run_id:   Load from a persisted run (obs layer)
                compact:  If True, omit before/after content (just metadata)

            Returns:
                List of delta dicts
            """
            vfs = session.vfs

            if run_id is not None:
                obs = getattr(self, 'obs', None) or getattr(getattr(self, 'agent', None), 'obs', None)
                if obs is None:
                    return [{"error": "ObservabilityLayer not available"}]
                deltas = obs.get_run_deltas(run_id)
            else:
                deltas = vfs.get_change_log(path=path, step_id=step_id)

            # Apply filters for run_id case
            if run_id is not None:
                if path is not None:
                    n_path = vfs._normalize_path(path)
                    deltas = [d for d in deltas if d.get("path") == n_path]
                if step_id is not None:
                    deltas = [d for d in deltas if d.get("step_id") == step_id]

            if compact:
                for d in deltas:
                    bc = d.get("before_content")
                    ac = d.get("after_content")
                    d["before_content"] = f"({len(bc)} chars)" if bc else None
                    d["after_content"] = f"({len(ac)} chars)" if ac else None

            return deltas

        # ── LSP Diagnostics (async) ────────────────────────────────────────
        async def vfs_diagnostics(path: str) -> dict:
            """Get LSP diagnostics (errors / warnings / hints) for a code file."""
            return await session.vfs_diagnostics(path)

        # ── History / Situation ────────────────────────────────────────────
        def history(last_n: int = 10) -> list[dict]:
            """Return the last N messages from the conversation history."""
            return session.get_history_for_llm(last_n)

        def set_agent_situation(situation: str, intent: str) -> dict:
            """Set the current situation and intent for rule-based behaviour."""
            session.set_situation(situation, intent)
            return {"success": True, "situation": situation, "intent": intent}

        def check_permissions(action: str, context: dict | None = None) -> dict:
            """Check if an action is permitted under the active rule set."""
            result = session.rule_on_action(action, context)
            return {"allowed": result.allowed, "reason": asdict(result), "rule": result.instructions}


        # ── Utility tools test ────────────────────────────────────────────

        async def agent_tool_test(tool_name: str, custom_inputs: dict | None = None) -> dict:
            """
            Test any registered tool and report its health status.

            Use this when a tool is not working as expected. Returns a detailed
            diagnostic report including execution result, contract violations, and
            a concrete suggestion for what to do next.

            Args:
                tool_name:     Name of the tool to test (exactly as registered)
                custom_inputs: Optional dict of kwargs to use instead of stored live_test_inputs

            Returns:
                {
                    "tool_name":          str,
                    "status":             "HEALTHY|DEGRADED|FAILED|SKIPPED|GUARANTEED|NOT_FOUND",
                    "execution_time_ms":  float,
                    "result_preview":     str | None,   # max 300 chars
                    "contract_violations": list[str],
                    "error":              str | None,
                    "suggestion":         str
                }
            """
            tm = self.tool_manager  # session aus closure

            entry = tm.get(tool_name)
            if entry is None:
                available = tm.list_names()
                close = [n for n in available if tool_name.lower() in n.lower()][:5]
                return {
                    "tool_name": tool_name,
                    "status": "NOT_FOUND",
                    "execution_time_ms": 0.0,
                    "result_preview": None,
                    "contract_violations": [],
                    "error": f"Tool '{tool_name}' not registered",
                    "suggestion": (
                        f"Similar tools: {close}" if close
                        else f"Use list_tools() to see all {len(available)} registered tools"
                    ),
                }

            # Bestimme test inputs: custom_inputs > live_test_inputs > leer
            effective_inputs: dict | None = custom_inputs
            if effective_inputs is None and entry.live_test_inputs:
                effective_inputs = entry.live_test_inputs[0]

            # Delegiere an ToolManager.health_check_single (modifiziert ggf. temp. live_test_inputs)
            if effective_inputs is not None and not entry.live_test_inputs:
                # Temporär setzen damit health_check_single es aufgreift
                entry.live_test_inputs = [effective_inputs]
                result = await tm.health_check_single(tool_name)
                entry.live_test_inputs = []
            else:
                if effective_inputs is not None:
                    orig = entry.live_test_inputs[:]
                    entry.live_test_inputs = [effective_inputs]
                    result = await tm.health_check_single(tool_name)
                    entry.live_test_inputs = orig
                else:
                    result = await tm.health_check_single(tool_name)

            # Suggestion je Status
            suggestions = {
                "HEALTHY": "Tool is working correctly.",
                "GUARANTEED": "Tool is marked as manually verified — no live test run.",
                "SKIPPED": (
                    "Add live_test_inputs when registering this tool, or call again with "
                    "custom_inputs={'param': 'value'} to test directly."
                ),
                "DEGRADED": (
                    f"Contract violations detected: {result.contract_violations}. "
                    "Check the tool's return value against its result_contract definition."
                ),
                "FAILED": (
                    f"Tool raised an exception: {result.error}. "
                    "Check the tool implementation or its dependencies."
                ),
            }

            return {
                "tool_name": result.tool_name,
                "status": result.status,
                "execution_time_ms": round(result.execution_time_ms, 2),
                "result_preview": (result.result_preview or "")[:300],
                "contract_violations": result.contract_violations,
                "error": result.error,
                "suggestion": suggestions.get(result.status, "Unknown status."),
            }


        # ══════════════════════════════════════════════════════════════════
        # TOOL REGISTRY
        # ══════════════════════════════════════════════════════════════════
        _TOOL_HEALTH_EXTENSIONS = {

            # ── PRIMARY ───────────────────────────────────────────────────────────────

            "vfs_shell": {
                "live_test_inputs": [{"reason": "health check", "command": "ls /"}],
                "result_contract": {
                    "allow_none": False,
                    "allow_empty_string": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain keys: success (bool), stdout (str), stderr (str), returncode (int). "
                        "If success=False then stderr must not be empty. "
                        "For 'ls /' on a healthy VFS, stdout must list at least one entry."
                    ),
                },
                "cleanup_func": None,
            },

            "vfs_view": {
                "live_test_inputs": [{"path": "/vfs_guide.md", "line_start": 1, "line_end": 5}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "If success=True, 'content' (str) and 'showing' (str or dict) keys must be present "
                        "and content must not be empty for a non-empty file. "
                        "If success=False, 'error' (str, non-empty) must be present."
                    ),
                },
                "cleanup_func": lambda inputs, result: (
                    session.vfs.files.get(
                        session.vfs._normalize_path(inputs["path"])
                    ).__setattr__("state", "closed")
                    if result and result.get("success")
                    else None
                ),
            },

            "search_vfs": {
                "live_test_inputs": [{"query": "system", "mode": "filename"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "list",
                    "semantic_check_hint": (
                        "Must return a list (may be empty). Each item should be a dict with at least "
                        "a 'path' key. For mode='content' entries may additionally contain 'snippet' or 'line'."
                    ),
                },
                "cleanup_func": None,
            },

            "vfs_revert": {
                "live_test_inputs": [{"mode": "all", "step_id": 999999}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). For this probe (no deltas at step 999999) "
                        "success should be False with an error message. On real revert, must contain "
                        "'reverted' (int) count."
                    ),
                },
                "cleanup_func": None,
            },

            "vfs_change_log": {
                "live_test_inputs": [{}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "list",
                    "semantic_check_hint": "Must return a list (may be empty).",
                },
                "cleanup_func": None,
            },

            # ── FILESYSTEM COPY ───────────────────────────────────────────────────────

            "fs_copy_to_vfs": {
                "live_test_inputs": [{"local_path": "/nonexistent_probe", "allowed_dirs": ["/tmp"]}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). For this probe (nonexistent file blocked by allowed_dirs) "
                        "success must be False and 'error' (str, non-empty) must be present. "
                        "A successful call must contain 'vfs_path' (str)."
                    ),
                },
                "cleanup_func": None,
            },

            "fs_copy_from_vfs": {
                "live_test_inputs": [
                    {"vfs_path": "/vfs_guide.md", "local_path": "/tmp/_vfs_probe_out.md",
                     "allowed_dirs": ["/tmp"], "overwrite": True}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). If success=True, 'local_path' must be present "
                        "and point to an existing file on disk. If success=False, 'error' must be non-empty."
                    ),
                },
                "cleanup_func": lambda inputs, result: (
                    __import__("os").unlink("/tmp/_vfs_probe_out.md")
                    if __import__("os").path.exists("/tmp/_vfs_probe_out.md")
                    else None
                ),
            },

            "fs_copy_dir_from_vfs": {
                "live_test_inputs": [{"vfs_path": "/_nonexistent_probe_dir", "local_path": "/tmp/_vfs_dir_probe"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "str",
                    "semantic_check_hint": (
                        "Must return a status string. For this probe (nonexistent directory) the string "
                        "must indicate failure — contain 'not a directory', 'No files found', or similar. "
                        "On success, string should start with 'Exported' and include a file count."
                    ),
                },
                "cleanup_func": None,
            },

            # ── MOUNT ─────────────────────────────────────────────────────────────────

            "vfs_mount": {
                "live_test_inputs": [{"local_path": "/tmp", "vfs_path": "/_probe_mount", "readonly": True}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). If success=True, 'vfs_path' must equal the requested mount "
                        "point and the mount must be readonly as requested. If success=False, 'error' must be non-empty."
                    ),
                },
                "cleanup_func": lambda inputs, result: (
                    session.vfs.unmount("/_probe_mount", save_changes=False)
                    if result and result.get("success")
                    else None
                ),
            },

            "vfs_unmount": {
                "live_test_inputs": [{"vfs_path": "/_not_mounted_probe"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). For this probe (not-mounted path) success must be False "
                        "and 'error' must indicate the path is not mounted. Must not raise."
                    ),
                },
                "cleanup_func": None,
            },

            "vfs_refresh_mount": {
                "live_test_inputs": [{"vfs_path": "/_not_mounted_probe"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). For this probe (not-mounted path) success must be False "
                        "and 'error' must be non-empty. Must not raise."
                    ),
                },
                "cleanup_func": None,
            },

            "vfs_sync_all": {
                "live_test_inputs": [{}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). Should include counters like 'synced' (int) or "
                        "'errors' (list). Running on a clean VFS must return success=True with synced=0."
                    ),
                },
                "cleanup_func": None,
            },

            # ── SHARING ───────────────────────────────────────────────────────────────

            "vfs_share_create": {
                "live_test_inputs": [{"vfs_path": "/", "readonly": True, "expires_hours": 1.0}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). If success=True, 'share_id' (str, non-empty) must be present. "
                        "If success=False, 'error' must be non-empty."
                    ),
                },
                "cleanup_func": lambda inputs, result: (
                    __import__("toolboxv2.mods.isaa.base.patch.power_vfs", fromlist=["get_sharing_manager"])
                    .get_sharing_manager().delete_share(result["share_id"], agent_name=self.amd.name, session_id=session.session_id)
                    if result and result.get("success") and result.get("share_id")
                    else None
                ),
            },

            "vfs_share_list": {
                "live_test_inputs": [{}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "list",
                    "semantic_check_hint": (
                        "Must return a list (may be empty). Each item must be a dict with keys "
                        "'id' (str), 'path' (str), 'owner' (str)."
                    ),
                },
                "cleanup_func": None,
            },

            "vfs_share_mount": {
                "live_test_inputs": [{"share_id": "_nonexistent_probe_share"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool). For this probe (nonexistent share_id) success must be False "
                        "and 'error' must indicate the share was not found. Must not raise."
                    ),
                },
                "cleanup_func": None,
            },

            # ── LSP / DOCKER ──────────────────────────────────────────────────────────
            # Externe Deps → guaranteed_healthy

            "vfs_diagnostics": {"flags": {"guaranteed_healthy": True}},

            # ── HISTORY / RULES ───────────────────────────────────────────────────────

            "history": {
                "live_test_inputs": [{"last_n": 1}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "list",
                    "semantic_check_hint": (
                        "Must return a list (may be empty if no history). Each item must be a dict with at least "
                        "'role' (str) and 'content' (str or list) keys."
                    ),
                },
                "cleanup_func": None,
            },

            "set_agent_situation": {
                "live_test_inputs": [{"situation": "_probe", "intent": "_probe_intent"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'success' (bool, True for valid inputs), 'situation' (str, equal to input) "
                        "and 'intent' (str, equal to input). The session state must reflect the new situation "
                        "after the call."
                    ),
                },
                "cleanup_func": lambda inputs, result: (
                    session.set_situation("", "") if result and result.get("success") else None
                ),
            },

            "check_permissions": {
                "live_test_inputs": [{"action": "_probe_action", "context": {}}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain 'allowed' (bool), 'reason' (dict — serialized RuleResult) and "
                        "'rule' (str or None, the active instructions)."
                    ),
                },
                "cleanup_func": None,
            },

            "web_shell": {
                "live_test_inputs": [{"reason": "health check", "command": "status"}],
                "result_contract": {
                    "allow_none": False,
                    "expected_type": "dict",
                    "semantic_check_hint": (
                        "Must contain keys: success (bool), stdout (str), stderr (str), returncode (int). "
                        "For 'status' command, stdout must contain browser state info."
                    ),
                },
                "cleanup_func": None,
            },
        }

        tools = [
            # ── PRIMARY (replaces ~18 individual vfs_* tools) ─────────────
            {
                "tool_func": vfs_shell_fn,
                "name": "vfs_shell",
                # "core" = dauerhaft im API-Schema, ohne load_tools aufrufbar.
                # Ersetzt die verrottete VFS_TOOL_NAMES-Liste in execution_engine.
                "category": ["core", "vfs", "shell"],
                "description": (
                    "Unix-like shell for VFS: ls cat head tail wc stat tree "
                    "find grep touch write edit echo mkdir rm mv cp close exec. "
                    "Returns {success, stdout, stderr, returncode}."
                ),
            },
            {
                "tool_func": vfs_view_fn,
                "name": "vfs_view",
                "category": ["core", "vfs", "context"],
                "description": (
                    "Open / scroll a file in the context window. "
                    "Use scroll_to= to jump to a pattern, close_others=True to "
                    "reset context. Files opened here appear in EVERY following prompt."
                ),
            },
            {
                "tool_func": index_global_memory_fn,
                "name": "index_global_memory",
                "category": ["vfs", "memory"],
                "description": (
                    "Index the shared /global folder into semantic memory so its "
                    "content becomes recallable and searchable. Scans /global "
                    "recursively from disk, skips unchanged files (hash check), "
                    "uses structure-aware chunking. Idempotent — safe to re-run. "
                    "Use when /global content seems missing from recall, or after "
                    "bulk changes to /global. Params: only_new (default True; "
                    "False = force full re-index)."
                ),
            },
            {
                "tool_func": search_vfs_fn,
                "name": "search_vfs",
                "category": ["core", "vfs", "discovery", "context"],
                "description": (
                    "Search the Virtual File System (VFS) for files or code snippets matching a query.\n"
                    "\n"
                    "Use this tool when you need to locate where something is defined or used "
                    "(function names, classes, variables, configuration keys, error messages).\n"
                    "\n"
                    "Typical workflow:\n"
                    "1. Use search_vfs to find relevant files or code locations.\n"
                    "2. Use vfs_view to open the most relevant results in the context window.\n"
                    "\n"
                    "Supports filename search, content search, or both. Can also use regex.\n"
                    "\n"
                    "Best used when:\n"
                    "- The location of code or files is unknown\n"
                    "- You need to find where a function/class is defined\n"
                    "- Searching for references, error messages, or configuration keys\n"
                    "\n"
                    "Important parameters:\n"
                    "- query: search string or regex\n"
                    "- mode: 'filename', 'content', or 'both'\n"
                    "- path: restrict search to a directory\n"
                    "- file_extensions: limit search to specific file types\n"
                    "- max_results: limit result count\n"
                    "\n"
                    "Returns a list of matching files and optional code snippets."
                ),
            },
            # ── FILESYSTEM COPY (real FS ↔ VFS) ──────────────────────────
            {
                "tool_func": fs_copy_to_vfs,
                "name": "fs_copy_to_vfs",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
            },
            {
                "tool_func": fs_copy_from_vfs,
                "name": "fs_copy_from_vfs",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
            },
            {
                "tool_func": fs_copy_dir_from_vfs,
                "name": "fs_copy_dir_from_vfs",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
            },
            # ── VFS REVERT ────────────────────────────────────────────
            {
                "tool_func": vfs_revert,
                "name": "vfs_revert",
                "category": ["vfs", "revert", "observability"],
                "description": (
                    "Revert VFS file changes. Modes: delta (single change), "
                    "step (all changes in one iteration), file (all changes to one file), "
                    "dir (all changes under a path prefix), all (everything). "
                    "Supports reverting from past runs via run_id. Auto-syncs to disk."
                ),
            },
            {
                "tool_func": vfs_change_log,
                "name": "vfs_change_log",
                "category": ["vfs", "observability"],
                "description": (
                    "View the VFS change log — every tracked file mutation with "
                    "path, action, step_id, and content sizes. Use compact=False "
                    "to see full before/after content. Supports run_id to inspect "
                    "past execution runs."
                ),
            },
            # ── MOUNT ─────────────────────────────────────────────────────
            {
                "tool_func": vfs_mount,
                "name": "vfs_mount",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
                "description": "Mount a local folder as a lazy-loaded shadow into VFS.",
            },
            {
                "tool_func": vfs_unmount,
                "name": "vfs_unmount",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
            },
            {
                "tool_func": vfs_refresh_mount,
                "name": "vfs_refresh_mount",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
            },
            {
                "tool_func": vfs_sync_all,
                "name": "vfs_sync_all",
                "category": ["filesystem", "vfs"],
                "flags": {"filesystem_access": True},
            },
            # ── SHARING ───────────────────────────────────────────────────
            {
                "tool_func": vfs_share_create,
                "name": "vfs_share_create",
                "category": ["vfs", "sharing"],
            },
            {
                "tool_func": vfs_share_list,
                "name": "vfs_share_list",
                "category": ["vfs", "sharing"],
            },
            {
                "tool_func": vfs_share_mount,
                "name": "vfs_share_mount",
                "category": ["vfs", "sharing"],
            },
            # ── LSP DIAGNOSTICS ───────────────────────────────────────────
            {
                "tool_func": vfs_diagnostics,
                "name": "vfs_diagnostics",
                "category": ["vfs", "lsp"],
                "is_async": True,
            },
            # ── VISION ──────────────────────────────────────────────────────
            {
                "tool_func": self.look_at,
                "name": "look_at",
                "category": ["vision", "read"],
                "is_async": True,
                "description": (
                    "Analyze any image. Source: URL, real FS, VFS path, or sandbox path (auto-detected). "
                    "mode='vision' (default): answer question about image using vision model. "
                    "mode='ocr': extract text using OCR (Tesseract/PaddleOCR/DeepSeek). "
                    "Uses IMAGEMODEL from ISAA config for vision mode."
                ),
            },
            # ── HISTORY / RULES ───────────────────────────────────────────
            {
                "tool_func": history,
                "name": "history",
                "category": ["memory", "history"],
            },
            {
                "tool_func": set_agent_situation,
                "name": "set_agent_situation",
                "category": ["situation"],
            },
            {
                "tool_func": check_permissions,
                "name": "check_permissions",
                "category": ["situation", "rules"],
            },
            # ── Utility tools test ────────────
            {
                 "tool_func":  agent_tool_test,
                 "name":       "agent_tool_test",
                 "category":   ["meta", "diagnostics"],
                 "flags":      {"guaranteed_healthy": True},
                 "description": (
                     "Test any registered tool and get a diagnostic report. "
                     "Use when a tool fails or behaves unexpectedly. "
                     "Pass tool_name and optional custom_inputs={'param': 'value'}."
                 ),
             },
        ]

        if self.amd.web_config.enable_web:
            tools.append({
                "tool_func": web_shell_fn,
                "name": "web_shell",
                "category": ["web", "browser", "scraping"],
                "is_async": True,
                "description": (
                    "Unix-like shell for web interaction. Commands: "
                    "goto click type fill extract screenshot ocr eval search wait scroll "
                    "back refresh login status save_template save_flow run_flow list_flows. "
                    "Auto-learns site selectors (Layer 1) and supports saved multi-step flows (Layer 2). "
                    "Returns {success, stdout, stderr, returncode}."
                ),
            })


        # ── SandBox tools ────────────────────────────────────────────
        from toolboxv2.mods.isaa.base.patch.sandbox_tools import (
            build_sandbox_tools,
            SANDBOX_TOOL_HEALTH,
        )
        sandbox_tools = build_sandbox_tools(session)
        tools.extend(sandbox_tools)
        _TOOL_HEALTH_EXTENSIONS.update(SANDBOX_TOOL_HEALTH)

        # ── Optional: Google Tools ────────────────────────────────────────
        if os.getenv("WITH_GOOGLE_TOOLS", "false") == "true":
            if gmail_toolkit:
                tools.extend(gmail_toolkit.get_tools(session.session_id))
            else:
                print("No gmail_toolkit")
            if calendar_toolkit:
                tools.extend(calendar_toolkit.get_tools(session.session_id))
            else:
                print("No calendar_toolkit")

        # ── Optional: Local Code Execution ────────────────────────────────
        if os.getenv("WITH_CODE_TOOLS", "true") == "true":
            from toolboxv2.mods.isaa.base.Agent.executors import create_local_code_exec_tool
            tools.append(create_local_code_exec_tool(self))

        # ── Docker tools from session (all 8 tools + health flags) ────────
        docker_tool_count = 0
        if session._docker_enabled:
            docker_tool_defs, docker_health_flags = session.get_docker_tools()
            tools.extend(docker_tool_defs)
            _TOOL_HEALTH_EXTENSIONS.update(docker_health_flags)
            docker_tool_count = len(docker_tool_defs)

        tools = _choose_session_tools(self.amd, tools)

        # Apply health extensions to all tools (including docker)
        for i, elm in enumerate(tools):
            name = elm.get("name")
            if name in _TOOL_HEALTH_EXTENSIONS:
                tools[i].update(_TOOL_HEALTH_EXTENSIONS[name])

        # Einmal pro Session registrieren - als Eintraege DIESER Session, damit
        # eine weitere Session desselben Agenten sie nicht ueberschreibt.
        if parent is not None:
            self.tool_manager.bind_session(session.session_id, parent.session_id,
                                           {t["name"]: t["tool_func"] for t in tools if t.get("name")})
        else:
            for t in tools:
                t["session_id"] = session.session_id
            self.add_tools(tools)
        session.tools_initialized = True

        # ── Refresh VFS guide based on actually-registered tools ──────────
        # has_sandbox: from this session's tool list (sandbox_* tools).
        # has_shell: the real host `shell` tool is added at builder time (self
        # agent, with_dangerous_shell), so it lives in tool_manager._registry,
        # NOT in this local `tools` list — query the registry.
        has_sandbox = any(t.get("name", "").startswith("sandbox_") for t in tools)
        try:
            has_shell = "shell" in getattr(self.tool_manager, "_registry", {})
        except Exception:
            has_shell = False
        if has_sandbox or has_shell:
            try:
                session.vfs.refresh_guide(has_sandbox=has_sandbox, has_shell=has_shell)
                logger.info(
                    f"[{session.session_id}] VFS guide refreshed "
                    f"(sandbox={has_sandbox}, shell={has_shell})"
                )
            except Exception as e:
                logger.warning(f"[{session.session_id}] VFS guide refresh failed: {e}")

        logger.info(
            f"[{session.session_id}] {len(tools)} tools registered "
            f"(vfs_shell + vfs_view replace ~18 VFS tools"
            f"{f', {docker_tool_count} docker tools' if docker_tool_count else ''})"
        )
        return tools

    # =========================================================================
    # CONTEXT AWARENESS & ANALYTICS
    # =========================================================================

    async def context_overview(
        self,
        session_id: str | None = None,
        execution_id: str | None = None,
        print_visual: bool = True,
        f_print=None,
    ) -> dict:
        """
        Analysiert den *exakten* Token-Verbrauch durch Simulation eines echten Engine-Schritts.
        Schlüsselt System-Prompt, Tools, History, Medien und theoretische Maximalkapazitäten präzise auf.
        """
        target_session = session_id or self.active_session or "default"
        session = await self.session_manager.get_or_create(target_session)
        engine = self._get_execution_engine()

        ctx = None
        if execution_id:
            ctx = engine.get_execution(execution_id)

        if ctx is None:
            if engine._active_executions:
                for c in engine._active_executions.values():
                    if c.session_id == target_session:
                        ctx = c
                        break

        if not ctx:
            from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionContext
            ctx = ExecutionContext(session_id=target_session)
            try:
                engine._calculate_tool_relevance(ctx, "status check")
                engine._preload_skill_tools(ctx, "status check")
            except Exception:
                pass

        sys_prompt_content = engine._build_static_system_prompt(ctx, session)
        sys_prompt_content += engine._build_dynamic_system_prompt(ctx)

        perm_history = session.get_history_for_llm(last_n=6)
        work_history = ctx.working_history

        active_tools = engine._get_tool_definitions(ctx)
        final_messages = [{"role": "system", "content": sys_prompt_content}] + perm_history

        if work_history and len(work_history) > 0 and work_history[0].get('role') == 'system':
            final_messages.extend(work_history[1:])

        model = self.amd.fast_llm_model.split("/")[-1]
        # Limit == exakt die Autoritaet, die auch die Live-Bar und die Engine-
        # Budget-Trigger nutzen (persona-aware, VOLLER Modellstring inkl.
        # Provider-Prefix). ctx_limit(model.split('/')[-1]) verliert z.B. den
        # '9rou/'-Prefix und faellt faelschlich auf _DEFAULT (262k) statt 1M.
        try:
            context_limit = engine._get_max_context_tokens(ctx)
        except Exception:
            try:
                context_limit = ctx_limit(self.amd.fast_llm_model)
            except Exception:
                context_limit = 128000

        # Einheitlicher iCLI-weiter Divisor (3.7).
        # WICHTIG: inline Base64-Bilddaten werden VOR dem Zaehlen entfernt, sonst
        # blaeht ein einzelnes 50KB-Bild den Text-Count um ~17k Phantom-Tokens
        # auf. Die echten Vision-Kosten laufen separat als media_tokens (765/Bild).
        import re as _re
        _b64_re = _re.compile(r"data:[^;,]+;base64,[A-Za-z0-9+/=\r\n]+")
        def count(msgs, tools=None):
            txt = _b64_re.sub("<img>", str(msgs))
            return int((len(txt) + len(str(tools or ""))) // 3.7)

        vfs_content = session.build_vfs_context()
        base_sys = self.amd.get_system_message()
        from toolboxv2.mods.isaa.base.Agent.builder import world_model_block
        _wm = world_model_block(self)
        if _wm:
            base_sys = f"{base_sys}\n\n{_wm}"
        skills_content = ""
        if ctx.matched_skills and hasattr(engine, 'skills_manager'):
            skills_content = engine.skills_manager.build_skill_prompt_section(ctx.matched_skills)

        # ── 1. Medien-Token-Kosten isolieren ──
        media_tokens = 0
        media_count = 0
        for msg in final_messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image_url":
                        media_tokens += 765  # Standard High-Detail Vision Token
                        media_count += 1
            elif isinstance(content, str) and "[media:" in content:
                matches = content.count("[media:")
                media_tokens += matches * 765
                media_count += matches

        # ── 2. Gesamte Skill-Datenmenge (Inaktive + Aktive) ──
        t_skills_all = 0
        try:
            if hasattr(engine, 'skills_manager') and engine.skills_manager:
                sm = engine.skills_manager
                all_skills = sm.skills.values()
                if all_skills:
                    all_skills_str = sm.build_skill_prompt_section(all_skills)
                    t_skills_all = count([{"role": "system", "content": all_skills_str}])
        except Exception:
            pass

        # ── 3. Gesamte Tool-Datenmenge (Wenn ALLES registrierte geladen wäre) ──
        t_tools_all = 0
        try:
            all_registered_tools = self.tool_manager.get_all_litellm()
            t_tools_all = count([], tools=all_registered_tools)
        except Exception:
            pass

        # ── 4. Gesamte Regeln-Datenmenge ──
        t_rules_all = 0
        try:
            if hasattr(session, 'rule_set') and session.rule_set:
                t_rules_all = count([{"role": "system", "content": str(session.rule_set.to_checkpoint())}])
        except Exception:
            pass

        # Kern-Komponenten berechnen
        t_sys_total = count([{"role": "system", "content": sys_prompt_content}])
        t_vfs = count([{"role": "system", "content": vfs_content}]) if vfs_content else 0
        t_base = count([{"role": "system", "content": base_sys}]) if base_sys else 0
        t_skills = count([{"role": "system", "content": skills_content}]) if skills_content else 0
        t_tools = count([], tools=active_tools)

        work_slice = (work_history[1:]
                      if work_history and work_history[0].get('role') == 'system'
                      else work_history or [])
        t_hist_perm = count(perm_history)
        t_hist_work = count(work_slice)
        t_last = count(perm_history[-1:]) if perm_history else 0
        # Text-Tokens (Base64-frei) + separat gefuehrte Vision-Kosten (765/Bild).
        t_total = count(final_messages, tools=active_tools) + media_tokens

        # REAL → was WIRKLICH an den Agent geht: exakt die Funktion, die auch die
        # Live-Bar (ctx x/limit) speist und den finalen Stack nach Working-Memory-
        # Offloading/Compression baut (System + working_history + Tools).
        # → REAL zeigt damit garantiert dieselbe Zahl wie die Live-Bar.
        try:
            t_effective = engine._calculate_context_load(ctx)
        except Exception:
            if work_history:
                t_effective = count(ctx.working_history, tools=active_tools) + media_tokens
            else:
                t_effective = t_total

        # ── 5. Compression / Offload Ratios aus der Engine-Config holen ──
        cfg = getattr(ctx, "context_config", None)
        max_context_ratio = getattr(cfg, "max_context_ratio", 0.85) if cfg else 0.85
        immediate_offload_ratio = getattr(cfg, "immediate_offload_ratio", 0.70) if cfg else 0.70

        metrics = {
            "session_id": target_session,
            "model": model,
            "t_total": t_total,
            "t_effective": t_effective,
            "t_last": t_last,
            "limit": context_limit,
            "max_context_ratio": max_context_ratio,
            "immediate_offload_ratio": immediate_offload_ratio,
            "media_tokens": media_tokens,
            "media_count": media_count,
            "cache": ctx.context_load.cache_fields() if hasattr(ctx, "context_load") else {},
            "breakdown": {
                "System Prompt Total": t_sys_total,
                "Active Tools": t_tools,
                "History (Perm)": t_hist_perm,
                "History (Work)": t_hist_work,
                "Last Input": t_last,
            },
            "system_details": {
                "Base System Prompt": t_base,
                "VFS Content": t_vfs,
                "Active Skills": t_skills,
                "All Skills (Volume)": t_skills_all,
                "All Tools (Volume)": t_tools_all,
                "All Rules (Volume)": t_rules_all,
            },
            "meta": {
                "tool_count": len(active_tools),
                "msg_count": len(final_messages),
                "w_msg_count": len(work_slice),
                "dynamic_tools_loaded": len(ctx.dynamic_tools) if ctx else 0,
                "active_skill_count": len(ctx.matched_skills) if (ctx and ctx.matched_skills) else 0,
            },
        }

        if print_visual:
            self._print_context_visual(metrics, model, f_print=f_print)

        return metrics

    def _print_context_visual(self, m: dict, model_name: str, f_print=None):
        if f_print is None:
            f_print = print

        C_RESET = "\033[0m"
        C_DIM = "\033[90m"
        C_CYAN = "\033[36m"
        C_GREEN = "\033[32m"
        C_YELLOW = "\033[33m"
        C_RED = "\033[31m"
        C_BOLD = "\033[1m"
        C_WHITE = "\033[97m"
        C_BLUE = "\033[34m"

        total = m["t_total"]
        t_last = m.get("t_last", 0)
        limit = m["limit"]
        usage_pct = (total / limit * 100) if limit else 0
        free = limit - total

        bar_color = C_GREEN if usage_pct < 50 else (C_YELLOW if usage_pct < 80 else C_RED)

        # ── HEADER ──────────────────────────────────────────────────────────────
        f_print(f"\n{C_BOLD}🔍 CONTEXT X-RAY{C_RESET}  "
                f"{C_DIM}Session:{C_RESET} {C_CYAN}{m['session_id']}{C_RESET}")
        f_print(f"{C_DIM}Model: {model_name} | Limit: {limit:,} tokens{C_RESET}")
        f_print(f"{C_DIM}{'─' * 62}{C_RESET}")

        # ── HAUPT-BAR ───────────────────────────────────────────────────────────
        bar_width = 44
        filled = int((total / limit) * bar_width) if limit else 0
        bar = "█" * filled + C_DIM + "░" * (bar_width - filled) + C_RESET
        f_print(f"Load:  {bar_color}{bar}{C_RESET} {C_BOLD}{usage_pct:.1f}%{C_RESET}")
        f_print(f"       {C_WHITE}{total:,}{C_RESET}{C_DIM} / {limit:,} tokens used"
                f"   ·   {free:,} frei ({100 - usage_pct:.1f}%){C_RESET}\n")

        # ── TABELLE ─────────────────────────────────────────────────────────────
        COL_W = (28, 10, 10)  # COMPONENT | TOKENS | % LOAD
        header = (f"{C_BOLD}{'COMPONENT':<{COL_W[0]}} {'TOKENS':>{COL_W[1]}} "
                  f"{'% LOAD':>{COL_W[2]}}{C_RESET}")
        f_print(header)
        f_print(f"{C_DIM}{'─' * (sum(COL_W) + 2)}{C_RESET}")

        def row(label, tokens, is_sub=False, extra="", color=C_WHITE):
            pct = (tokens / total * 100) if total else 0
            prefix = f"{C_DIM}  └ " if is_sub else ""
            end = C_RESET
            f_print(
                f"{prefix}{color}{label:<{COL_W[0]}}{end}"
                f" {C_CYAN}{tokens:>{COL_W[1]},}{C_RESET}"
                f" {C_YELLOW}{pct:>{COL_W[2] - 1}.1f}%{C_RESET}"
                + (f"  {extra}" if extra else "")
            )

        bd = m["breakdown"]
        sys_det = m["system_details"]
        meta = m["meta"]

        # System Prompt + Sub-Details
        row("System Prompt Total", bd["System Prompt Total"], color=C_WHITE)
        row("Base System Prompt", sys_det["Base System Prompt"], is_sub=True, color=C_DIM)
        row("VFS Content", sys_det["VFS Content"], is_sub=True, color=C_DIM)
        if sys_det["Active Skills"] > 0:
            skills_extra = (f"{C_DIM}({meta['active_skill_count']} aktiv  |  "
                            f"Gesamt-Vol: {sys_det['All Skills (Volume)']:,}){C_RESET}")
            row("Active Skills", sys_det["Active Skills"], is_sub=True,
                color=C_DIM, extra=skills_extra)
        elif sys_det["All Skills (Volume)"] > 0:
            f_print(f"  {C_DIM}└ Skills (inaktiv)  Gesamt-Vol: "
                    f"{sys_det['All Skills (Volume)']:,} tokens{C_RESET}")

        # Active Tools
        tools_extra = (f"{C_DIM}({meta['tool_count']} defs, "
                       f"{meta['dynamic_tools_loaded']} dyn){C_RESET}")
        row("Active Tools", bd["Active Tools"], color=C_WHITE, extra=tools_extra)

        # History getrennt
        row("History (Perm)", bd["History (Perm)"], color=C_WHITE)
        row("History (Work)", bd["History (Work)"], color=C_WHITE,
            extra=f"{C_DIM}{meta['msg_count']} msgs im Stack{C_RESET}")

        # Last Input
        row("Last Input", bd["Last Input"], color=C_BLUE)

        f_print(f"{C_DIM}{'─' * (sum(COL_W) + 2)}{C_RESET}")
        row("TOTAL", total, color=C_BOLD + C_WHITE)

        # ── WARNINGS ────────────────────────────────────────────────────────────
        hist_total = bd["History (Perm)"] + bd["History (Work)"]
        if usage_pct > 85:
            f_print(f"\n{C_RED}⚠  KRITISCHE AUSLASTUNG  –  {usage_pct:.1f}%{C_RESET}")
            f_print("   Aktion: 'shift_focus' ausführen um History zu komprimieren.")
        elif sys_det["VFS Content"] > 4000:
            f_print(f"\n{C_YELLOW}⚠  Hohe VFS-Last  ({sys_det['VFS Content']:,} tokens){C_RESET}")
            f_print("   Aktion: Nicht benötigte Dateien mit 'vfs_close' schließen.")
        elif hist_total > 6000:
            f_print(f"\n{C_YELLOW}⚠  Langer Kontext  ({hist_total:,} History-Tokens){C_RESET}")
            f_print("   Hinweis: Working History wächst. Zusammenfassung empfohlen.")

        f_print("")

    # =========================================================================
    # CHECKPOINT
    # =========================================================================

    async def save(self) -> str:
        """Save checkpoint."""
        return await self.checkpoint_manager.save_current()

    async def restore(self, function_registry: dict[str, Callable] | None = None) -> dict:
        """Restore from checkpoint."""
        return await self.checkpoint_manager.auto_restore(function_registry)

    # =========================================================================
    # BINDING
    # =========================================================================

    async def bind(
        self, partner: "FlowAgent", mode: str = "public", session_id: str = "default"
    ):
        """Bind to another agent."""
        return await self.bind_manager.bind(partner, mode, session_id)

    def unbind(self, partner_name: str) -> bool:
        """Unbind from partner."""
        return self.bind_manager.unbind(partner_name)

    # =========================================================================
    # SERVERS
    # =========================================================================

    def setup_mcp_server(self, name: str | None = None):
        try:
            from mcp.server.mcpserver import MCPServer  # mcp>=2: FastMCP was renamed

            MCP_AVAILABLE = True
        except ImportError:
            MCP_AVAILABLE = False

        if not MCP_AVAILABLE:
            logger.warning("MCP not available")
            return

        server_name = name or f"{self.amd.name}_MCP"
        self.mcp_server = MCPServer(server_name)

        @self.mcp_server.tool()
        async def agent_run(query: str, session_id: str = "mcp_session") -> str:
            return await self.a_run(query, session_id=session_id)

    def setup_a2a_server(self, host: str = "0.0.0.0", port: int = 5001):
        try:
            A2A_AVAILABLE = False
            if os.getenv("A2A_AVAILABLE", "false") == "true":
                from python_a2a import A2AServer, AgentCard
                A2A_AVAILABLE = True
        except ImportError:
            A2A_AVAILABLE = False

        if not A2A_AVAILABLE:
            logger.warning("A2A not available")
            return

        self.a2a_server = A2AServer(
            host=host,
            port=port,
            agent_card=AgentCard(
                name=self.amd.name, description="FlowAgent", version="2.0"
            ),
        )

    # =========================================================================
    # LIFECYCLE
    # =========================================================================

    async def close(self, no_save=False):
        """Clean shutdown."""
        engine = self._get_execution_engine()
        if engine:
            await engine.wait_all_pending_finalizes()

        if not no_save:
            await self.save()

        if self.amd.enable_docker:
            await self.session_manager.cleanup_docker_containers()
        await self.session_manager.close_all()

        if self.a2a_server:
            await self.a2a_server.close()
        # if self.mcp_server:
        #    await self.mcp_server.close() # not found ...
        logger.info(f"FlowAgent '{self.amd.name}' closed")

    # =========================================================================
    # PROPERTIES
    # =========================================================================

    @property
    def total_cost(self) -> float:
        return self.total_cost_accumulated

    def get_stats(self) -> dict:
        return {
            "agent_name": self.amd.name,
            "total_tokens_in": self.total_tokens_in,
            "total_tokens_out": self.total_tokens_out,
            "total_cost": self.total_cost_accumulated,
            "total_llm_calls": self.total_llm_calls,
            "sessions": self.session_manager.get_stats(),
            "tools": self.tool_manager.get_stats(),
            "bindings": self.bind_manager.get_stats(),
        }

    def __repr__(self) -> str:
        return f"<FlowAgent '{self.amd.name}' [{len(self.session_manager.sessions)} sessions] [{len(self.tool_manager._registry.keys())} tools] [{len(self.bind_manager.bindings)} bindings]>"

    def __rshift__(self, other):
        return Chain(self) >> other

    def __add__(self, other):
        return Chain(self) + other

    def __and__(self, other):
        return Chain(self) & other

    def __mod__(self, other):
        """Implements % operator for conditional branching"""
        return ConditionalChain(self, other)


"""mock_agent.py — Drop-in LLM mock for FlowAgent testing."""

from collections import deque
import json
import uuid

from toolboxv2.mods.isaa.base.llm_router.types import (
    StreamChunk, ToolCallDelta, UsageData, CompletionResult, ToolCallData,
)


class MockRouter:
    """Drop-in for CompletionRouter — replays predefined messages."""

    def __init__(self, messages: list[str | dict]):
        self.queue = deque(messages)
        self.call_log: list[dict] = []

    def _pop(self, **info) -> dict:
        if not self.queue:
            raise StopIteration("MockRouter: queue empty")
        entry = self.queue.popleft()
        if isinstance(entry, str):
            entry = {"content": entry}
        self.call_log.append({"entry": entry, **info})
        return entry

    async def stream(self, *, model="mock", messages=None, tools=None, **kw):
        entry = self._pop(model=model, mode="stream")
        content = entry.get("content", "")
        tool_calls = entry.get("tool_calls")

        # Content chunks
        if content:
            step = max(20, len(content) // 10)
            for i in range(0, len(content), step):
                yield StreamChunk(content=content[i:i + step])

        # Tool call chunks
        if tool_calls:
            for idx, tc in enumerate(tool_calls):
                args = tc.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args)
                yield StreamChunk(tool_call_delta=ToolCallDelta(
                    index=idx,
                    id=tc.get("id", f"mock_{uuid.uuid4().hex[:8]}"),
                    name=tc["name"],
                    arguments_delta=args,
                ))

        # Final chunk
        tok_out = max(len(content) // 4, 10)
        yield StreamChunk(
            finish_reason="stop" if not tool_calls else "tool_calls",
            usage=UsageData(prompt_tokens=100, completion_tokens=tok_out, total_tokens=100 + tok_out),
        )

    async def complete(self, *, model="mock", messages=None, tools=None, **kw):
        entry = self._pop(model=model, mode="complete")
        content = entry.get("content", "")
        tc_raw = entry.get("tool_calls")

        tc_data = None
        if tc_raw:
            tc_data = [
                ToolCallData(
                    id=tc.get("id", f"mock_{i}"),
                    name=tc["name"],
                    arguments=json.loads(tc["arguments"]) if isinstance(tc.get("arguments", "{}"), str) else tc.get("arguments", {}),
                )
                for i, tc in enumerate(tc_raw)
            ]

        tok_out = max(len(content) // 4, 10)
        return CompletionResult(
            content=content or None,
            tool_calls=tc_data,
            finish_reason="stop" if not tc_raw else "tool_calls",
            usage=UsageData(prompt_tokens=100, completion_tokens=tok_out, total_tokens=100 + tok_out),
            model=model,
        )


def agent_to_mock(agent, messages: list[str | dict]) -> MockRouter:
    """Patch agent._router to replay predefined messages.

    Returns MockRouter (inspect .call_log for test assertions).
    """
    mock = MockRouter(messages)
    agent._mock_original_router = agent._router
    agent._router = mock
    return mock


def agent_unmock(agent):
    """Restore original router."""
    orig = getattr(agent, "_mock_original_router", None)
    if orig is not None:
        agent._router = orig
        del agent._mock_original_router
