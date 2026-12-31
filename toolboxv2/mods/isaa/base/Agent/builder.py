"""
FlowAgentBuilder V2 - Production-ready Builder for FlowAgent

Refactored to work with the new FlowAgent architecture:
- VFS-based context management
- RuleSet integration for persona/behavior
- Unified ToolManager
- IntelligentRateLimiter integration
- MCP Session Management

Author: FlowAgent V2
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from toolboxv2 import Spinner, get_logger
from toolboxv2.mods.isaa.base.Agent.docker_vfs import DockerConfig

# Framework imports with graceful degradation




MCP_AVAILABLE = os.getenv("ISAA_MCP_AVAILABLE", "true") == "true"

from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent
from toolboxv2.mods.isaa.base.Agent.types import (
    AgentModelData,
    CheckpointConfig,
    FormatConfig,
    PersonaConfig,
    ResponseFormat,
    TextLength,
    ObservabilityConfig, AgentWebConfig
)

logger = get_logger()
AGENT_VERBOSE = os.environ.get("AGENT_VERBOSE", "false").lower() == "true"

rprint = print if AGENT_VERBOSE else lambda *a, **k: None
iprint = print if AGENT_VERBOSE else lambda *a, **k: None
wprint = print if AGENT_VERBOSE else lambda *a, **k: None
eprint = print if AGENT_VERBOSE else lambda *a, **k: None


# =============================================================================
# CONFIGURATION MODELS
# =============================================================================


class MCPConfig(BaseModel):
    """MCP server and tools configuration"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    enabled: bool = False
    config_path: Optional[str] = None
    server_name: Optional[str] = None
    host: str = "0.0.0.0"
    port: int = 8000
    auto_expose_tools: bool = True


class A2AConfig(BaseModel):
    """A2A server configuration"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 5001
    agent_name: Optional[str] = None
    agent_description: Optional[str] = None
    agent_version: str = "1.0.0"
    expose_tools_as_skills: bool = True


class RateLimiterConfig(BaseModel):
    """Rate Limiter configuration"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Feature toggles
    enable_rate_limiting: bool = True
    enable_model_fallback: bool = True
    enable_key_rotation: bool = True
    key_rotation_mode: str = "balance"  # "drain" or "balance"

    # API Keys: provider -> list of keys
    api_keys: dict[str, list[str]] = Field(default_factory=dict)

    # Fallback chains: primary_model -> [fallback_models]
    fallback_chains: dict[str, list[str]] = Field(default_factory=dict)

    # Custom limits: model -> {rpm, tpm, input_tpm, ...}
    custom_limits: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Behavior
    max_retries: int = 3
    wait_if_all_exhausted: bool = True

class ContextBudgetConfig(BaseModel):
    """Konfiguration für dynamisches Context-Budget-Management."""
    max_context_ratio: float = 0.85       # Wie viel % des Model-Kontexts genutzt werden dürfen (0.7 - 0.95)
    immediate_offload_ratio: float = 0.7  # Ab diesem Anteil am Gesamt-Kontext → sofort offloaden (Szenario C)
    displacement_threshold: float = 0.4   # Max Größe für Displacement-Strategie (Szenario B)
    safety_margin_tokens: int = 500       # Reserve
    heavy_hitter_min_tokens: int = 1000    # Min Größe für Offload-Kandidaten

# =============================================================================
# World-model selector helpers (dot-paths, auto-transform {'main': ...})
# =============================================================================

def _wm_set_by_selector(model: dict, selector: str, value: Any) -> dict:
    """Set value at dot-path selector ('user.age', 'user.name.first').

    Non-dict intermediate nodes are AUTO-TRANSFORMED: {"user": "text"} +
    selector 'user.main' -> {"user": {"main": "text"}}.
    """
    parts = [p for p in selector.split(".") if p]
    if not parts:
        raise ValueError("empty world-model selector")
    d = model
    for p in parts[:-1]:
        cur = d.get(p)
        if cur is None:
            cur = {}
            d[p] = cur
        elif not isinstance(cur, dict):
            cur = {"main": cur}  # auto-transform
            d[p] = cur
        d = cur
    d[parts[-1]] = value
    return model


def _wm_get_by_selector(model: dict, selector: str) -> tuple[Any, bool]:
    """Get value at dot-path selector. Returns (value, transformed).

    Accessing a sub-path THROUGH a string leaf auto-transforms it to
    {'main': leaf} — get('user.main') on {"user": "text"} wraps once and
    returns "text". Plain get('user') on a string never mutates.
    """
    parts = [p for p in selector.split(".") if p]
    if not parts:
        raise ValueError("empty world-model selector")
    d = model
    transformed = False
    for p in parts[:-1]:
        cur = d.get(p) if isinstance(d, dict) else None
        if cur is None:
            return None, False
        if not isinstance(cur, dict):
            cur = {"main": cur}  # auto-transform
            d[p] = cur
            transformed = True
        d = cur
    if not isinstance(d, dict):
        return None, False
    return d.get(parts[-1]), transformed


def _wm_remove_by_selector(model: dict, selector: str) -> tuple[bool, Any]:
    """Remove key at dot-path selector. Returns (ok, removed_value)."""
    parts = [p for p in selector.split(".") if p]
    if not parts:
        return False, None
    d = model
    for p in parts[:-1]:
        if not isinstance(d, dict) or p not in d:
            return False, None
        d = d[p]
    if isinstance(d, dict) and parts[-1] in d:
        return True, d.pop(parts[-1])
    return False, None


def _wm_append_by_selector(model: dict, selector: str, value: Any) -> str:
    """Append value to list at dot-path selector (creates list if needed)."""
    parts = [p for p in selector.split(".") if p]
    if not parts:
        return "Error: empty selector"
    d = model
    for p in parts[:-1]:
        cur = d.get(p)
        if cur is None:
            cur = {}
            d[p] = cur
        elif not isinstance(cur, dict):
            cur = {"main": cur}
            d[p] = cur
        d = cur
    lst = d.get(parts[-1])
    if lst is None:
        lst = []
    elif not isinstance(lst, list):
        lst = [lst]
    lst.append(value)
    d[parts[-1]] = lst
    return f"appended to {selector!r} (len={len(lst)})"


def _wm_render(model: dict, selector: str = "") -> str:
    """Compact JSON render (selector-filtered) for prompt/tool output."""
    if selector:
        v, _ = _wm_get_by_selector(model, selector)
    else:
        v = model
    return json.dumps(v, ensure_ascii=False, default=str)


# =============================================================================
# Agent world model - one live dict per agent, persisted in agent.json
# =============================================================================
# Quelle der Wahrheit ist ``agent.world_model`` (live) bzw. ``world_model`` in agent.json
# (persistent). Keine VFS-Datei: das Modell steht nur im System-Prompt, und zwar am ENDE des
# statischen (cachebaren) Teils - siehe ``world_model_block`` und die Prompt-Bauer
# (execution_engine._build_static_system_prompt, FlowAgent.a_run_llm_completion, page/isaa.py).

WM_MARKER = "[ALWAYS-ON WORLD MODEL"


def world_model_block(agent: Any) -> str:
    """Prompt-Block des Agent-Weltmodells; '' wenn der Agent keins hat oder es nicht aktiv ist."""
    wm = getattr(agent, "world_model", None)
    if wm is None or not getattr(agent, "world_model_active", True):
        return ""
    return (WM_MARKER + " — stable facts about the user/world. Refresh with world_model_get; "
            "update with world_model_edit (dot-path selectors, auto-transform 'user' -> 'user.main').]\n"
            + _wm_render(wm))


def persist_world_model(agent: Any) -> bool:
    """Schreibt ``agent.world_model`` atomar in die agent.json des Agenten (nur dieser Schluessel).
    False, wenn der Agent keinen Speicherort kennt (z. B. nie gespeicherter Test-Agent)."""
    path = getattr(agent, "_world_model_path", None)
    wm = getattr(agent, "world_model", None)
    if not path or wm is None:
        return False
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception as e:  # kaputte Datei nie ueberschreiben
        get_logger().warning(f"world model not persisted ({p}): {e}")
        return False
    data["world_model"] = wm
    data["world_model_active"] = bool(getattr(agent, "world_model_active", True))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return True


def _world_model_changed(agent: Any) -> None:
    """Nach jeder Aenderung: speichern, dann Zuhoerer (Page-Engine, Omni, alte Hooks) informieren."""
    persist_world_model(agent)
    hooks = list(getattr(agent, "_world_model_listeners", []) or [])
    legacy = getattr(agent, "world_model_on_change", None)
    if callable(legacy):
        hooks.append(legacy)
    for hook in hooks:
        try:
            hook(agent.world_model)
        except Exception as e:
            get_logger().warning(f"world model listener failed: {e}")


def on_world_model_change(agent: Any, hook: Callable[[dict], Any]) -> None:
    """Zuhoerer fuer Aenderungen am Weltmodell registrieren (idempotent)."""
    hooks = getattr(agent, "_world_model_listeners", None)
    if hooks is None:
        hooks = []
        agent._world_model_listeners = hooks
    if hook not in hooks:
        hooks.append(hook)


def world_model_tool_specs(agent: Any) -> list[dict]:
    """Tool-Specs (world_model_get/edit) fuer das LIVE-Weltmodell des Agenten - fuer den Agenten selbst
    und fuer Omni (eigener ToolManager). Arbeitet immer auf ``agent.world_model``."""
    model = agent.world_model

    async def world_model_get(selector: str = "") -> str:
        """Read the always-on World Model.

        selector: optional dot-path, e.g. 'user', 'user.age', 'user.name.first'.
        Empty selector = full model as JSON. Accessing a sub-path through a
        string leaf auto-transforms it: {"user": "text"} + 'user.main' ->
        {"user": {"main": "text"}}.
        """
        if not selector:
            return _wm_render(model)
        value, transformed = _wm_get_by_selector(model, selector)
        if transformed:
            _world_model_changed(agent)
        return json.dumps({"selector": selector, "value": value}, ensure_ascii=False, default=str)

    async def world_model_edit(selector: str, value: str = "", op: str = "set") -> str:
        """Atomically edit the always-on World Model via dot-path selectors.

        selector: 'user', 'user.age', 'user.name.first', ...
        op: 'set' (default) | 'remove' | 'append' (list)
        value: for op='set' a JSON value or plain string; for 'append' one item;
               ignored for 'remove'.

        Auto-transform: setting 'user.main' on {"user": "text"} preserves the
        text as {"user": {"main": "text"}}. Full dict edits: selector='' with
        op='set' replaces the model with the JSON in value.
        """
        if op not in ("set", "remove", "append"):
            return f"Error: unknown op {op!r}; valid: set, remove, append"
        if op == "set" and not selector:
            try:
                parsed = json.loads(value) if isinstance(value, str) else value
                if not isinstance(parsed, dict):
                    return "Error: full replace needs a JSON object"
                model.clear()
                model.update(parsed)
            except json.JSONDecodeError as e:
                return f"Error: invalid JSON: {e}"
        elif op == "set":
            try:
                parsed = json.loads(value) if isinstance(value, str) else value
            except json.JSONDecodeError:
                parsed = value
            _wm_set_by_selector(model, selector, parsed)
        elif op == "remove":
            ok, _removed = _wm_remove_by_selector(model, selector)
            if not ok:
                return f"Error: {selector!r} not found"
        else:  # append
            out = _wm_append_by_selector(model, selector, value)
            _world_model_changed(agent)
            return out
        _world_model_changed(agent)
        return json.dumps({"ok": True, "world_model": model}, ensure_ascii=False, default=str)

    return [
        {
            "tool_func": world_model_get,
            "name": "world_model_get",
            "description": ("Read the always-on World Model. selector: optional "
                            "dot-path ('user', 'user.age', 'user.name.first'); "
                            "empty = full JSON. Sub-path access auto-transforms "
                            "string leaves to {'main': str}."),
            "category": ["world_model", "memory", "read"],
        },
        {
            "tool_func": world_model_edit,
            "name": "world_model_edit",
            "description": ("Atomically edit the always-on World Model via dot-path "
                            "selectors. op='set' (JSON value or string), 'remove', "
                            "'append' (list). Auto-transform: 'user.main' on "
                            '{"user": "text"} -> {"user": {"main": "text"}}. '
                            "selector='' + op='set' replaces the whole model."),
            "category": ["world_model", "memory", "write"],
            "flags": {"write_data": True},
        },
    ]


def attach_world_model(agent: Any, wm: dict | None = None, *, active: bool = True,
                       config_path: str | None = None, persist: bool = False) -> dict:
    """Weltmodell an einen (auch schon laufenden) Agenten haengen: live-Dict + world_model_get/edit.

    Idempotent: hat der Agent schon eins, wird es genutzt (``wm`` wird ignoriert). Fuer Agenten ohne
    Weltmodell (z. B. Omni-Start) ``attach_world_model(agent, {"user": {}}, config_path=..., persist=True)``:
    dann sofort in agent.json gespeichert, damit es den Neustart ueberlebt."""
    if getattr(agent, "world_model", None) is not None and getattr(agent, "_world_model_tools", False):
        if config_path and not getattr(agent, "_world_model_path", None):
            agent._world_model_path = config_path
        return agent.world_model
    model = getattr(agent, "world_model", None)
    created = model is None
    if model is None:
        model = wm if wm is not None else {}
    agent.world_model = model
    agent.world_model_active = active
    if config_path:
        agent._world_model_path = config_path
    amd = getattr(agent, "amd", None)                # Migration: alter Block stand in system_message
    old_sys = getattr(amd, "system_message", "") or ""
    if WM_MARKER in old_sys:
        amd.system_message = old_sys[:old_sys.find(WM_MARKER)].rstrip()
    if not active:
        return model

    agent.add_tools(world_model_tool_specs(agent))
    agent._world_model_tools = True
    if created and (persist or getattr(agent, "_world_model_listeners", None)):
        _world_model_changed(agent)                 # laufender Agent bekommt es neu: Prompts auffrischen
    return model



def agent_config_path(agent: Any) -> str | None:
    """agent.json des Agenten: bekannter Pfad, sonst die isaa-Konvention {data_dir}/Agents/<name>/agent.json."""
    path = getattr(agent, "_world_model_path", None)
    if path:
        return path
    name = getattr(getattr(agent, "amd", None), "name", None) or getattr(agent, "name", None)
    if not name:
        return None
    try:
        from toolboxv2 import get_app
        return str(Path(get_app().data_dir) / "Agents" / str(name) / "agent.json")
    except Exception:
        return None


def ensure_agent_world_model(agent: Any, *, config_path: str | None = None,
                             legacy: dict | None = None) -> list[dict]:
    """Fuer Omni & Co.: das Weltmodell DES AGENTEN nutzen; hat er keins, leeres Geruest ``{"user": {}}``
    anlegen und in agent.json speichern. ``legacy`` = altes Omni-Weltmodell (user/agent_role als Text):
    wird einmalig uebernommen, wenn das Agent-Modell an der Stelle noch leer ist; Routinen entfallen.
    Liefert die world_model_get/edit-Specs fuer einen eigenen ToolManager."""
    path = config_path or agent_config_path(agent)
    if getattr(agent, "world_model", None) is not None and not getattr(agent, "world_model_active", True):
        agent.world_model_active = True              # Omni braucht es aktiv
    attach_world_model(agent, {"user": {}}, config_path=path, persist=True)
    model = agent.world_model
    changed = False
    for key in ("user", "agent_role"):
        text = str((legacy or {}).get(key) or "").strip()
        if text and not model.get(key):
            model[key] = {"main": text} if key == "user" else text
            changed = True
    if changed:
        _world_model_changed(agent)
    return world_model_tool_specs(agent)


def omni_world_model(agent: Any, state_store: Any = None) -> list[dict]:
    """Ein Aufruf fuer alle Omni-Einstiege (icli, icli2, isaa_voice, Discord): Agent-Weltmodell sicherstellen,
    altes Omni-Weltmodell aus dem BlobStateStore einmalig uebernehmen und dort loeschen. Liefert Tool-Specs."""
    state = getattr(state_store, "state", None)
    legacy = dict(getattr(state, "legacy_world_model", None) or {})
    specs = ensure_agent_world_model(agent, legacy=legacy)
    if legacy:
        state.legacy_world_model = {}
        try:
            state_store.save()
        except Exception as e:
            get_logger().warning(f"omni state not saved after world model migration: {e}")
    return specs

class AgentConfig(BaseModel):
    """Complete agent configuration for loading/saving"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Basic settings
    name: str = "FlowAgent"
    description: str = "Production-ready FlowAgent"
    version: str = "2.0.0"

    # LLM settings
    fast_llm_model: str = "openrouter/anthropic/claude-3-haiku"
    complex_llm_model: str = "openrouter/openai/gpt-4o"
    system_message: str = (
        """You are a production-ready autonomous agent with advanced capabilities."""
    )

    temperature: float = 0.7
    max_tokens_output: int = 2048
    max_tokens_input: int = 32768
    vfs_max_window_lines: int = 250
    api_key_env_var: Optional[str] = "OPENROUTER_API_KEY"
    use_fast_response: bool = True

    # Features
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    a2a: A2AConfig = Field(default_factory=A2AConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    rate_limiter: RateLimiterConfig = Field(default_factory=RateLimiterConfig)
    cli_tools: list[dict[str, Any]] = Field(default_factory=list)

    # Agent behavior
    max_parallel_tasks: int = 3
    verbose_logging: bool = False
    stream: bool = True
    # Execution engine: "v3" (default ReAct ExecutionEngine) | "page" (bounded
    # page+tail PageExecutionEngine drop-in). Propagated to AgentModelData.engine.
    engine: str = "v3"

    # Persona and formatting
    active_persona: Optional[str] = None
    persona_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # World Model (initial VFS content; active=True -> tools + prompt inject)
    world_model: dict[str, Any] = Field(default_factory=dict)
    world_model_active: bool = True

    # Sub-agent/jobs tools (spawn_sub_agent etc.) — default off, self-agent on
    enable_jobs: bool = False

    # write_code/patch_code tools (LSP-diagnostiziert) — default off, self-agent on
    enable_code: bool = False

    # Knows the ToolBox and builds mods and flows. None = nobody chose: on for "self", off for all others
    system_knowledge: Optional[bool] = None

    # Isolation, see with_only_custom_tools / with_private_global / with_sandbox
    keep_tools: Optional[list[str]] = None
    dynamic_tools: bool = True
    sub_agents: bool = True
    private_global: Optional[str] = None
    sandbox: Optional[dict[str, Any]] = None

    # Docker VFS and LSP of the sessions. None = the default of AgentModelData
    enable_docker: Optional[bool] = None
    enable_lsp: Optional[bool] = None
    docker_config: Optional[DockerConfig] = None

    # Reads the skills of `npx skills add`. None = nobody chose: on for "self", off for all others
    npx_skills: Optional[bool] = None

    # Rule config path
    rule_config_path: Optional[str] = None

    context_config: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)
    obs: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    web_config: AgentWebConfig = Field(default_factory=AgentWebConfig)


# =============================================================================
# FLOWAGENT BUILDER V2
# =============================================================================


class FlowAgentBuilder:
    """
    Production-ready FlowAgent builder for the V2 architecture.

    Features:
    - Fluent API for configuration
    - MCP integration with automatic tool categorization
    - Persona → RuleSet integration
    - World Model → VFS file
    - IntelligentRateLimiter configuration
    - Checkpoint management
    """

    def __init__(self, config: AgentConfig = None, config_path: str = None):
        """
        Initialize builder with configuration.

        Args:
            config: AgentConfig object
            config_path: Path to YAML/JSON config file
        """
        if config and config_path:
            raise ValueError("Provide either config object or config_path, not both")

        self._config_path: str | None = str(config_path) if config_path else None
        if config_path:
            self.config = self._load_config(config_path)
        elif config:
            self.config = config
        else:
            self.config = AgentConfig()

        # Runtime components
        self._custom_tools: dict[
            str, tuple[Callable, str, list[str] | None, dict[str, Any] | None, dict[str, Any] | None]
        ] = {}
        self._mcp_tools: dict[str, dict] = {}
        self._mcp_session_manager = None
        self._mcp_config_data: dict = {}
        self._mcp_needs_loading: bool = False
        self._budget_manager: 'BudgetManager' = None

        # Persona patterns for RuleSet
        self._persona_patterns: list[dict] = []

        if self.config.verbose_logging:
            logging.getLogger().setLevel(logging.DEBUG)

        iprint(f"FlowAgentBuilder initialized: {self.config.name}")

    # =========================================================================
    # CONFIGURATION MANAGEMENT
    # =========================================================================

    def _load_config(self, config_path: str) -> AgentConfig:
        """Load agent configuration from file"""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(path, encoding="utf-8") as f:
            if path.suffix.lower() in [".yaml", ".yml"]:
                data = yaml.safe_load(f)
            else:
                data = json.load(f)

        return AgentConfig(**data)

    def save_config(self, config_path: str, format: str = "yaml"):
        """Save current configuration to file"""
        path = Path(config_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.config.model_dump()

        if format.lower() == "json":
            self._config_path = str(path)              # Weltmodell-Aenderungen landen hier
        with open(path, "w", encoding="utf-8") as f:
            if format.lower() == "yaml":
                yaml.dump(data, f, default_flow_style=False, indent=2)
            else:
                json.dump(data, f, indent=2)

        iprint(f"Configuration saved to {config_path}")

    @classmethod
    def from_config_file(cls, config_path: str) -> "FlowAgentBuilder":
        """Create builder from configuration file"""
        return cls(config_path=config_path)

    # =========================================================================
    # FLUENT BUILDER API - Basic Settings
    # =========================================================================

    def with_name(self, name: str) -> "FlowAgentBuilder":
        """Set agent name"""
        self.config.name = name
        return self

    def with_models(
        self, fast_model: str, complex_model: str = None
    ) -> "FlowAgentBuilder":
        """Set LLM models"""
        self.config.fast_llm_model = fast_model
        if complex_model:
            self.config.complex_llm_model = complex_model
        return self

    def with_system_message(self, message: str) -> "FlowAgentBuilder":
        """
        Set system message.
        Stored in AgentModelData for all LLM calls.
        """
        self.config.system_message = message
        return self

    def with_temperature(self, temp: float) -> "FlowAgentBuilder":
        """Set temperature"""
        self.config.temperature = temp
        return self

    def verbose(self, enable: bool = True) -> "FlowAgentBuilder":
        """Enable verbose logging"""
        self.config.verbose_logging = enable
        if enable:
            logging.getLogger().setLevel(logging.DEBUG)
        return self

    def with_stream(self, enable: bool = True) -> "FlowAgentBuilder":
        """Enable/disable streaming"""
        self.config.stream = enable
        return self

    def with_engine(self, engine: str = "page") -> "FlowAgentBuilder":
        """Select the execution engine.

        - ``"v3"`` (default): the ReAct ``ExecutionEngine``.
        - ``"page"``: the bounded page+tail ``PageExecutionEngine`` drop-in.

        The agent's custom tools are available in BOTH engines (the page engine
        wraps the same ``tool_manager``). Example::

            agent = await (FlowAgentBuilder()
                           .with_name("my_agent")
                           .with_models("openrouter/...")
                           .with_engine("page")
                           .build())
        """
        if engine not in ("v3", "page"):
            raise ValueError(f"engine must be 'v3' or 'page', got {engine!r}")
        self.config.engine = engine
        return self

    def with_vfs_window_lines(self, lines: int) -> "FlowAgentBuilder":
        """Set max VFS window lines"""
        self.config.vfs_max_window_lines = lines
        return self

    # =========================================================================
    # WORLD MODEL (VFS File)
    # =========================================================================

    def with_world_model(
        self,
        defaults: dict[str, Any] | None = None,
        active: bool = True,
    ) -> "FlowAgentBuilder":
        """
        Set initial world model.

        The agent reads and updates it with world facts during execution (live
        dict, persisted in agent.json; no VFS file). With active=True
        (default) the agent additionally gets the world_model_get /
        world_model_edit tools and the model is injected into the system
        prompt as an ALWAYS-ON block.

        Args:
            defaults: Dict with initial world facts (nested dicts allowed)
            active: If True (default): tools + system-prompt injection

        Example:
            .with_world_model({
                "project_name": "MyProject",
                "environment": "production",
                "user_preferences": {"language": "de"}
            })
        """
        if defaults:
            self.config.world_model.update(defaults)
        self.config.world_model_active = active
        return self

    def add_world_fact(self, key: str, value: Any) -> "FlowAgentBuilder":
        """Add a single world fact (dots create nesting: 'user.age' -> {'user': {'age': ...}})"""
        _wm_set_by_selector(self.config.world_model, key, value)
        return self

    def with_jobs(self, enabled: bool = True) -> "FlowAgentBuilder":
        """Enable/disable ISAA job tools (createJob/listJobs/deleteJob/...).

        Tools are bound to the ONE live JobScheduler via
        toolboxv2.mods.isaa.extras.jobs.job_tools. Default off; ISAA enables
        it for the self agent."""
        self.config.enable_jobs = enabled
        return self

    def with_code(self, enabled: bool = True) -> "FlowAgentBuilder":
        """Enable/disable write_code + patch_code tools (LSP-diagnostics on every write).

        Default off; ISAA enables it for the self agent."""
        self.config.enable_code = enabled
        return self

    def with_system_knowledge(self, enabled: Optional[bool] = True) -> "FlowAgentBuilder":
        """The agent knows the ToolBox and builds mods and flows (extras/system_knowledge).

        True or False always wins; None (default) means on for "self" only. A built agent changes it with
        ``agent.set_system_knowledge(...)``."""
        self.config.system_knowledge = enabled
        return self

    def with_npx_skills(self, enabled: Optional[bool] = True) -> "FlowAgentBuilder":
        """The agent reads the skills installed with ``npx skills add`` (extras/npx_skills).

        True or False always wins; None (default) means on for "self" only. A built agent changes it with
        ``agent.set_npx_skills(...)``."""
        self.config.npx_skills = enabled
        return self

    # =========================================================================
    # ISOLATION
    # =========================================================================

    def with_only_custom_tools(self, keep: list[str] | tuple[str, ...] = ()) -> "FlowAgentBuilder":
        """Only the tools of add_tool, none of the built-in session tools (vfs_shell, sandbox_*, web_shell,
        code on the host, ...) except those named in keep. Not called: all built-in ones too."""
        if isinstance(keep, str):
            raise TypeError(f"keep is a list of tool names, not {keep!r}")
        self.config.keep_tools = list(keep)
        return self

    def with_private_global(self, folder: str | Path | None = None) -> "FlowAgentBuilder":
        """/global is a folder of this agent alone; its sandbox sees it read-only at /work/global.

        The agent then sees nothing of other agents: no shared files, shares or shared memory, no vault.
        folder: host folder, created if missing; default <data_dir>/Agents/private/<agent>."""
        if folder is None:
            from toolboxv2 import get_app
            from toolboxv2.mods.isaa.base.patch.sandbox_backend import safe_name
            folder = Path(get_app().data_dir) / "Agents" / "private" / safe_name(self.config.name)
        self.config.private_global = str(Path(folder).expanduser().resolve())
        return self

    def with_sandbox(self, *, import_dirs: list[str | Path] | None = None,
                     export_dirs: list[str | Path] | None = None,
                     memory: str | None = None, cpus: float | None = None,
                     alone: bool = False, image: str | None = None) -> "FlowAgentBuilder":
        """Host folders the agent may copy into / out of its sandbox, and what its container may use.

        import_dirs, export_dirs: None = the default (TB_SANDBOX_*), [] = none at all.
        memory: as for docker, e.g. "4g"; cpus: e.g. 2 or 0.5.
        alone: its container cannot reach other containers, the internet stays.
        image: an image with more tools in it, built FROM the one of the sandbox (AIO_IMAGE)."""
        def paths(dirs):
            return None if dirs is None else [str(Path(d).expanduser().resolve()) for d in dirs]
        self.config.sandbox = {"import_dirs": paths(import_dirs), "export_dirs": paths(export_dirs),
                               "memory": memory, "cpus": cpus, "alone": alone, **({"image": image} if image else {})}
        return self

    def _sandbox_options(self):
        if self.config.sandbox is None:
            return None
        from toolboxv2.mods.isaa.base.patch.sandbox_backend import SandboxOptions
        return SandboxOptions(**self.config.sandbox)

    # =========================================================================
    # RATE LIMITER CONFIGURATION
    # =========================================================================

    def with_rate_limiter(
        self,
        enable_rate_limiting: bool = True,
        enable_model_fallback: bool = True,
        enable_key_rotation: bool = True,
        key_rotation_mode: str = "balance",
        max_retries: int = 3,
    ) -> "FlowAgentBuilder":
        """
        Configure rate limiter settings.

        Args:
            enable_rate_limiting: Enable rate limiting
            enable_model_fallback: Enable automatic model fallback
            enable_key_rotation: Enable multi-key rotation
            key_rotation_mode: "drain" (one key until limit) or "balance" (round-robin)
            max_retries: Max retry attempts
        """
        self.config.rate_limiter.enable_rate_limiting = enable_rate_limiting
        self.config.rate_limiter.enable_model_fallback = enable_model_fallback
        self.config.rate_limiter.enable_key_rotation = enable_key_rotation
        self.config.rate_limiter.key_rotation_mode = key_rotation_mode
        self.config.rate_limiter.max_retries = max_retries
        return self

    def add_api_key(self, provider: str, key: str) -> "FlowAgentBuilder":
        """
        Add an API key for rate limiter key rotation.

        Args:
            provider: Provider name (e.g., "vertex_ai", "openai", "anthropic")
            key: The API key

        Example:
            .add_api_key("vertex_ai", "AIza...")
            .add_api_key("openai", "sk-...")
        """
        if provider not in self.config.rate_limiter.api_keys:
            self.config.rate_limiter.api_keys[provider] = []
        self.config.rate_limiter.api_keys[provider].append(key)
        return self

    def add_fallback_chain(
        self, primary_model: str, fallback_models: list[str]
    ) -> "FlowAgentBuilder":
        """
        Add a model fallback chain.

        Args:
            primary_model: Primary model (e.g., "vertex_ai/gemini-2.5-pro")
            fallback_models: List of fallback models in priority order

        Example:
            .add_fallback_chain(
                "vertex_ai/gemini-2.5-pro",
                ["vertex_ai/gemini-2.5-flash", "vertex_ai/gemini-2.0-flash"]
            )
        """
        self.config.rate_limiter.fallback_chains[primary_model] = fallback_models
        return self

    def set_model_limits(
        self,
        model: str,
        rpm: int = None,
        tpm: int = None,
        input_tpm: int = None,
        is_free_tier: bool = False,
    ) -> "FlowAgentBuilder":
        """
        Set custom rate limits for a model.

        Args:
            model: Model string (e.g., "vertex_ai/gemini-2.5-pro")
            rpm: Requests per minute
            tpm: Tokens per minute
            input_tpm: Input tokens per minute
            is_free_tier: Whether this is a free tier model
        """
        limits = {}
        if rpm is not None:
            limits["rpm"] = rpm
        if tpm is not None:
            limits["tpm"] = tpm
        if input_tpm is not None:
            limits["input_tpm"] = input_tpm
        limits["is_free_tier"] = is_free_tier

        self.config.rate_limiter.custom_limits[model] = limits
        return self

    def set_context_max_context_ratio(self,max_context_ratio: float = 0.85):
        """set context max_context_ratio """
        self.config.context_config.max_context_ratio = max_context_ratio
        return self
    def set_context_immediate_offload_ratio(self,immediate_offload_ratio: float = 0.7):
        """set context immediate_offload_ratio """
        self.config.context_config.immediate_offload_ratio = immediate_offload_ratio
        return self
    def set_context_displacement_threshold(self,displacement_threshold: float = 0.4):
        """set context displacement_threshold """
        self.config.context_config.displacement_threshold = displacement_threshold
        return self
    def set_context_safety_margin_tokens(self,safety_margin_tokens: int = 500):
        """set context safety_margin_tokens """
        self.config.context_config.safety_margin_tokens = safety_margin_tokens
        return self
    def set_context_heavy_hitter_min_tokens(self,heavy_hitter_min_tokens: int = 1000):
        """set context heavy_hitter_min_tokens """
        self.config.context_config.heavy_hitter_min_tokens = heavy_hitter_min_tokens
        return self

    def load_rate_limiter_config(self, config_path: str) -> "FlowAgentBuilder":
        """
        Load rate limiter configuration from file.

        Expected format:
        ```json
        {
            "features": {
                "rate_limiting": true,
                "model_fallback": true,
                "key_rotation": true,
                "key_rotation_mode": "balance"
            },
            "api_keys": {
                "vertex_ai": ["key1", "key2"],
                "openai": ["sk-..."]
            },
            "fallback_chains": {
                "vertex_ai/gemini-2.5-pro": ["vertex_ai/gemini-2.5-flash"]
            },
            "limits": {
                "vertex_ai/gemini-2.5-pro": {"rpm": 2, "input_tpm": 32000}
            }
        }
        ```
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Rate limiter config not found: {config_path}")

        with open(path, encoding="utf-8") as f:
            if path.suffix.lower() in [".yaml", ".yml"]:
                data = yaml.safe_load(f)
            else:
                data = json.load(f)

        # Apply features
        features = data.get("features", {})
        self.config.rate_limiter.enable_rate_limiting = features.get(
            "rate_limiting", True
        )
        self.config.rate_limiter.enable_model_fallback = features.get(
            "model_fallback", True
        )
        self.config.rate_limiter.enable_key_rotation = features.get("key_rotation", True)
        self.config.rate_limiter.key_rotation_mode = features.get(
            "key_rotation_mode", "balance"
        )

        # Apply API keys
        for provider, keys in data.get("api_keys", {}).items():
            self.config.rate_limiter.api_keys[provider] = keys

        # Apply fallback chains
        for primary, fallbacks in data.get("fallback_chains", {}).items():
            self.config.rate_limiter.fallback_chains[primary] = fallbacks

        # Apply limits
        for model, limits in data.get("limits", {}).items():
            self.config.rate_limiter.custom_limits[model] = limits

        iprint(f"Loaded rate limiter config from {config_path}")
        return self

    # =========================================================================
    # MCP INTEGRATION
    # =========================================================================

    def enable_mcp_server(
        self, host: str = "0.0.0.0", port: int = 8000, server_name: str = None
    ) -> "FlowAgentBuilder":
        """Enable MCP server"""
        if not MCP_AVAILABLE:
            wprint("MCP not available, cannot enable server")
            return self

        self.config.mcp.enabled = True
        self.config.mcp.host = host
        self.config.mcp.port = port
        self.config.mcp.server_name = server_name or f"{self.config.name}_MCP"

        iprint(f"MCP server enabled: {host}:{port}")
        return self

    def load_mcp_tools_from_config(self, config_path: str | dict) -> "FlowAgentBuilder":
        """
        Load MCP tools from configuration.

        The builder will:
        1. Initialize MCPSessionManager
        2. Connect to MCP servers
        3. Extract all capabilities (tools, resources, prompts)
        4. Register tools in ToolManager with categories
        5. Create RuleSet tool groups automatically

        Args:
            config_path: Path to MCP config file or config dict
        """
        if not MCP_AVAILABLE:
            wprint("MCP not available, skipping tool loading")
            return self

        if isinstance(config_path, dict):
            self._mcp_config_data = config_path
        else:
            path = Path(config_path)
            if not path.exists():
                raise FileNotFoundError(f"MCP config not found: {config_path}")

            with open(path, encoding="utf-8") as f:
                if path.suffix.lower() in [".yaml", ".yml"]:
                    self._mcp_config_data = yaml.safe_load(f)
                else:
                    self._mcp_config_data = json.load(f)

        self.config.mcp.config_path = (
            str(config_path) if isinstance(config_path, str) else None
        )
        self._mcp_needs_loading = True

        iprint(f"MCP config loaded, will process during build")
        return self

    # =========================================================================
    # A2A INTEGRATION
    # =========================================================================

    def enable_a2a_server(
        self,
        host: str = "0.0.0.0",
        port: int = 5001,
        agent_name: str = None,
        agent_description: str = None,
    ) -> "FlowAgentBuilder":
        """Enable A2A server for agent-to-agent communication"""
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

        if not A2A_AVAILABLE:
            wprint("A2A not available, cannot enable server")
            return self

        self.config.a2a.enabled = True
        self.config.a2a.host = host
        self.config.a2a.port = port
        self.config.a2a.agent_name = agent_name or self.config.name
        self.config.a2a.agent_description = agent_description or self.config.description

        iprint(f"A2A server enabled: {host}:{port}")
        return self

    # =========================================================================
    # CHECKPOINT CONFIGURATION
    # =========================================================================

    def with_checkpointing(
        self,
        enabled: bool = True,
        interval_seconds: int = 300,
        max_checkpoints: int = 10,
        max_age_hours: int = 24,
    ) -> "FlowAgentBuilder":
        """Configure checkpointing (minimal - agent handles heavy lifting)"""
        self.config.checkpoint.enabled = enabled
        self.config.checkpoint.interval_seconds = interval_seconds
        self.config.checkpoint.max_checkpoints = max_checkpoints
        self.config.checkpoint.max_age_hours = max_age_hours
        self.config.checkpoint.auto_load_on_start = enabled

        if enabled:
            iprint(f"Checkpointing enabled (max {max_age_hours}h)")

        return self

    # =========================================================================
    # TOOL MANAGEMENT
    # =========================================================================

    def add_tool(
        self,
        func: Callable,
        name: str = None,
        description: str = None,
        category: list[str] | str = None,
        flags: dict[str, bool] = None,
        **kwargs
    ) -> "FlowAgentBuilder":
        """
        Add custom tool function.

        Args:
            func: The tool function
            name: Tool name (defaults to function name)
            description: Tool description (defaults to docstring)
            category: Category or list of categories for RuleSet grouping
            flags: Dictionary of flags (e.g., {"dangerous": True})
        """
        tool_name = name or func.__name__
        tool_desc = description or func.__doc__ or f"Tool: {tool_name}"

        # Normalize category
        if category is None:
            categories = ["local"]
        elif isinstance(category, str):
            categories = [category]
        else:
            categories = category

        self._custom_tools[tool_name] = (func, tool_desc, categories, flags, kwargs)

        iprint(f"Tool added: {tool_name} (categories: {categories})")
        return self

    def add_tools_from_module(
        self, module, prefix: str = "", category: str = None, exclude: list[str] = None
    ) -> "FlowAgentBuilder":
        """Add all functions from a module as tools"""
        import inspect

        exclude = exclude or []

        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if name in exclude or name.startswith("_"):
                continue

            tool_name = f"{prefix}{name}" if prefix else name
            self.add_tool(obj, name=tool_name, category=category or module.__name__)

        iprint(f"Added tools from module {module.__name__}")
        return self

    def with_dynamic_tools(self, enabled: bool = True) -> "FlowAgentBuilder":
        """Does the agent look for its tools and load them when it needs them (list_tools, load_tools)? Not called: yes.

        False: all of its tools are in the schema of every request, and its prompt is short: the system message and the
        tools, nothing about loading, skills or notes. For an agent with a few tools, see with_only_custom_tools."""
        self.config.dynamic_tools = enabled
        return self

    def with_sub_agents(self, enabled: bool = True) -> "FlowAgentBuilder":
        """May the agent start sub-agents (spawn_sub_agent and the tools around it)? Not called: yes."""
        self.config.sub_agents = enabled
        return self

    def with_docker_vfs(self, config: DockerConfig | None = None) -> "FlowAgentBuilder":
        """Enable Docker VFS"""
        self.config.docker_config = config or DockerConfig()
        iprint(f"Docker VFS enabled")
        return self.with_docker(True)

    def with_lsp(self, enabled: bool = True) -> "FlowAgentBuilder":
        """Enable LSP"""
        self.config.enable_lsp = enabled
        iprint(f"LSP enabled: {enabled}")
        return self

    def with_docker(self, enabled: bool = True) -> "FlowAgentBuilder":
        """Enable Docker"""
        self.config.enable_docker = enabled
        iprint(f"Docker enabled: {enabled}")
        return self

    # =========================================================================
    # PERSONA MANAGEMENT (→ RuleSet)
    # =========================================================================

    def add_persona_profile(
        self,
        profile_name: str,
        name: str,
        style: str = "professional",
        tone: str = "friendly",
        personality_traits: list[str] = None,
        custom_instructions: str = "",
        response_format: str = None,
        text_length: str = None,
    ) -> "FlowAgentBuilder":
        """
        Add a persona profile.

        Persona information is written to VFS /vfs_guide.md (set_persona_section) and
        creates learned patterns in RuleSet.

        Args:
            profile_name: Internal profile name
            name: Display name for the persona
            style: Communication style
            tone: Tone of responses
            personality_traits: List of personality traits
            custom_instructions: Additional instructions
            response_format: Response format preference
            text_length: Text length preference
        """
        if personality_traits is None:
            personality_traits = ["helpful", "concise"]

        persona_data = {
            "name": name,
            "style": style,
            "tone": tone,
            "personality_traits": personality_traits,
            "custom_instructions": custom_instructions,
        }

        # Add format config if specified
        if response_format or text_length:
            persona_data["format_config"] = {
                "response_format": response_format or "free-text",
                "text_length": text_length or "chat-conversation",
            }

        self.config.persona_profiles[profile_name] = persona_data

        # Create patterns for RuleSet learning
        self._persona_patterns.append(
            {
                "profile_name": profile_name,
                "pattern": f"Communication style: {style}, tone: {tone}",
                "traits": personality_traits,
                "instructions": custom_instructions,
            }
        )

        iprint(f"Persona profile added: {profile_name}")
        return self

    def set_active_persona(self, profile_name: str) -> "FlowAgentBuilder":
        """Set active persona profile"""
        if profile_name in self.config.persona_profiles:
            self.config.active_persona = profile_name
            iprint(f"Active persona set: {profile_name}")
        else:
            wprint(f"Persona profile not found: {profile_name}")
        return self

    # Preset personas
    def with_developer_persona(
        self, name: str = "Senior Developer"
    ) -> "FlowAgentBuilder":
        """Add and set pre-built developer persona"""
        return self.add_persona_profile(
            "developer",
            name=name,
            style="technical",
            tone="professional",
            personality_traits=[
                "precise",
                "thorough",
                "security_conscious",
                "best_practices",
            ],
            custom_instructions="Focus on code quality, maintainability, and security. Always consider edge cases.",
            response_format="code-structure",
            text_length="detailed-indepth",
        ).set_active_persona("developer")

    def with_analyst_persona(self, name: str = "Data Analyst") -> "FlowAgentBuilder":
        """Add and set pre-built analyst persona"""
        return self.add_persona_profile(
            "analyst",
            name=name,
            style="analytical",
            tone="objective",
            personality_traits=["methodical", "insight_driven", "evidence_based"],
            custom_instructions="Focus on statistical rigor and actionable recommendations.",
            response_format="with-tables",
            text_length="detailed-indepth",
        ).set_active_persona("analyst")

    def with_assistant_persona(self, name: str = "AI Assistant") -> "FlowAgentBuilder":
        """Add and set pre-built general assistant persona"""
        return self.add_persona_profile(
            "assistant",
            name=name,
            style="friendly",
            tone="helpful",
            personality_traits=["helpful", "patient", "clear", "adaptive"],
            custom_instructions="Be helpful and adapt communication to user expertise level.",
            response_format="with-bullet-points",
            text_length="chat-conversation",
        ).set_active_persona("assistant")

    def with_creative_persona(
        self, name: str = "Creative Assistant"
    ) -> "FlowAgentBuilder":
        """Add and set pre-built creative persona"""
        return self.add_persona_profile(
            "creative",
            name=name,
            style="creative",
            tone="inspiring",
            personality_traits=["imaginative", "expressive", "innovative", "engaging"],
            custom_instructions="Think outside the box and provide creative, inspiring solutions.",
            response_format="md-text",
            text_length="detailed-indepth",
        ).set_active_persona("creative")

    def with_executive_persona(
        self, name: str = "Executive Assistant"
    ) -> "FlowAgentBuilder":
        """Add and set pre-built executive persona"""
        return self.add_persona_profile(
            "executive",
            name=name,
            style="professional",
            tone="authoritative",
            personality_traits=["strategic", "decisive", "results_oriented", "efficient"],
            custom_instructions="Provide strategic insights with executive-level clarity and focus on outcomes.",
            response_format="with-bullet-points",
            text_length="table-conversation",
        ).set_active_persona("executive")

    def with_cli_tool(
        self,
        name: str,
        executable: str,
        cli_tool_executable: str,
        executable_args: list[str] | None = None,
        **kwargs
    ) -> "FlowAgentBuilder":
        """Register a CLI tool to be added to the agent."""
        self.config.cli_tools.append({
            "name": name,
            "executable": executable,
            "cli_tool_executable": cli_tool_executable,
            "executable_args": executable_args or [],
            **kwargs,
        })
        return self

    def with_web(
        self,
        enable_web: bool  = True,
        web_headless: bool = False,
        web_single_site: str | None = None,
        web_trusted_sites: list[str] | None = None,
    ) -> "FlowAgentBuilder":
        self.config.web_config.enable_web = enable_web
        self.config.web_config.web_headless = web_headless
        self.config.web_config.web_single_site = web_single_site
        self.config.web_config.web_trusted_sites = web_trusted_sites
        return self

    def with_observability(
        self,
        enabled: bool = True,
        max_runs: int = 3,
        snapshot_interval: int = 5,
        enable_audit: bool = True,
    ) -> "FlowAgentBuilder":
        self.config.obs.enabled = enabled
        self.config.obs.max_runs = max_runs
        self.config.obs.snapshot_interval = snapshot_interval
        self.config.obs.enable_audit = enable_audit
        return self
    # =========================================================================
    # RULE CONFIG
    # =========================================================================

    def with_rule_config(self, config_path: str) -> "FlowAgentBuilder":
        """Set path to RuleSet configuration file"""
        self.config.rule_config_path = config_path
        return self

    # =========================================================================
    # VALIDATION
    # =========================================================================

    def validate_config(self) -> dict[str, list[str]]:
        """Validate the current configuration"""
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

        issues = {"errors": [], "warnings": []}

        if not self.config.fast_llm_model:
            issues["errors"].append("Fast LLM model not specified")
        if not self.config.complex_llm_model:
            issues["errors"].append("Complex LLM model not specified")

        if self.config.mcp.enabled and not MCP_AVAILABLE:
            issues["errors"].append("MCP enabled but MCP not available")

        if self.config.a2a.enabled and not A2A_AVAILABLE:
            issues["errors"].append("A2A enabled but A2A not available")

        if (
            self.config.active_persona
            and self.config.active_persona not in self.config.persona_profiles
        ):
            issues["errors"].append(
                f"Active persona '{self.config.active_persona}' not found in profiles"
            )

        return issues

    # =========================================================================
    # BUILD - Main Method
    # =========================================================================

    async def build(self) -> FlowAgent:
        """
        Build the production-ready FlowAgent.

        Steps:
        1. Setup API configuration
        2. Create PersonaConfig
        3. Create AgentModelData
        4. Create FlowAgent instance
        5. Add custom variables to VFS
        6. Add custom tools
        7. Process MCP configuration (load tools, categorize)
        8. Add MCP tools to ToolManager
        9. Setup MCP server
        10. Setup A2A server
        11. Apply persona to RuleSet
        12. Restore checkpoint if enabled

        Returns:
            Configured FlowAgent instance
        """
        from toolboxv2 import get_app

        info_print = logger.info

        with Spinner(message=f"Building Agent {self.config.name}", symbols="c"):
            iprint(f"Building FlowAgent: {self.config.name}")

            # Validate configuration
            validation_issues = self.validate_config()
            if validation_issues["errors"]:
                error_msg = f"Configuration validation failed: {', '.join(validation_issues['errors'])}"
                eprint(error_msg)
                raise ValueError(error_msg)

            for warning in validation_issues["warnings"]:
                wprint(f"Configuration warning: {warning}")

            try:
                # Step 1: API configuration
                api_key = None
                if self.config.api_key_env_var:
                    api_key = os.getenv(self.config.api_key_env_var)
                    if not api_key:
                        wprint(f"API key env var {self.config.api_key_env_var} not set")

                # Step 2: Create PersonaConfig if configured
                active_persona = None
                if (
                    self.config.active_persona
                    and self.config.active_persona in self.config.persona_profiles
                ):
                    persona_data = self.config.persona_profiles[
                        self.config.active_persona
                    ].copy()

                    # Create FormatConfig if present
                    format_config = None
                    if "format_config" in persona_data:
                        fc_data = persona_data.pop("format_config")
                        format_config = FormatConfig(
                            response_format=ResponseFormat(
                                fc_data.get("response_format", "free-text")
                            ),
                            text_length=TextLength(
                                fc_data.get("text_length", "chat-conversation")
                            ),
                        )

                    active_persona = PersonaConfig(**persona_data)
                    active_persona.format_config = format_config

                    iprint(f"Using persona: {active_persona.name}")

                # Step 3: Create AgentModelData
                # Build rate limiter handler config
                handler_config = self._build_rate_limiter_config()

                amd = AgentModelData(
                    name=self.config.name,
                    fast_llm_model=self.config.fast_llm_model,
                    complex_llm_model=self.config.complex_llm_model,
                    system_message=self.config.system_message,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens_output,
                    max_input_tokens=self.config.max_tokens_input,
                    vfs_max_window_lines=self.config.vfs_max_window_lines,
                    api_key=api_key,
                    budget_manager=self._budget_manager,
                    persona=active_persona,
                    use_fast_response=self.config.use_fast_response,
                    handler_path_or_dict=handler_config,
                    obs_config=self.config.obs,
                    web_config=self.config.web_config,
                    enable_jobs=self.config.enable_jobs,
                    system_knowledge=self.config.system_knowledge,
                    npx_skills=self.config.npx_skills,
                    keep_tools=self.config.keep_tools,
                    dynamic_tools=self.config.dynamic_tools,
                    sub_agents=self.config.sub_agents,
                    docker_config=self.config.docker_config,
                    private_global=self.config.private_global,
                    sandbox=self._sandbox_options(),
                )
                if self.config.enable_docker is not None:
                    amd.enable_docker = self.config.enable_docker
                if self.config.enable_lsp is not None:
                    amd.enable_lsp = self.config.enable_lsp
                # Select the execution engine (v3 default | page drop-in).
                amd.engine = getattr(self.config, "engine", "v3")

                # Step 4: Create FlowAgent
                agent = FlowAgent(
                    amd=amd,
                    verbose=self.config.verbose_logging,
                    max_parallel_tasks=self.config.max_parallel_tasks,
                    auto_load_checkpoint=self.config.checkpoint.enabled,
                    rule_config_path=self.config.rule_config_path,
                    stream=self.config.stream,
                )

                # Step 5: Initialize world model in VFS (+ tools/prompt inject wenn active)
                if self.config.world_model:
                    await self._init_world_model(agent)

                # Step 5.5: write_code/patch_code tools (LSP-diagnostiziert)
                if self.config.enable_code:
                    self._init_code_tools(agent)

                # Step 5.6: ISAA job tools (live JobScheduler, one source)
                if self.config.enable_jobs:
                    self._init_job_tools(agent)

                # Step 5.7: ToolBox knowledge with the tools for mods and flows, if this agent has it
                from toolboxv2.mods.isaa.extras import system_knowledge
                system_knowledge.sync(agent)

                # Step 6: Add custom tools
                tools_added = 0
                for tool_name, (
                    tool_func,
                    tool_desc,
                    categories,
                    flags,
                    kwargs
                ) in self._custom_tools.items():
                    try:
                        agent.add_tool(
                            tool_func,
                            name=tool_name,
                            description=tool_desc,
                            category=categories,
                            flags=flags,
                            **kwargs
                        )
                        tools_added += 1
                    except Exception as e:
                        eprint(f"Failed to add tool {tool_name}: {e}")

                # Step 6.5: Add CLI tools
                cli_tools_added = 0
                for cli_tool_cfg in self.config.cli_tools:
                    name = cli_tool_cfg.get("name")
                    if not name:
                        continue
                    try:
                        # Nutzt die neue native ToolManager Funktion
                        agent.tool_manager.register_cli_tool(
                            name=cli_tool_cfg.pop("name"),
                            executable=cli_tool_cfg.pop("executable"),
                            cli_tool_executable=cli_tool_cfg.pop("cli_tool_executable"),
                            **cli_tool_cfg
                        )
                        cli_tools_added += 1
                    except Exception as e:
                        eprint(f"Failed to add CLI tool {name}: {e}")

                if cli_tools_added > 0:
                    iprint(f"{cli_tools_added} CLI tools registered")

                # Step 7: Process MCP configuration
                with Spinner(message="Loading MCP", symbols="w"):
                    if self._mcp_needs_loading:
                        await self._process_mcp_config(agent)

                # Step 8: Add MCP tools (already done in _process_mcp_config)
                mcp_tools_count = len(self._mcp_tools)

                # Step 9: Setup MCP server
                if self.config.mcp.enabled and MCP_AVAILABLE:
                    try:
                        agent.setup_mcp_server(name=self.config.mcp.server_name)
                        iprint("MCP server configured")
                    except Exception as e:
                        eprint(f"Failed to setup MCP server: {e}")

                # Step 10: Setup A2A server
                if self.config.a2a.enabled:
                    try:
                        agent.setup_a2a_server(
                            host=self.config.a2a.host, port=self.config.a2a.port
                        )
                        iprint("A2A server configured")
                    except Exception as e:
                        eprint(f"Failed to setup A2A server: {e}")

                # Step 11: Apply persona patterns to RuleSet
                await self._apply_persona_to_ruleset(agent)

                # Step 12: Checkpoint loding
                if self.config.checkpoint.enabled:
                    res = await agent.checkpoint_manager.auto_restore()

                agent._config_chash = self.config

                # Final summary
                iprint("✓ FlowAgent built successfully!")
                iprint(f"   Agent: {agent.amd.name}")
                iprint(f"   Custom Tools: {tools_added}")
                iprint(f"   MCP Tools: {mcp_tools_count}")
                iprint(f"   MCP Server: {'✓' if self.config.mcp.enabled else '✗'}")
                iprint(f"   A2A Server: {'✓' if self.config.a2a.enabled else '✗'}")
                iprint(
                    f"   Checkpoints: {'✓' if self.config.checkpoint.enabled else '✗'}"
                )
                iprint(
                    f"   Persona: {active_persona.name if active_persona else 'Default'}"
                )

                return agent

            except Exception as e:
                eprint(f"Failed to build FlowAgent: {e}")
                import traceback

                traceback.print_exc()
                raise

    def _init_job_tools(self, agent: FlowAgent):
        """Register ISAA job tools bound to the ONE live JobScheduler.

        Single import source: toolboxv2.mods.isaa.extras.jobs.job_tools.
        The scheduler is resolved via job_tools.get_scheduler() (set by
        module.py / icli.py) with a get_app("isaa.builder._init_job_tools")
        .get_mod("isaa") fallback - never created here, never read from
        jobs.json (RAM is master).
        """
        from toolboxv2.mods.isaa.extras.jobs import job_tools

        scheduler = job_tools.get_scheduler()
        if scheduler is None:
            try:
                from toolboxv2 import get_app
                isaa_ref = get_app("isaa.builder._init_job_tools").get_mod("isaa")
                scheduler = getattr(isaa_ref, "job_scheduler", None)
            except Exception as e:
                wprint(f"Job tools: ISAA mod lookup failed: {e}")
            if scheduler:
                job_tools.set_scheduler(scheduler)
        if scheduler is None:
            wprint("Job tools skipped: no live JobScheduler bound "
                   "(job_tools.set_scheduler)")
            return

        for tool_func, tool_name, tool_desc, tool_category in job_tools.get_tools():
            agent.add_tool(
                tool_func,
                name=tool_name,
                description=tool_desc,
                category=tool_category,
            )
        iprint("Job tools registered (source: live JobScheduler)")

    def _init_code_tools(self, agent: FlowAgent):
        """Register write_code / patch_code tools with LSP diagnostics.

        LSP-Manager aus der Agent-Base (lsp_manager.LSPManager, gleiche Quelle
        wie AgentSessionV2 enable_lsp) liefert Diagnostics nach jedem Write/Patch
        (pyflakes/ruff/tsc) statt vollem tb_analyze-Report.
        """
        from toolboxv2.mods.isaa.base.Agent.lsp_manager import LSPManager

        # ponytail: auto_install=False — kein Server-Download bei Build;
        # pyflakes-Fallback reicht. auto_install=True wenn echte LSP-Server gewuenscht.
        lsp = LSPManager(auto_install=False)
        lang_map = {".py": "python", ".js": "javascript", ".ts": "typescript",
                    ".jsx": "javascript", ".tsx": "typescriptreact"}

        async def _diagnose(file_path: str, content: str) -> str:
            lid = lang_map.get(Path(file_path).suffix.lower())
            if not lid:
                return ""
            try:
                diags = await lsp.get_diagnostics(str(file_path), content, lid)
            except Exception as e:
                return f"(LSP diagnostics failed: {e})"
            if not diags:
                return "LSP: clean"
            lines = []
            for d in diags[:25]:
                sev = getattr(getattr(d, "severity", None), "name", "ERROR")
                start = getattr(getattr(d, "range", None), "start", None)
                ln = (getattr(start, "line", 0) or 0) + 1
                lines.append(f"[LSP/{sev}] L{ln}: {d.message}")
            return "LSP diagnostics:\n" + "\n".join(lines)

        async def write_code(file_path: str, content: str) -> str:
            """Write a code file. Returns confirmation + LSP diagnostics."""
            try:
                p = Path(file_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                result = f"Wrote: {p} ({len(content)} chars)\n"
                result += await _diagnose(str(p), content)
                return result
            except Exception as e:
                return f"Error writing {file_path}: {e}"

        async def patch_code(file_path: str, old_str: str, new_str: str) -> str:
            """Patch a file via unique string replace. Returns result + LSP diagnostics."""
            try:
                p = Path(file_path)
                if not p.exists():
                    return f"Error: file not found: {p}"
                text = p.read_text(encoding="utf-8")
                n = text.count(old_str)
                if n == 0:
                    return f"Error: old_str not found in {p}. No changes made."
                if n > 1:
                    return f"Error: old_str matches {n} times in {p} — must be unique. Widen old_str. No changes made."
                new_text = text.replace(old_str, new_str, 1)
                p.write_text(new_text, encoding="utf-8")
                result = f"Patched: {p}\n"
                result += await _diagnose(str(p), new_text)
                return result
            except Exception as e:
                return f"Error patching {file_path}: {e}"

        agent.add_tools([
            {
                "tool_func": write_code,
                "name": "write_code",
                "description": ("Write a code file (file_path, content). Automatically "
                                "runs LSP diagnostics (pyflakes/ruff/tsc) and returns "
                                "the report directly."),
                "category": ["code", "dev", "write"],
                "flags": {"write_data": True},
            },
            {
                "tool_func": patch_code,
                "name": "patch_code",
                "description": ("Patch a file via unique string replace (file_path, "
                                "old_str, new_str; old_str must match exactly once). "
                                "Automatically runs LSP diagnostics and returns the report."),
                "category": ["code", "dev", "write"],
                "flags": {"write_data": True},
            },
        ])

    def _build_rate_limiter_config(self) -> dict:
        """Build rate limiter configuration dict"""
        rl = self.config.rate_limiter

        return {
            "features": {
                "rate_limiting": rl.enable_rate_limiting,
                "model_fallback": rl.enable_model_fallback,
                "key_rotation": rl.enable_key_rotation,
                "key_rotation_mode": rl.key_rotation_mode,
                "wait_if_all_exhausted": rl.wait_if_all_exhausted,
            },
            "api_keys": rl.api_keys,
            "fallback_chains": rl.fallback_chains,
            "limits": rl.custom_limits,
        }

    async def _init_world_model(self, agent: FlowAgent):
        """World model: live dict on the agent + world_model_get/edit (when active).
        No VFS file; the prompt block is rendered at the end of the static system
        prompt (world_model_block). Edits are written back to agent.json."""
        attach_world_model(agent, self.config.world_model, active=self.config.world_model_active,
                           config_path=getattr(self, "_config_path", None))
        iprint("World model attached")

    async def _process_mcp_config(self, agent: FlowAgent):
        """Process MCP configuration with automatic categorization"""
        if not self._mcp_config_data:
            return

        # Initialize MCP Session Manager
        from toolboxv2.mods.isaa.extras.mcp_session_manager import MCPSessionManager

        self._mcp_session_manager = MCPSessionManager()

        mcp_config = self._mcp_config_data

        if "mcpServers" not in mcp_config:
            return

        for server_name, server_config in mcp_config["mcpServers"].items():
            try:
                iprint(f"🔄 Processing MCP server: {server_name}")

                # Get session
                session = await self._mcp_session_manager.get_session(
                    server_name, server_config
                )
                if not session:
                    eprint(f"✗ Failed to create session for: {server_name}")
                    continue

                # Extract capabilities
                capabilities = await self._mcp_session_manager.extract_capabilities(
                    session, server_name
                )

                # Register tools with categories
                for tool_name, tool_info in capabilities.get("tools", {}).items():
                    wrapper_name = f"{server_name}_{tool_name}"

                    # Create tool wrapper
                    tool_wrapper = self._create_mcp_tool_wrapper(
                        server_name, tool_name, tool_info, session
                    )

                    # Determine categories
                    categories = [f"mcp_{server_name}", "mcp", server_name]

                    # Register in agent's ToolManager
                    agent.add_tool(
                        tool_wrapper,
                        name=wrapper_name,
                        description=tool_info.get(
                            "description", f"MCP tool: {tool_name}"
                        ),
                        category=categories,
                    )

                    self._mcp_tools[wrapper_name] = tool_info

                total_tools = len(capabilities.get("tools", {}))
                iprint(f"✓ Loaded {total_tools} tools from {server_name}")

                # Register tool group in RuleSet
                session_obj = await agent.session_manager.get_or_create("default")
                if session_obj.rule_set:
                    tool_names = [
                        f"{server_name}_{t}" for t in capabilities.get("tools", {}).keys()
                    ]
                    session_obj.rule_set.register_tool_group(
                        name=f"{server_name}_tools",
                        display_name=f"{server_name.replace('_', ' ').title()} Tools",
                        tool_names=tool_names,
                        trigger_keywords=[server_name.lower()],
                        auto_generated=True,
                    )

            except Exception as e:
                eprint(f"✗ Failed to load MCP server {server_name}: {e}")

        # Pass MCP session manager to agent
        agent._mcp_session_manager = self._mcp_session_manager

    def _create_mcp_tool_wrapper(
        self, server_name: str, tool_name: str, tool_info: dict, session
    ):
        """Create wrapper function for MCP tool"""
        import inspect

        input_schema = tool_info.get("input_schema", {})
        properties = input_schema.get("properties", {})
        required_params = set(input_schema.get("required", []))

        # Build parameters
        parameters = []
        for param_name, param_info in properties.items():
            param_type = param_info.get("type", "string")
            python_type = {
                "string": str,
                "integer": int,
                "number": float,
                "boolean": bool,
                "array": list,
                "object": dict,
            }.get(param_type, str)

            if param_name in required_params:
                param = inspect.Parameter(
                    param_name,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    annotation=python_type,
                )
            else:
                param = inspect.Parameter(
                    param_name,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    annotation=python_type,
                    default=None,
                )
            parameters.append(param)

        async def tool_wrapper(**kwargs):
            try:
                # Filter None values for optional params
                arguments = {
                    k: v
                    for k, v in kwargs.items()
                    if v is not None or k in required_params
                }

                # Validate required
                missing = required_params - set(arguments.keys())
                if missing:
                    raise ValueError(f"Missing required parameters: {missing}")

                result = await session.call_tool(tool_name, arguments)

                if hasattr(result, "content") and result.content:
                    content = result.content[0]
                    if hasattr(content, "text"):
                        return content.text
                    elif hasattr(content, "data"):
                        return content.data
                    return str(content)

                return "No content returned"

            except Exception as e:
                import traceback
                traceback.print_exc()
                raise RuntimeError(f"Error executing {tool_name}: {str(e)}")

        # Set metadata
        tool_wrapper.__name__ = f"{server_name}_{tool_name}"
        tool_wrapper.__doc__ = tool_info.get("description", f"MCP tool: {tool_name}")

        if parameters:
            tool_wrapper.__signature__ = inspect.Signature(parameters)

        return tool_wrapper

    async def _apply_persona_to_ruleset(self, agent: FlowAgent):
        """Apply persona patterns to RuleSet"""
        if not self._persona_patterns:
            return

        session = await agent.session_manager.get_or_create("default")
        if not session.rule_set:
            return

        for pattern_info in self._persona_patterns:
            # Add as learned pattern
            session.rule_set.learn_pattern(
                pattern=pattern_info["pattern"],
                source_situation="persona_config",
                confidence=0.9,
                category="persona",
                tags=pattern_info.get("traits", []),
            )

            # If has custom instructions, add as rule
            if pattern_info.get("instructions"):
                session.rule_set.add_rule(
                    situation="general",
                    intent="respond",
                    instructions=[pattern_info["instructions"]],
                    rule_id=f"persona_{pattern_info['profile_name']}",
                    confidence=0.95,
                )

        # Persona in die Systemdatei /vfs_guide.md (frueher system_context.md, die es nicht mehr gibt;
        # der alte Schluessel ohne fuehrenden "/" traf ohnehin nie - die Persona kam nirgends an)
        if self.config.active_persona:
            persona_data = self.config.persona_profiles.get(
                self.config.active_persona, {}
            )
            agent._persona_section = self._build_persona_context(persona_data)   # weitere Sessions: init_session_tools
            session.vfs.set_persona_section(agent._persona_section)

        iprint("Persona patterns applied to RuleSet")

    def _build_persona_context(self, persona_data: dict) -> str:
        """Build persona context string for VFS"""
        lines = [
            "",
            "# Active Persona",
            f"Name: {persona_data.get('name', 'Default')}",
            f"Style: {persona_data.get('style', 'professional')}",
            f"Tone: {persona_data.get('tone', 'friendly')}",
        ]

        traits = persona_data.get("personality_traits", [])
        if traits:
            lines.append(f"Traits: {', '.join(traits)}")

        instructions = persona_data.get("custom_instructions", "")
        if instructions:
            lines.append(f"Instructions: {instructions}")

        return "\n".join(lines)

    # =========================================================================
    # FACTORY METHODS
    # =========================================================================

    @classmethod
    def create_developer_agent(
        cls, name: str = "DeveloperAgent", with_mcp: bool = True, with_a2a: bool = False
    ) -> "FlowAgentBuilder":
        """Create a pre-configured developer agent"""
        builder = (
            cls()
            .with_name(name)
            .with_developer_persona()
            .with_checkpointing(enabled=True, interval_seconds=300)
            .verbose(True)
        )

        if with_mcp:
            builder.enable_mcp_server(port=8001)
        if with_a2a:
            builder.enable_a2a_server(port=5001)

        return builder

    @classmethod
    def create_analyst_agent(cls, name: str = "AnalystAgent") -> "FlowAgentBuilder":
        """Create a pre-configured data analyst agent"""
        return (
            cls()
            .with_name(name)
            .with_analyst_persona()
            .with_checkpointing(enabled=True)
            .verbose(False)
        )

    @classmethod
    def create_general_assistant(
        cls, name: str = "AssistantAgent", full_integration: bool = True
    ) -> "FlowAgentBuilder":
        """Create a general-purpose assistant with full integration"""
        builder = (
            cls()
            .with_name(name)
            .with_assistant_persona()
            .with_checkpointing(enabled=True)
        )

        if full_integration:
            builder.enable_mcp_server()
            builder.enable_a2a_server()

        return builder

    @classmethod
    def create_creative_agent(cls, name: str = "CreativeAgent") -> "FlowAgentBuilder":
        """Create a creative assistant agent"""
        return (
            cls()
            .with_name(name)
            .with_creative_persona()
            .with_temperature(0.8)
            .with_checkpointing(enabled=True)
        )

    @classmethod
    def create_executive_agent(
        cls, name: str = "ExecutiveAgent", with_integrations: bool = True
    ) -> "FlowAgentBuilder":
        """Create an executive assistant agent"""
        builder = (
            cls()
            .with_name(name)
            .with_executive_persona()
            .with_checkpointing(enabled=True)
        )

        if with_integrations:
            builder.enable_a2a_server()

        return builder


# =============================================================================
# EXAMPLE USAGE
# =============================================================================


async def example_usage():
    """Example usage of the new FlowAgentBuilder"""

    # Example 1: Simple developer agent
    agent = await (
        FlowAgentBuilder()
        .with_name("MyDev")
        .with_developer_persona()
        .with_models("openrouter/anthropic/claude-3-haiku", "openrouter/openai/gpt-4o")
        .with_system_message("You are an expert Python developer.")
        .with_temperature(0.7)
        .with_checkpointing(enabled=True)
        .build()
    )

    # Example 2: Agent with rate limiter configuration
    agent2 = await (
        FlowAgentBuilder()
        .with_name("RateLimitedAgent")
        .with_rate_limiter(enable_model_fallback=True, key_rotation_mode="drain")
        .add_api_key("vertex_ai", "AIza_KEY_1")
        .add_api_key("vertex_ai", "AIza_KEY_2")
        .add_fallback_chain(
            "vertex_ai/gemini-2.5-pro",
            ["vertex_ai/gemini-2.5-flash", "vertex_ai/gemini-2.0-flash"],
        )
        .set_model_limits(
            "vertex_ai/gemini-2.5-pro", rpm=2, input_tpm=32000, is_free_tier=True
        )
        .build()
    )

    # Example 3: Agent with world model
    agent3 = await (
        FlowAgentBuilder()
        .with_name("WorldAware")
        .with_world_model(
            {
                "project_name": "MyProject",
                "environment": "production",
                "team_members": ["Alice", "Bob"],
                "deadlines": {"phase1": "2025-02-01"},
            }
        )
        .build()
    )

    # Example 4: Agent with MCP tools
    mcp_config = {
        "mcpServers": {
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@anthropic/mcp-server-filesystem", "/workspace"],
            }
        }
    }

    agent4 = await (
        FlowAgentBuilder()
        .with_name("MCPAgent")
        .load_mcp_tools_from_config(mcp_config)
        .enable_mcp_server(port=8000)
        .build()
    )

    # Example 5: Using factory methods
    dev_agent = await FlowAgentBuilder.create_developer_agent("QuickDev").build()

    print("All agents created successfully!")


if __name__ == "__main__":
    asyncio.run(example_usage())
