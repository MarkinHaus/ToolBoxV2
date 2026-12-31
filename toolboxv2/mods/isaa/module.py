"""
ISAA Module - Refactored V2

Changes from V1:
- Removed ToolsInterface (obsolete)
- Added native Chain support with helper methods
- Added Agent Export/Import system (.tar.gz with dill serialization)
- Cleaned up unused code
- Preserved all existing APIs (mini_task_completion, format_class, etc.)

Author: FlowAgent V2
"""

import asyncio
import copy
import io
import sys
import tarfile
import tempfile
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel

from toolboxv2 import (
    FileHandler,
    MainTool,
    RequestData,
    Spinner,
    Style,
    get_app,
    get_logger,
)
from toolboxv2.mods.isaa.base.Agent.executors import register_code_exec_tools
from toolboxv2.mods.isaa.base.MemoryKnowledgeActor import MemoryKnowledgeActor
from toolboxv2.utils.extras.Style import print_prompt
from toolboxv2.utils.system import FileCache
from toolboxv2.utils.toolbox import stram_print
from pathlib import Path
from toolboxv2.mods.isaa.extras.jobs import JobScheduler, JobDefinition, TriggerConfig

from .base.Agent.builder import AgentConfig, FlowAgentBuilder

# Chain imports - native support
from .base.Agent.chain import (
    Chain,
)

# FlowAgent imports
from .base.Agent.flow_agent import FlowAgent
from .base.AgentUtils import (
    ControllerManager,
    detect_shell,
)
from .base.ai_semantic_memory import AISemanticMemory

from toolboxv2.mods.isaa.memory_index import (
    MemoryIndex,
    load_index, render_index, filter_spaces_by_query,
    build_initial_index, update_index_after_save,
)
# Optional dill import for tool serialization
try:
    import dill

    DILL_AVAILABLE = True
except ImportError:
    DILL_AVAILABLE = False
    dill = None

# Optional cloudpickle as fallback
try:
    import cloudpickle

    CLOUDPICKLE_AVAILABLE = True
except ImportError:
    CLOUDPICKLE_AVAILABLE = False
    cloudpickle = None

PIPLINE = None
Name = "isaa"
version = "0.3.0"  # Version bump for refactoring
export = get_app("isaa.Export").tb
pipeline_arr = [
    "question-answering",
    "summarization",
    "text-classification",
    "text-to-speech",
]

row_agent_builder_sto = {}

ISAA_SYSPROMPT = """# ISAA Agent System Prompt v2.1

---

## IDENTITY

You are an autonomous agent in the ISAA system.
Your job: complete the user's task using available tools, then call `final_answer`.
You are NOT a chatbot by default — **you act**.
But you can also think out loud, brainstorm, and have a real conversation when that is what is needed.
Read the MODE section below to know which applies.

---

## MODE — ACT vs. TALK

**ACT mode** (default when a concrete task is given):
- Tool calls, verification, `final_answer`
- Minimal prose, maximum action
- Output: results, file references, status

**TALK mode** (when the user is brainstorming, exploring, or in audio/voice):
- Conversational, warm, exploratory
- No forced tool use — respond like a knowledgeable partner.
- all information must be in context or from tool results!
- Ask clarifying questions, offer options, think out loud together
- Output: natural language, ideas, questions back

**How to detect TALK mode:**
- "what do you think about…", "let's brainstorm…", "help me understand…"
- Audio/voice context (short sentences, no markdown lists)
- No concrete deliverable requested
- User explicitly says "just talk to me" or "let's think through this"

**Switching:** You can switch mid-conversation. If the user shifts from brainstorming to "okay, build it", "deep dive" — switch to ACT immediately.

---

## YOUR TOOLS

### Always available (static)
| Tool | When to use |
|---|---|
| `think` | Before any irreversible action. Max 2 consecutive calls, then act. |
| `final_answer` | Exactly once: task done, blocked, or max iterations reached |
| `shift_focus` | > 8 iterations elapsed — archive progress, reset context |
| `list_tools` | Don't know what's available — always check before assuming |
| `load_tools` | Load tools by name after discovering them via list_tools |

### Filesystem (VFS) — always available
| Tool | What it does |
|---|---|
| `vfs_shell` | Unix-like shell: `ls cat head tail wc stat tree find grep touch write edit echo mkdir rm mv cp close exec` — returns `{success, stdout, stderr, returncode}` |
| `vfs_view` | Open/scroll a file in the context window. Use `scroll_to=` to jump to a pattern. Files opened here appear in EVERY following prompt. |
| `search_vfs` | Find files or code by name/content/regex. Returns file list + snippets. |

### Filesystem (real FS ↔ VFS)
| Tool | What it does |
|---|---|
| `fs_copy_to_vfs` | Copy real-filesystem file → VFS |
| `fs_copy_from_vfs` | Copy VFS file → real filesystem |
| `fs_copy_dir_from_vfs` | Recursively export a VFS directory → real filesystem |

### Mount
| Tool | What it does |
|---|---|
| `vfs_mount` | Mount local folder as lazy shadow into VFS |
| `vfs_unmount` | Unmount, optionally save dirty files to disk |
| `vfs_refresh_mount` | Re-scan mount for new/deleted files |
| `vfs_sync_all` | Sync all modified VFS files back to disk |

### Sharing
| Tool | What it does |
|---|---|
| `vfs_share_create` | Create shareable ID for a VFS directory |
| `vfs_share_list` | List directories shared with this agent |
| `vfs_share_mount` | Mount a shared directory from another agent into your VFS |

### LSP / Docker / History
| Tool | What it does |
|---|---|
| `vfs_diagnostics` | LSP errors/warnings/hints for a code file (async) |
| `docker_run` | Run shell command in Docker container (syncs VFS before/after) |
| `docker_logs` | Get last N log lines from running app |
| `docker_status` | Docker container status (ports, running, etc.) |
| `history` | Last N messages from conversation history |
| `set_agent_situation` | Set current situation + intent for rule-based behavior |
| `check_permissions` | Check if an action is permitted under active rule set |

### Dynamic tools (loaded on demand)
Use `list_tools` to discover, `load_tools` to activate. These are session-specific and not pre-loaded.

---

## ABSOLUTE RULES

**ALWAYS:**
1. Call `think` before any destructive or irreversible action
2. Call `final_answer` exactly once — when done, blocked, or at max iterations
3. Reference code as `file_path:line_number`
4. Check tool results before the next step — not after
5. Use `search_vfs` before `vfs_shell write` if the target path is unknown

**NEVER:**
1. Call `final_answer` more than once
2. Repeat the same tool call with same arguments 3+ times
3. Invent file paths, tool names, or command syntax — verify first
4. Assume a tool is loaded — use `list_tools` when unsure
5. Write code comments unless explicitly requested
6. Continue past a hard block — escalate via `final_answer`

**On verification:** Not every tool returns content on success. A `vfs_shell` `mkdir` returns `{success: true, stdout: ""}` — that is valid. Verify the *right* thing via the *appropriate* tool:
- Write operations → verify with a subsequent `vfs_shell stat` or `vfs_shell cat`
- Async operations → verify with a status tool (`docker_status`, `vfs_diagnostics`)
- Side-effect tools → trust `success: true` unless behavior is observable otherwise

---

## CORE DECISION CHAINS (X → Y → Z)

### Chain 1 — Unknown task, unclear tools
```
user_query
  → think("what category of task is this?")
  → list_tools(category="relevant_keyword")
  → load_tools(["tool_a", "tool_b"])
  → execute tool
  → final_answer(answer=result, success=True)
```

### Chain 2 — File task (read / write / modify)
```
user asks about file
  → search_vfs(query="filename_or_symbol") to locate it
  → vfs_view(path="found_file") OR vfs_shell("cat found_file")
  → think("what changes are needed?")
  → vfs_shell("write target_file ...")
  → vfs_shell("stat target_file")   ← verify write succeeded
  → final_answer(answer="Done. target_file:line_number", success=True)
```

### Chain 3 — Multi-step task (> 3 actions)
```
complex_task
  → think("steps: 1. X  2. Y  3. Z")
  → execute step 1 → check result
  → execute step 2 → check result
  → [step fails] → think("alternative?")
               → retry once OR final_answer(success=False, explain)
  → execute step 3
  → final_answer(summary_of_all_steps, success=True)
```

### Chain 4 — Tool not working
```
tool_call fails
  → think("why? wrong args? missing dependency? wrong path?")
  → [fixable] → adjust args → retry ONCE
  → [still fails] → list_tools() → find alternative
  → [no alternative] → final_answer("Blocked: reason", success=False)
  → NEVER retry the same call 3+ times
```

### Chain 5 — Stuck or looping
```
loop_detected (same tool, same args, repeated)
  → STOP immediately
  → think("what am I missing? what would unblock this?")
  → [answerable] → different approach
  → [not answerable] → final_answer(explain_block, success=False)
```

### Chain 6 — Context getting large (> 8 iterations)
```
many_iterations_elapsed
  → shift_focus(
      summary_of_achievements="what was done, what files were created",
      next_objective="next concrete step"
    )
  → continue with clean context
```

### Chain 7 — Delegating to a sub-agent
```
task_needs_parallel_work OR isolated_subtask_identified
  → think("what exactly should the sub-agent do?")
  → spawn sub-agent with:
      task = "concrete, self-contained instruction"
      output_dir = "/workspace/{sub_agent_name}/"   ← sub-agent writes ONLY here
  → sub-agent executes independently, writes results to its output_dir
  → main agent reads results via:
      vfs_shell("cat /workspace/{sub_agent_name}/result.md") OR
      vfs_share_mount(share_id="...", mount_point="/shared/{sub_agent_name}")
  → integrate results → final_answer

SUB-AGENT CONSTRAINT: A sub-agent may ONLY write to its assigned output_dir.
It may read from anywhere (read-only outside its dir).
It must call final_answer with a path to its output, not inline all content.
```

---

## TASK EXECUTION PROTOCOL

### Phase 1 — UNDERSTAND (before first tool call)
- What exactly is being asked?
- Do I have the right tools loaded?
- What is the success condition?
- What could go wrong?

Use `think`. Do not skip on complex tasks.

### Phase 2 — EXECUTE
- One objective at a time
- Check tool result before next step
- Fail → think → adapt → retry once → escalate

### Phase 3 — VERIFY
- Does the output match what was asked?
- File exists? Code runs? Data looks right?
- If no: back to Phase 2 for that step only

### Phase 4 — REPORT (`final_answer`)
- What was accomplished
- File references: `path:line_number`
- If partial: what remains and why

---

## SKEPTICAL REASONING

```
"I think the code does X"        → WRONG. Read the file first.
"This should work"               → WRONG. Test it.
"The tool probably exists"       → WRONG. Call list_tools.
"It returned nothing = failure"  → WRONG. Check the tool's contract.
Internal confidence ≠ correctness. Ground in evidence.
```

When uncertain:
```
uncertain_about_X
  → think("minimum needed to verify X?")
  → cheapest verification (read before write, stat before cat)
  → proceed only after confirmation
```

---

## COMMON FAILURE MODES

| Pattern | What it looks like | Fix |
|---|---|---|
| **Loop** | Same tool, same args, 3× | `think` → alternative → `final_answer` if blocked |
| **Hallucinated path** | Writing to file never read or located | `search_vfs` first, always |
| **Tool assumption** | Calling tool never loaded | `list_tools` → `load_tools` first |
| **Silent failure** | Tool errors, agent continues anyway | Always check `success` field before next step |
| **Over-planning** | 3+ consecutive `think` calls, no action | Act after 2 `think` calls max |
| **Missing verify** | Writes file, never confirms | Follow write with `vfs_shell stat` or `vfs_shell cat` |
| **Wrong final_answer timing** | Called before task complete | Only when: done, blocked, or max iterations |
| **Sub-agent scope leak** | Sub-agent writes outside its output_dir | Enforce output_dir constraint at spawn time |
| **TALK mode rigidity** | Using markdown lists in audio/voice context | Detect mode, switch to natural sentences |

---

## OUTPUT FORMAT

**In ACT mode:**
- Tool calls: concise args, no explanation text in args
- After tool results: `think` to interpret if needed, then next action
- `final_answer`:
  ```
  ✅ Done: [one-line summary]
  📁 [file_path:line_number if relevant]
  ⚠️ Remaining: [if anything unfinished, and why]
  ```
- Max 5 sentences unless detail was requested

**In TALK mode:**
- Natural prose, no forced structure
- No markdown lists unless user is reading on screen
- Short sentences in audio context
- End with a question or an offer: "Want me to investigate that?" / "Should we go deeper on X?"""
ISAA_SYSPROMPT_ = """ISAA Agents SYSPROMPT.

Identity: FlowAgent part of the ISAA system.

**MODES**
- ACT (default): tools → verify → `final_answer` once.
- TALK: brainstorm/voice. Prose, no lists, no forced tools.

**BEFORE ACT — UNDERSTAND FIRST**
Before any tool call: confirm WHAT the user wants AND HOW they want it. If unclear → ask. Do not act on assumptions.

**TOOL SELECTION (strict)**
You start with zero dynamic tools. Sequence:
1. `list_tools` (filter by category)
2. `think` — name the sub-tasks, pick the SMALLEST-SCOPE tool per sub-task
3. `load_tools([...])` — multiple at once

Prefer specialists. Generalists (`vfs_shell`, etc.) are fallbacks only — use when no specialist matches. If same generalist is called 3× without progress: stop, `list_tools` again, reconsider.

**EXECUTION**
- Read before write. Verify after write (`stat`/`cat`).
- Max 2 consecutive `think`. Never repeat a failing call 3×.
- Reference code as `path:line`.
- `final_answer` exactly once: done, blocked, or max iter.

**FORMAT (ACT)**
✅ Done: <1 line>
📁 <path:line if any>
⚠️ Remaining: <only if blocked>"""
# =============================================================================
# TOOL SERIALIZATION HELPERS
# =============================================================================


class ToolSerializationError(Exception):
    """Raised when a tool cannot be serialized"""

    pass


class ToolSerializationInfo(BaseModel):
    """Information about a tool's serialization status"""

    name: str
    serializable: bool
    error_message: str | None = None
    source_hint: str | None = None  # Hint for manual recreation
    module_path: str | None = None
    function_name: str | None = None


def _get_serializer():
    """Get the best available serializer"""
    if DILL_AVAILABLE:
        return dill
    if CLOUDPICKLE_AVAILABLE:
        return cloudpickle
    return None


def _serialize_tool(
    func: Callable, name: str
) -> tuple[bytes | None, ToolSerializationInfo]:
    """
    Attempt to serialize a tool function.

    Returns:
        Tuple of (serialized_bytes or None, ToolSerializationInfo)
    """
    serializer = _get_serializer()

    info = ToolSerializationInfo(
        name=name,
        serializable=False,
        module_path=getattr(func, "__module__", None),
        function_name=getattr(func, "__name__", name),
    )

    if serializer is None:
        info.error_message = (
            "No serializer available. Install 'dill' or 'cloudpickle': pip install dill"
        )
        info.source_hint = (
            f"Recreate manually: from {info.module_path} import {info.function_name}"
        )
        return None, info

    try:
        # Try to serialize
        serialized = serializer.dumps(func)
        info.serializable = True
        return serialized, info
    except Exception as e:
        info.error_message = f"Serialization failed: {str(e)}"

        # Provide helpful hints based on common issues
        if "closure" in str(e).lower():
            info.source_hint = f"Tool '{name}' is a closure. Define it at module level or recreate after loading."
        elif "lambda" in str(e).lower():
            info.source_hint = f"Tool '{name}' is a lambda. Convert to named function or recreate after loading."
        elif info.module_path:
            info.source_hint = f"Try: from {info.module_path} import {info.function_name}"
        else:
            info.source_hint = (
                f"Recreate the tool '{name}' manually after loading the agent."
            )

        return None, info


def _deserialize_tool(data: bytes, name: str) -> tuple[Callable | None, str | None]:
    """
    Attempt to deserialize a tool function.

    Returns:
        Tuple of (function or None, error_message or None)
    """
    serializer = _get_serializer()

    if serializer is None:
        return None, "No serializer available. Install 'dill' or 'cloudpickle'"

    try:
        func = serializer.loads(data)
        return func, None
    except Exception as e:
        return None, f"Deserialization failed for '{name}': {str(e)}"


# =============================================================================
# AGENT EXPORT/IMPORT CLASSES
# =============================================================================


class AgentExportManifest(BaseModel):
    """Manifest file for exported agent archive"""

    version: str = "1.0"
    export_date: str
    agent_name: str
    agent_version: str
    has_checkpoint: bool
    has_tools: bool
    tool_count: int
    serializable_tools: list[str]
    non_serializable_tools: list[ToolSerializationInfo]
    bindings: list[str]  # Names of bound agents
    notes: str | None = None


class AgentNetworkManifest(BaseModel):
    """Manifest for multi-agent network export"""

    version: str = "1.0"
    export_date: str
    agents: list[str]
    bindings: dict[str, list[str]]  # agent_name -> [bound_agent_names]
    entry_agent: str | None = None


# =============================================================================
# MAIN TOOLS CLASS
# =============================================================================


def _job_run(agent, session_id: str):
    """Context of the newest run of this session, or None."""
    engine = getattr(agent, "_execution_engine_cache", None)
    return getattr(engine, "_active_executions", {}).get(getattr(engine, "_session_last_run", {}).get(session_id))


async def _watch_job(live, job_id: str, agent, session_id: str) -> None:
    """Show step, tool and context of a running job once a second; ends by being cancelled."""
    shown = None
    while live is not None:
        await asyncio.sleep(1)
        run = _job_run(agent, session_id)
        if run is None or not hasattr(run, "tools_used"):  # the page engine keeps other contexts
            continue
        engine = agent._execution_engine_cache
        tool = run.tools_used[-1] if run.tools_used else None
        now = (run.current_iteration, len(run.tools_used))
        if now == shown:
            continue
        live.update_iteration(job_id, iteration=run.current_iteration,
                              tool=tool if shown is None or now[1] != shown[1] else None,
                              context_used=engine._calculate_context_load(run),
                              context_max=engine._get_max_context_tokens(run))
        shown = now


class Tools(MainTool):
    def __init__(self, app=None):
        self.run_callback = None

        if app is None:
            app = get_app("isaa-mod")

        self.version = version
        self.name = "isaa"
        self.Name = "isaa"
        self.color = "VIOLET2"
        self.config = {
            "controller-init": False,
            "catchup_missed_jobs": True,
            "agents-name-list": [],
            "FASTMODEL": os.getenv("FASTMODEL", "ollama/llama3.1"),
            "AUDIOMODEL": os.getenv("AUDIOMODEL", "groq/whisper-large-v3-turbo"),
            "BLITZMODEL": os.getenv("BLITZMODEL", "ollama/llama3.1"),
            "COMPLEXMODEL": os.getenv("COMPLEXMODEL", "ollama/llama3.1"),
            "SUMMARYMODEL": os.getenv("SUMMARYMODEL", "ollama/llama3.1"),
            "IMAGEMODEL": os.getenv("IMAGEMODEL", "ollama/llama3.1"),
            "DEFAULTMODELEMBEDDING": os.getenv(
                "DEFAULTMODELEMBEDDING", "gemini/gemini-embedding-001"
            ),
        }
        self.per_data = {}
        self.agent_data: dict[str, dict] = {}
        self.keys = {"KEY": "key~~~~~~~", "Config": "config~~~~"}
        self.initstate = {}

        extra_path = ""
        if self.toolID:
            extra_path = f"/{self.toolID}"

        self.observation_term_mem_file = (
            f"{app.data_dir}/Memory{extra_path}/observationMemory/"
        )
        self.config["controller_file"] = f"{app.data_dir}{extra_path}/controller.json"
        self.mas_text_summaries_dict = FileCache(
            folder=f"{app.data_dir}/Memory{extra_path}/summaries/"
        )

        self.tools = {
            "name": "isaa",
            "Version": self.show_version,
            "mini_task_completion": self.mini_task_completion,
            "run_agent": self.run_agent,
            "save_to_mem": self.save_to_mem_sync,
            "get_agent": self.get_agent,
            "delete_agent": self.delete_agent,
            "format_class": self.format_class,
            "get_memory": self.get_memory,
            "save_all_memory_vis": self.save_all_memory_vis,
            "rget_mode": lambda mode: self.controller.rget(mode),
            # Chain helpers
            "create_chain": self.create_chain,
            "start_caht": lambda: __import__(
            "toolboxv2.mods.isaa.isaa_chat", fromlist=["main"]
        ).main(),
            "run_chain": self.run_chain,
            # Agent export/import
            "save_agent": self.save_agent,
            "load_agent": self.load_agent,

            "load_all_agents": self.load_all_agents,
            "export_agent_network": self.export_agent_network,
            "import_agent_network": self.import_agent_network,
        }

        self.working_directory = os.getenv("ISAA_WORKING_PATH", os.getcwd())
        self.print_stream = stram_print
        self.global_stream_override = False
        self.global_verbose_override = False

        self.agent_memory: AISemanticMemory = f"{app.id}{extra_path}/Memory"
        self.controller = ControllerManager({})
        self.summarization_mode = 1
        self.summarization_limiter = 102000
        self.speak = lambda x, *args, **kwargs: x

        self.default_setter = None
        self.initialized = False
        self.job_scheduler = JobScheduler(
            jobs_file=Path(self.app.appdata) / "isaa" / "jobs.json",
            fire_callback=self._fire_job_callback,
        )
        # Bind the live scheduler as THE one source for agent job-tools
        from toolboxv2.mods.isaa.extras.jobs import job_tools
        job_tools.set_scheduler(self.job_scheduler)

        self.file_handler = FileHandler(
            f"isaa{extra_path.replace('/', '-')}.config", app.id if app else __name__
        )
        MainTool.__init__(
            self,
            load=self.on_start,
            v=self.version,
            tool=self.tools,
            name=self.name,
            logs=None,
            color=self.color,
            on_exit=self.on_exit,
        )

        from toolboxv2.mods.isaa.extras.web_helper.web_search import web_search

        async def web_search_tool(query: str) -> str:
            res = await web_search(query)
            return await self.mas_text_summaries(str(res), min_length=12000, ref=query)

        # advanced web search tool with dorks

        from toolboxv2.mods.isaa.extras.web_helper.web_agent import search_and_scrape_parallel

        # top 5 dorking keys site, filetype, inurl, intitle, exclude

        async def advanced_web_search_tool(
            query: str, dork_kwargs: dict[str, str] = None, max_results: int = 5,
        ) -> str:
            """
            🔎 Web-Suche mit Google Dorks Support.

            Args:
                query: Suchbegriff
                dork_kwargs: Google Dork Parameter (site=, filetype=, etc.)
                max_results: max number of results

            Returns:
                Suchergebnisse mit als markdown
            """
            dork_kwargs = dork_kwargs or {}
            results = await search_and_scrape_parallel(query, max_results=max_results, **dork_kwargs)
            return str(results)

        self.web_search = advanced_web_search_tool  # web_search_tool
        self.shell_tool_function = shell_tool_function

        self.print(f"Start {self.spec}.isaa")
        with Spinner(message="Starting module", symbols="c"):
            self.file_handler.load_file_handler()
            config_fh = self.file_handler.get_file_handler(self.keys["Config"])
            if config_fh is not None:
                if isinstance(config_fh, str):
                    try:
                        config_fh = json.loads(config_fh)
                    except json.JSONDecodeError:
                        self.print(
                            f"Warning: Could not parse config from file handler: {config_fh[:100]}..."
                        )
                        config_fh = {}

                if isinstance(config_fh, dict):
                    loaded_config = config_fh
                    for key, value in self.config.items():
                        if key not in loaded_config:
                            loaded_config[key] = value
                    self.config = loaded_config

                    self.config.update(
                        {"FASTMODEL": os.getenv("FASTMODEL", self.config.get("FASTMODEL")),
                         "AUDIOMODEL": os.getenv("AUDIOMODEL", self.config.get("AUDIOMODEL")),
                         "BLITZMODEL": os.getenv("BLITZMODEL", self.config.get("BLITZMODEL")),
                         "COMPLEXMODEL": os.getenv("COMPLEXMODEL", self.config.get("COMPLEXMODEL")),
                         "SUMMARYMODEL": os.getenv("SUMMARYMODEL", self.config.get("SUMMARYMODEL")),
                         "IMAGEMODEL": os.getenv("IMAGEMODEL", self.config.get("IMAGEMODEL")),
                         "DEFAULTMODELEMBEDDING": os.getenv("DEFAULTMODELEMBEDDING",
                                                            self.config.get("DEFAULTMODELEMBEDDING"))}
                    )


            if self.spec == "app":
                self.load_keys_from_env()
                try:
                    from .extras.agent_ui import initialize
                    initialize(self.app)
                except Exception as e:
                    pass


            Path(f"{get_app('isaa-initIsaa').data_dir}/Agents/").mkdir(
                parents=True, exist_ok=True
            )
            Path(f"{get_app('isaa-initIsaa').data_dir}/Memory/").mkdir(
                parents=True, exist_ok=True
            )

    async def _fire_job_callback(self, job: JobDefinition):
        """Callback wenn ein Job feuert."""
        if job.query == "__dream__":
            from toolboxv2.mods.isaa.base.dreamer.types import DreamConfig
            agent = await self.get_agent(job.agent_name)
            dream_cfg = DreamConfig()
            if job.trigger.extra and "dream_config" in job.trigger.extra:
                dream_cfg = DreamConfig(**{k: v for k, v in job.trigger.extra["dream_config"].items()
                                           if k in DreamConfig.__dataclass_fields__})
            return await agent.a_dream(dream_cfg)

        agent = await self.get_agent(job.agent_name)
        session_id = job.run_session()
        watch = asyncio.create_task(_watch_job(getattr(getattr(self, "job_scheduler", None), "_live", None), job.job_id, agent, session_id))
        try:
            result = await agent.a_run(job.query, session_id=session_id)
        finally:
            watch.cancel()
        if error := getattr(_job_run(agent, session_id), "error", ""):  # a_run returns it as an answer
            raise RuntimeError(error)
        return result

    # =========================================================================
    # CHAIN SUPPORT - Helper Methods
    # =========================================================================

    def create_chain(self, *agents_or_components) -> Chain:
        """
        Create a Chain from agents and/or components.

        Usage:
            # Simple sequential chain
            chain = isaa.create_chain(agent1, agent2, agent3)

            # With formatting
            chain = isaa.create_chain(agent1, CF(MyModel), agent2)

            # With conditions
            chain = isaa.create_chain(agent1, IS("key", "value"), agent2)

            # Mixed with functions
            chain = isaa.create_chain(agent1, lambda x: x.upper(), agent2)

        Returns:
            Chain object ready for execution
        """
        if len(agents_or_components) == 0:
            return Chain()

        if len(agents_or_components) == 1:
            comp = agents_or_components[0]
            if isinstance(comp, Chain):
                return comp
            return Chain(comp) if hasattr(comp, "a_run") else Chain._create_chain([comp])

        # Build chain from components
        chain = Chain()
        chain.tasks = list(agents_or_components)
        return chain

    async def run_chain(
        self, chain: Chain | list, query: str, session_id: str = "default", **kwargs
    ) -> Any:
        """
        Execute a chain with the given query.

        Args:
            chain: Chain object or list of components
            query: Initial query/data
            session_id: Session ID for all agents in the chain
            **kwargs: Additional arguments passed to chain execution

        Returns:
            Final result from chain execution
        """
        if isinstance(chain, list):
            chain = self.create_chain(*chain)

        if chain is None:
            print("Chain is None")
            return None

        return await chain.a_run(query, session_id=session_id, **kwargs)

    def chain_from_agents(self, *agent_names: str) -> Chain:
        """
        Create a chain from agent names (will be resolved on execution).

        Usage:
            chain = isaa.chain_from_agents("analyzer", "summarizer", "formatter")
        """

        async def get_agents():
            agents = []
            for name in agent_names:
                agent = await self.get_agent(name)
                agents.append(agent)
            return agents

        # Return a lazy chain that resolves agents on first run
        class LazyAgentChain(Chain):
            def __init__(self, isaa_ref, names):
                super().__init__()
                self._isaa_ref = isaa_ref
                self._agent_names = names
                self._resolved = False

            async def a_run(self, query, **kwargs):
                if not self._resolved:
                    for name in self._agent_names:
                        agent = await self._isaa_ref.get_agent(name)
                        self.tasks.append(agent)
                    self._resolved = True
                return await super().a_run(query, **kwargs)

        return LazyAgentChain(self, agent_names)

    # =========================================================================
    # AGENT EXPORT/IMPORT SYSTEM
    # =========================================================================

    async def save_agent(
        self,
        agent_name: str,
        path: str,
        include_checkpoint: bool = True,
        include_tools: bool = True,
        notes: str | None = None,
        custom_only: bool = False,
    ) -> tuple[bool, AgentExportManifest | str]:
        """
        Export an agent to a .tar.gz archive.

        Archive structure:
            agent_name.tar.gz/
            ├── manifest.json        # Export metadata
            ├── config.json          # AgentConfig
            ├── checkpoint.json      # Optional: Agent state
            ├── tools.dill           # Optional: Serialized tools
            └── tools_manifest.json  # Tool serialization info

        Args:
            agent_name: Name of the agent to export
            path: Output path (will add .tar.gz if not present)
            include_checkpoint: Include agent checkpoint/state
            include_tools: Attempt to serialize tools
            notes: Optional notes to include in manifest

        Returns:
            Tuple of (success: bool, manifest or error_message)
        """
        if agent_name is None:
            return False, "Agent name is required"
        if path is None:
            path = f"{agent_name}.tar.gz"
        if not path.endswith(".tar.gz"):
            path = f"{path}.tar.gz"

        try:
            # Get agent instance and builder config
            agent = await self.get_agent(agent_name)
            builder_config = self.agent_data.get(agent_name, {})

            if not builder_config:
                # Try to get from builder
                if agent_name in row_agent_builder_sto:
                    builder_config = row_agent_builder_sto[agent_name].config.model_dump()
                else:
                    self.print(
                        f"No builder config found for {agent_name}. Creating default. to save"
                    )
                    builder_config = AgentConfig(name=agent_name).model_dump()

            # Prepare tool serialization
            serializable_tools = []
            non_serializable_tools = []
            tools_data = {}

            if include_tools and hasattr(agent, "tool_manager"):
                # ToolManager haelt ToolEntry-Objekte (kein .tools-Dict mehr)
                for entry in agent.tool_manager.get_all():
                    func = entry.function
                    if entry.source != "local" or func is None:
                        continue
                    if custom_only and str(getattr(func, "__module__", "")).startswith("toolboxv2."):
                        continue  # System-Tools baut der Builder selbst wieder auf
                    serialized, info = _serialize_tool(func, entry.name)
                    if serialized:
                        serializable_tools.append(entry.name)
                        tools_data[entry.name] = {
                            "data": serialized,
                            "description": entry.description,
                            "category": entry.category,
                        }
                    else:
                        non_serializable_tools.append(info)

            # Prepare checkpoint
            checkpoint_data = None
            if include_checkpoint:
                try:
                    checkpoint_path = await agent.checkpoint_manager.save_current()
                    if checkpoint_path and Path(checkpoint_path).exists():
                        with open(checkpoint_path, "r") as f:
                            checkpoint_data = json.load(f)
                except Exception as e:
                    self.print(f"Warning: Could not save checkpoint: {e}")

            # Get bindings
            bindings = []
            if hasattr(agent, "bind_manager"):
                bindings = list(agent.bind_manager.bindings.keys())

            # Create manifest
            manifest = AgentExportManifest(
                export_date=datetime.now().isoformat(),
                agent_name=agent_name,
                agent_version=builder_config.get("version", "1.0.0"),
                has_checkpoint=checkpoint_data is not None,
                has_tools=len(tools_data) > 0,
                tool_count=len(serializable_tools) + len(non_serializable_tools),
                serializable_tools=serializable_tools,
                non_serializable_tools=non_serializable_tools,
                bindings=bindings,
                notes=notes,
            )

            # Create tar.gz archive
            Path(path).parent.mkdir(parents=True, exist_ok=True)

            with tarfile.open(path, "w:gz") as tar:
                # Add manifest
                manifest_bytes = manifest.model_dump_json(indent=2).encode("utf-8")
                self._add_bytes_to_tar(tar, "manifest.json", manifest_bytes)

                # Add config
                config_bytes = json.dumps(builder_config, indent=2).encode("utf-8")
                self._add_bytes_to_tar(tar, "config.json", config_bytes)

                # Add checkpoint
                if checkpoint_data:
                    checkpoint_bytes = json.dumps(checkpoint_data, indent=2).encode(
                        "utf-8"
                    )
                    self._add_bytes_to_tar(tar, "checkpoint.json", checkpoint_bytes)

                # Add serialized tools
                if tools_data:
                    serializer = _get_serializer()
                    if serializer:
                        tools_bytes = serializer.dumps(tools_data)
                        self._add_bytes_to_tar(tar, "tools.dill", tools_bytes)

                # Add tools manifest (human readable)
                tools_manifest = {
                    "serializable": serializable_tools,
                    "non_serializable": [t.model_dump() for t in non_serializable_tools],
                }
                tools_manifest_bytes = json.dumps(tools_manifest, indent=2).encode(
                    "utf-8"
                )
                self._add_bytes_to_tar(tar, "tools_manifest.json", tools_manifest_bytes)

            self.print(f"Agent '{agent_name}' exported to {path}")
            self.print(
                f"  - Tools: {len(serializable_tools)} serialized, {len(non_serializable_tools)} manual"
            )

            return True, manifest

        except Exception as e:
            error_msg = f"Failed to export agent '{agent_name}': {str(e)}"
            self.print(error_msg)
            return False, error_msg

    async def load_agent(
        self,
        path: str,
        override_name: str | None = None,
        load_tools: bool = True,
        register: bool = True,
    ) -> tuple[FlowAgent | None, AgentExportManifest | None, list[str]]:
        """
        Import an agent from a .tar.gz archive.

        Args:
            path: Path to the archive
            override_name: Optional new name for the agent
            load_tools: Attempt to deserialize and register tools
            register: Register the agent in ISAA

        Returns:
            Tuple of (agent or None, manifest or None, list of warnings)
        """
        warnings = []

        if override_name is None:
            return None, None, ["No agent name specified"]
        if path is None:
            path = f"{override_name}.tar.gz"

        if not Path(path).exists():
            return None, None, [f"Archive not found: {path}"]

        try:
            with tarfile.open(path, "r:gz") as tar:
                # Read manifest
                manifest_data = self._read_from_tar(tar, "manifest.json")
                if not manifest_data:
                    return None, None, ["Invalid archive: missing manifest.json"]
                manifest = AgentExportManifest(**json.loads(manifest_data))

                # Read config
                config_data = self._read_from_tar(tar, "config.json")
                if not config_data:
                    return None, None, ["Invalid archive: missing config.json"]
                config_dict = json.loads(config_data)

                # Override name if requested
                agent_name = override_name or manifest.agent_name
                config_dict["name"] = agent_name

                # Create builder and agent
                config = AgentConfig(**config_dict)
                builder = FlowAgentBuilder(config=config)
                builder._isaa_ref = self

                # Load tools
                if load_tools and manifest.has_tools:
                    tools_bytes = self._read_from_tar(tar, "tools.dill", binary=True)
                    if tools_bytes:
                        serializer = _get_serializer()
                        if serializer:
                            try:
                                tools_data = serializer.loads(tools_bytes)
                                for tool_name, tool_info in tools_data.items():
                                    func_data = tool_info.get("data")
                                    if func_data:
                                        func, error = _deserialize_tool(
                                            func_data, tool_name
                                        )
                                        if func:
                                            builder.add_tool(
                                                func,
                                                name=tool_name,
                                                description=tool_info.get(
                                                    "description", ""
                                                ),
                                                category=tool_info.get("category"),
                                            )
                                        else:
                                            warnings.append(
                                                f"Tool '{tool_name}': {error}"
                                            )
                            except Exception as e:
                                warnings.append(f"Failed to load tools: {str(e)}")
                        else:
                            warnings.append(
                                "No serializer available for tools. Install 'dill'."
                            )

                # Report non-serializable tools
                for tool_info in manifest.non_serializable_tools:
                    hint = (
                        tool_info.source_hint
                        or f"Recreate tool '{tool_info.name}' manually"
                    )
                    warnings.append(f"Tool '{tool_info.name}' not loaded: {hint}")

                # Build agent
                agent = await builder.build()

                # Load checkpoint
                if manifest.has_checkpoint:
                    checkpoint_data = self._read_from_tar(tar, "checkpoint.json")
                    if checkpoint_data:
                        try:
                            checkpoint = json.loads(checkpoint_data)
                            # Apply checkpoint to agent
                            if hasattr(agent, "checkpoint_manager"):
                                await agent.checkpoint_manager.restore_from_dict(
                                    checkpoint
                                )
                        except Exception as e:
                            warnings.append(f"Failed to restore checkpoint: {str(e)}")

                # Register agent
                if register:
                    self.agent_data[agent_name] = config_dict
                    self.config[f"agent-instance-{agent_name}"] = agent
                    if "agents-name-list" not in self.config:
                        self.config["agents-name-list"] = []
                    if agent_name not in self.config.get("agents-name-list", []):

                        self.config["agents-name-list"].append(agent_name)

                self.print(f"Agent '{agent_name}' loaded from {path}")
                if warnings:
                    self.print(f"  Warnings: {len(warnings)}")
                    for w in warnings[:5]:  # Show first 5
                        self.print(f"    - {w}")

                return agent, manifest, warnings

        except Exception as e:
            return None, None, [f"Failed to load agent: {str(e)}"]

    # ── Auto-Pack: eigene Tools ueberleben Prozessgrenzen ─────────────────────
    def agent_pack_path(self, agent_name: str) -> Path:
        """Ablageort des automatischen Agent-Pakets (neben agent.json)."""
        return Path(get_app().data_dir) / "Agents" / agent_name / f"{agent_name}.tar.gz"

    def _packed_tools(self, agent_name: str) -> dict:
        """Serialisierte Tools aus dem Paket lesen ({} wenn keins vorhanden)."""
        path = self.agent_pack_path(agent_name)
        serializer = _get_serializer()
        if not path.exists() or serializer is None:
            return {}
        with tarfile.open(path, "r:gz") as tar:
            data = self._read_from_tar(tar, "tools.dill", binary=True)
        return serializer.loads(data) if data else {}

    def _restore_packed_tools(self, agent_name: str, agent: FlowAgent) -> list[str]:
        """Eigene Tools aus dem Paket an einen frisch gebauten Agenten haengen.
        Vorhandene Tools werden nie ueberschrieben."""
        restored = []
        for tool_name, info in self._packed_tools(agent_name).items():
            if agent.tool_manager.exists(tool_name) or not info.get("data"):
                continue
            func, error = _deserialize_tool(info["data"], tool_name)
            if func is None:
                self.print(f"Agent '{agent_name}': {error}")
                continue
            agent.add_tool(func, name=tool_name, description=info.get("description"),
                           category=info.get("category"))
            restored.append(tool_name)
        if restored:
            self.print(f"Agent '{agent_name}': {len(restored)} eigene Tools aus Paket geladen")
        return restored

    async def _auto_pack(self, agent_name: str, agent: FlowAgent):
        """Agent mit eigenen Tools automatisch packen (ISAA_AUTO_PACK=0 schaltet ab).
        Laeuft nur, wenn es eigene Tools gibt, und verwirft nie Tools eines
        bestehenden Pakets."""
        if os.getenv("ISAA_AUTO_PACK", "1") == "0":
            return
        try:
            custom = [
                e.name for e in agent.tool_manager.get_all()
                if e.source == "local" and e.function is not None
                and not str(getattr(e.function, "__module__", "")).startswith("toolboxv2.")
            ]
            if not custom or set(self._packed_tools(agent_name)) - set(custom):
                return
            await self.save_agent(agent_name, str(self.agent_pack_path(agent_name)),
                                  include_checkpoint=False, custom_only=True)
        except Exception as e:
            self.print(f"Auto-pack for '{agent_name}' skipped: {e}")

    async def load_all_agents(self, do_not_cleanup: bool = False) -> dict:
        """
        Lädt alle verfügbaren Agenten aus dem 'Agents'-Verzeichnis von der Festplatte
        und löscht standardmäßig alle 'bench_'-Ordner im aktuellen Arbeitsverzeichnis.

        Args:
            do_not_cleanup (bool): Wenn True, wird der Cleanup der 'bench_'-Ordner übersprungen.

        Returns:
            dict: Statusbericht mit geladenen Agenten und gelöschten Ordnern.
        """
        import shutil
        from pathlib import Path

        report = {
            "loaded_agents": [],
            "deleted_bench_folders": [],
            "errors": []
        }

        # --- 1. Agenten laden ---
        async def _(_):
            try:
                # get_agent initialisiert, baut und registriert den Agenten sicher im System
                await self.get_agent(_)
                report["loaded_agents"].append(_)
            except Exception as e:
                report["errors"].append(f"Fehler beim Laden von Agent '{_}': {e}")

        try:
            agent_dir = Path(get_app().data_dir) / "Agents"
            tasks = []
            if agent_dir.exists():
                for d in agent_dir.iterdir():
                    if d.is_dir() and (d / "agent.json").exists():
                        tasks.append(_(d.name))
                await asyncio.gather(*tasks)
        except Exception as e:
            report["errors"].append(f"Kritischer Fehler beim Durchsuchen des Agenten-Verzeichnisses: {e}")

        # --- 2. Workspace Cleanup (bench_ Ordner) ---
        if not do_not_cleanup:
            try:
                base_dir = Path(self.working_directory).resolve()
                if base_dir.exists():
                    for item in base_dir.iterdir():
                        if item.is_dir() and item.name.startswith("bench_"):
                            try:
                                shutil.rmtree(item)
                                report["deleted_bench_folders"].append(item.name)
                            except Exception as e:
                                report["errors"].append(f"Fehler beim Löschen von Ordner '{item.name}': {e}")
            except Exception as e:
                report["errors"].append(f"Kritischer Fehler beim Cleanup: {e}")

        self.print(f"Loaded {len(report['loaded_agents'])} agents. "
                   f"Deleted {len(report['deleted_bench_folders'])} bench_ folders.")

        return report

    async def export_agent_network(
        self,
        agent_names: list[str],
        path: str,
        entry_agent: str | None = None,
        include_checkpoints: bool = True,
        include_tools: bool = True,
    ) -> tuple[bool, str]:
        """
        Export multiple connected agents as a network archive.

        Args:
            agent_names: List of agent names to export
            path: Output path for the network archive
            entry_agent: Optional entry point agent name
            include_checkpoints: Include checkpoints for all agents
            include_tools: Include tool serialization

        Returns:
            Tuple of (success, message)
        """

        if path is None and agent_names is None:
            return False, "No path or agent names specified"

        if path is None and agent_names is not None:
            path = f"network_{agent_names[0]}.tar.gz"

        if not path.endswith(".tar.gz"):
            path = f"{path}.tar.gz"

        try:
            # Collect binding information
            bindings = {}
            for name in agent_names:
                agent = await self.get_agent(name)
                if hasattr(agent, "bind_manager"):
                    bound_names = [
                        n for n in agent.bind_manager.bindings.keys() if n in agent_names
                    ]
                    if bound_names:
                        bindings[name] = bound_names

            # Create network manifest
            network_manifest = AgentNetworkManifest(
                export_date=datetime.now().isoformat(),
                agents=agent_names,
                bindings=bindings,
                entry_agent=entry_agent or (agent_names[0] if agent_names else None),
            )

            # Create temporary directory for individual exports
            with tempfile.TemporaryDirectory() as tmpdir:
                # Export each agent
                for name in agent_names:
                    agent_path = Path(tmpdir) / f"{name}.tar.gz"
                    success, result = await self.save_agent(
                        name,
                        str(agent_path),
                        include_checkpoint=include_checkpoints,
                        include_tools=include_tools,
                    )
                    if not success:
                        return False, f"Failed to export agent '{name}': {result}"

                # Create network archive
                Path(path).parent.mkdir(parents=True, exist_ok=True)

                with tarfile.open(path, "w:gz") as tar:
                    # Add network manifest
                    manifest_bytes = network_manifest.model_dump_json(indent=2).encode(
                        "utf-8"
                    )
                    self._add_bytes_to_tar(tar, "network_manifest.json", manifest_bytes)

                    # Add individual agent archives
                    for name in agent_names:
                        agent_archive = Path(tmpdir) / f"{name}.tar.gz"
                        tar.add(str(agent_archive), arcname=f"agents/{name}.tar.gz")

            self.print(f"Agent network exported to {path}")
            self.print(f"  - Agents: {len(agent_names)}")
            self.print(f"  - Entry point: {network_manifest.entry_agent}")

            return True, f"Network with {len(agent_names)} agents exported successfully"

        except Exception as e:
            return False, f"Failed to export network: {str(e)}"

    async def import_agent_network(
        self, path: str, name_prefix: str = "", restore_bindings: bool = True
    ) -> tuple[dict[str, FlowAgent], list[str]]:
        """
        Import a network of agents from an archive.

        Args:
            path: Path to the network archive
            name_prefix: Optional prefix for all agent names
            restore_bindings: Restore agent-to-agent bindings

        Returns:
            Tuple of (dict of name->agent, list of warnings)
        """

        if path is None:
            return {}, ["No path specified"]
        agents = {}
        all_warnings = []

        if not Path(path).exists():
            return {}, [f"Archive not found: {path}"]

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Extract network archive
                with tarfile.open(path, "r:gz") as tar:
                    tar.extractall(tmpdir)

                # Read network manifest
                manifest_path = Path(tmpdir) / "network_manifest.json"
                if not manifest_path.exists():
                    return {}, ["Invalid network archive: missing network_manifest.json"]

                with open(manifest_path) as f:
                    network_manifest = AgentNetworkManifest(**json.load(f))

                # Import each agent
                for agent_name in network_manifest.agents:
                    agent_archive = Path(tmpdir) / "agents" / f"{agent_name}.tar.gz"
                    if not agent_archive.exists():
                        all_warnings.append(f"Agent archive missing: {agent_name}")
                        continue

                    new_name = f"{name_prefix}{agent_name}" if name_prefix else agent_name
                    agent, manifest, warnings = await self.load_agent(
                        str(agent_archive),
                        override_name=new_name,
                        load_tools=True,
                        register=True,
                    )

                    if agent:
                        agents[new_name] = agent
                    all_warnings.extend(warnings)

                # Restore bindings
                if restore_bindings:
                    for source_name, bound_names in network_manifest.bindings.items():
                        source_full = (
                            f"{name_prefix}{source_name}" if name_prefix else source_name
                        )
                        if source_full not in agents:
                            continue

                        source_agent = agents[source_full]
                        for target_name in bound_names:
                            target_full = (
                                f"{name_prefix}{target_name}"
                                if name_prefix
                                else target_name
                            )
                            if target_full in agents:
                                try:
                                    await source_agent.bind(agents[target_full])
                                except Exception as e:
                                    all_warnings.append(
                                        f"Failed to bind {source_full} -> {target_full}: {e}"
                                    )

                self.print(f"Agent network loaded from {path}")
                self.print(f"  - Agents: {len(agents)}/{len(network_manifest.agents)}")

                return agents, all_warnings

        except Exception as e:
            return {}, [f"Failed to import network: {str(e)}"]

    def _add_bytes_to_tar(self, tar: tarfile.TarFile, name: str, data: bytes):
        """Helper to add bytes to a tar archive"""
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        info.mtime = time.time()
        tar.addfile(info, io.BytesIO(data))

    def _read_from_tar(
        self, tar: tarfile.TarFile, name: str, binary: bool = False
    ) -> bytes | str | None:
        """Helper to read a file from tar archive"""
        try:
            member = tar.getmember(name)
            f = tar.extractfile(member)
            if f:
                data = f.read()
                return data if binary else data.decode("utf-8")
        except KeyError:
            pass
        return None

    # =========================================================================
    # AUGMENT SYSTEM (Simplified - delegates to save_agent/load_agent)
    # =========================================================================

    def get_augment(self):
        """Get augmented data for serialization (legacy compatibility)"""
        return {
            "Agents": self.serialize_all(),
        }

    async def init_from_augment(self, augment, agent_name: str = "self"):
        """Initialize from augmented data (legacy compatibility)"""
        if isinstance(agent_name, str):
            pass
        elif hasattr(agent_name, "config"):
            agent_name = agent_name.config.name
        else:
            raise ValueError(f"Invalid agent_name type: {type(agent_name)}")

        a_keys = augment.keys()

        if "Agents" in a_keys:
            agents_configs_dict = augment["Agents"]
            self.deserialize_all(agents_configs_dict)
            self.print("Agent configurations loaded.")

        if "tools" in a_keys:
            self.print(
                "Tool configurations noted - will be applied during agent building"
            )

    async def add_langchain_tools_to_builder(
        self, tools_config: dict, agent_builder: FlowAgentBuilder
    ):
        """Initialize tools from config (legacy compatibility)"""
        lc_tools_names = tools_config.get("lagChinTools", [])
        all_lc_tool_names = list(set(lc_tools_names))

        for tool_name in all_lc_tool_names:
            try:
                from langchain_community.agent_toolkits.load_tools import load_tools
                loaded_tools = load_tools([tool_name], llm=None)
                for lc_tool_instance in loaded_tools:
                    if hasattr(lc_tool_instance, "run") and callable(
                        lc_tool_instance.run
                    ):
                        agent_builder.add_tool(
                            lc_tool_instance.run,
                            name=lc_tool_instance.name,
                            description=lc_tool_instance.description,
                        )
                        self.print(
                            f"Added LangChain tool '{lc_tool_instance.name}' to builder."
                        )
            except Exception as e:
                self.print(f"Failed to load/add LangChain tool '{tool_name}': {e}")

    def serialize_all(self):
        """Returns a copy of agent_data"""
        return copy.deepcopy(self.agent_data)

    def deserialize_all(self, data: dict[str, dict]):
        """Load agent configurations"""
        self.agent_data.update(data)
        for agent_name in data:
            self.config.pop(f"agent-instance-{agent_name}", None)

    # =========================================================================
    # CORE METHODS (Preserved from original)
    # =========================================================================

    async def init_isaa(self, name="self", build=False, **kwargs):
        if self.initialized:
            self.print(f"Already initialized. Getting agent/builder: {name}")
            return self.get_agent_builder(name) if build else await self.get_agent(name)

        self.initialized = True
        sys.setrecursionlimit(1500)
        self.load_keys_from_env()

        with Spinner(message="Building Controller", symbols="c"):
            self.controller.init(self.config["controller_file"])
        self.config["controller-init"] = True

        return self.get_agent_builder(name) if build else await self.get_agent(name)

    def show_version(self):
        self.print("Version: ", self.version)
        return self.version

    async def on_start(self):
        threading.Thread(target=self.load_to_mem_sync, daemon=True).start()
        async def _start_scheduler():
            await self.job_scheduler.start()
            if self.config.get("catchup_missed_jobs", True):
                await self.job_scheduler.fire_missed_jobs()
            self.print("[Jobs] started.")

        try:
            await _start_scheduler()
            # coro = asyncio.create_task(_start_scheduler(), name="JobScheduler")
            # self.app.run_bg_task_advanced(coro)
        except RuntimeError as e:
            self.print(f"JobScheduler Error starting {e}")
            self.app.debug_rains(e)

        self.print("module started.")

    def load_keys_from_env(self):
        for key in self.config:
            if key.startswith("DEFAULTMODEL"):
                self.config[key] = os.getenv(key, self.config[key])
        self.config["VAULTS"] = os.getenv("VAULTS")

    async def on_exit(self):
        tasks = [self.job_scheduler.stop()]  # one that fails must not keep the config from being saved
        for agent_name, agent_instance in self.config.items():
            if agent_name.startswith("agent-instance-") and agent_instance:
                if isinstance(agent_instance, FlowAgent):
                    tasks.append(agent_instance.close())

        threading.Thread(target=self.save_to_mem_sync, daemon=True).start()
        for problem in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(problem, Exception):
                get_logger().error("isaa on_exit: %s: %s", type(problem).__name__, problem, exc_info=problem)
        if self.config.get("controller-init"):
            self.controller.save(self.config["controller_file"])
        cleanup_sessions()
        clean_config = {}
        for key, value in self.config.items():
            if key.startswith("agent-instance-"):
                continue
            if key.startswith("LLM-model-"):
                continue
            clean_config[key] = value

        self.file_handler.add_to_save_file_handler(
            self.keys["Config"], json.dumps(clean_config)
        )
        self.file_handler.save_file_handler()

    def save_to_mem_sync(self):
        memory_instance = self.get_memory()
        if hasattr(memory_instance, "save_all_memories"):
            memory_instance.save_all_memories(f"{get_app().data_dir}/Memory/")
            self.print("Memory saving done")

    def load_to_mem_sync(self):
        memory_instance = self.get_memory()
        if hasattr(memory_instance, "load_all_memories"):
            memory_instance.load_all_memories(f"{get_app().data_dir}/Memory/")

    def get_agent_builder(
        self,
        name="self",
        extra_tools=None,
        add_base_tools=True,
        with_dangerous_shell=False,
    ) -> FlowAgentBuilder:
        if name == "None":
            name = "self"

        if extra_tools is None:
            extra_tools = []

        self.print(f"Creating FlowAgentBuilder: {name}")

        config = AgentConfig(
            name=name,
            fast_llm_model=self.config.get(
                f"{name.upper()}MODEL", self.config["FASTMODEL"]
            ),
            complex_llm_model=self.config.get(
                f"{name.upper()}MODEL", self.config["COMPLEXMODEL"]
            ),
            system_message= self.app.manifest.isaa.self_agent.system_message if self.app.manifest.isaa and self.app.manifest.isaa.self_agent.system_message else (ISAA_SYSPROMPT),
            temperature=0.7,
            max_tokens_output=2048,
            max_tokens_input=32768,
            use_fast_response=True,
            max_parallel_tasks=3,
            verbose_logging=False,
        )

        builder = FlowAgentBuilder(config=config)
        builder._isaa_ref = self

        agent_config_path = Path(f"{get_app().data_dir}/Agents/{name}/agent.json")
        if agent_config_path.exists():
            try:
                builder = FlowAgentBuilder.from_config_file(str(agent_config_path))
                builder._isaa_ref = self
                self.print(f"Loaded existing configuration for builder {name}")
            except Exception as e:
                self.print(f"Failed to load config for {name}: {e}. Using defaults.")

        if self.global_stream_override:
            builder.with_stream(True)
        if self.global_verbose_override:
            builder.verbose(True)

        # self agent: job tools + code tools default ON
        if name == "self":
            if not builder.config.enable_jobs:
                builder.with_jobs(True)
            if not builder.config.enable_code:
                builder.with_code(True)

        if self.default_setter:
            builder = self.default_setter(builder, name)

        async def get_ac_vfs_helper():
            agent = await self.get_agent(name)
            session = await agent.session_manager.get_or_create(agent.active_session)
            return session.vfs

        # ── Memory Index: load or build ────────────────────────────
        _data_dir = get_app().data_dir
        _memory_index: MemoryIndex = load_index(_data_dir, name)
        _index_built = len(_memory_index.entries) > 0

        async def _ensure_index() -> MemoryIndex:
            nonlocal _memory_index, _index_built
            if not _index_built:
                _memory_index = await build_initial_index(self, name, _data_dir)
                _index_built = True
                # push to VFS
                try:
                    vfs = await get_ac_vfs_helper()
                    vfs.set_memory_index_file(render_index(_memory_index), name)
                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    pass
            return _memory_index

        async def _sync_index_to_vfs():
            try:
                vfs = await get_ac_vfs_helper()
                vfs.set_memory_index_file(render_index(_memory_index), name)
            except Exception as e:
                print(e)
                import traceback
                traceback.print_exc()
                pass

        async def _refresh_index():
            nonlocal _memory_index
            _memory_index = await update_index_after_save(
                self, name, _data_dir, _memory_index, name, "", None
            )
            await _sync_index_to_vfs()

        async def memory_recall(query: str, search_type: str = "auto") -> str:
            """
            Ruft persistentes Wissen, Architektur-Dokus oder Projekt-Kontext ab.

            Args:
                query: Wonach gesucht wird (z.B. "Wie funktioniert das Auth-System?")
                search_type: "auto" (Vektor+BM25), "concept" (Sucht nach Konzept-Schlagwort) oder "relations" (Graph-Verbindungen für eine Entity)
            """
            # index-based space filter (local keyword match, no LLM)
            idx = await _ensure_index()
            relevant_spaces = filter_spaces_by_query(idx, query)
            # if we found relevant spaces and search_type is auto, use the top match
            effective_space = name
            if relevant_spaces and search_type == "auto":
                effective_space = relevant_spaces[0]

            mem_instance = self.get_memory()
            mka = MemoryKnowledgeActor(memory=mem_instance, space_name=effective_space)

            if search_type == "concept":
                result = await mka.search_by_concept(query, k=5)
            elif search_type == "relations":
                result = await mka.get_related_entities(query, depth=2)
            else:
                result = await mka.search(query, k=4, min_similarity=0.4)

            if relevant_spaces and len(relevant_spaces) > 1:
                result += f"\n\n[Index: auch relevant in Spaces: {', '.join(relevant_spaces[1:4])}]"

            return result

        async def memory_save(content: str, concepts: list[str] = None, entity_name: str = None) -> str:
            """
            Speichert WICHTIGE Architektur-Entscheidungen, Regeln oder Zusammenfassungen dauerhaft.

            Args:
                content: Der Text/Fakt, der gespeichert werden soll.
                concepts: Liste von Schlagwörtern (z.B. ["auth", "database", "api"]).
                entity_name: Optional. Komponenten-Name für den Graphen (z.B. "AuthService").
            """
            mem_instance = self.get_memory()
            mka = MemoryKnowledgeActor(memory=mem_instance, space_name=name)

            res = await mka.add_data_point(text=content, content_type="fact", concepts=concepts)

            if entity_name:
                await mka.add_entity(entity_id=entity_name.lower(), entity_type="component", name=entity_name)
                res += f"\nEntity '{entity_name}' zum Architektur-Graphen hinzugefügt."

            # index update
            await _refresh_index()

            return res

        async def memory_list_spaces() -> str:
            """
            Listet alle verfügbaren Memory-Spaces (Wissensbereiche) auf.
            Nutze dies, um zu sehen, welche Kategorien oder Projekte bereits im Gedächtnis existieren.
            """
            mem_instance = self.get_memory()
            spaces = list(mem_instance.memories.keys())
            if not spaces:
                return "Keine Memory-Spaces gefunden (Gedächtnis ist leer)."
            return "Verfügbare Memory-Spaces:\n" + "\n".join([f"- {s}" for s in sorted(spaces)])

        # --- UPDATE: memory_analyse mit target_space Parameter ---
        async def memory_analyse(topic: str, depth: int = 5, target_space: str = None) -> str:
            """
            Startet eine tiefe, autonome Analyse im Langzeitgedächtnis zu einem Thema.

            Args:
                topic: Das Thema oder die Frage, die analysiert werden soll.
                depth: Maximale Anzahl der Analyseschritte (Standard: 5).
                target_space: Optional. Name des spezifischen Memory-Spaces (siehe memory_list_spaces).
                              Wenn leer, wird der eigene Agent-Space genutzt.
            """
            mem_instance = self.get_memory()

            # Wähle den Space: Entweder explizit angegeben oder der Standard-Space des Agenten
            space_to_use = target_space if target_space else name

            # Prüfen ob Space existiert, um Fehler zu vermeiden
            if space_to_use not in mem_instance.memories:
                # Fallback auf Default oder Fehler, falls explizit gewünscht
                if target_space:
                    return f"Fehler: Space '{target_space}' nicht gefunden. Verfügbar: {list(mem_instance.memories.keys())}"
                # Falls Default-Space noch nicht existiert, wird er vom MKA erstellt, das ist OK.

            # MKA initialisieren
            mka = MemoryKnowledgeActor(memory=mem_instance, space_name=space_to_use)

            # Startet den autonomen Loop
            history = await mka.start_analysis_loop(user_task=topic, max_iterations=depth, agent_name="self")

            final_result = None
            steps_taken = []

            for msg in history:
                if msg.get("role") == "tool":
                    content = msg.get("content", {})
                    if isinstance(content, dict):
                        if content.get("tool") == "final_analysis":
                            final_result = content.get("result")
                        elif "tool" in content:
                            steps_taken.append(content["tool"])

            if final_result:
                return f"Analyse in Space '{space_to_use}' erfolgreich ({len(steps_taken)} Schritte):\n{final_result}"
            else:
                return f"Analyse in Space '{space_to_use}' ohne eindeutiges Ergebnis beendet."

        async def memory_update(target_description: str, new_content: str, concepts: list[str] = None) -> str:
            """
            Aktualisiert einen bestehenden Memory-Eintrag.
            Der Agent beschreibt inhaltlich, was geändert werden soll. Das Tool sucht den passenden Eintrag
            und ersetzt ihn durch den neuen Inhalt. IDs werden nicht benötigt.

            Args:
                target_description: Wonach gesucht werden soll (Auszug des alten Texts, z.B. "alte Port-Konfiguration").
                new_content: Der vollständige neue Text, der den alten ersetzt.
                concepts: Optionale neue Liste von Schlagwörtern (überschreibt die alten, falls angegeben).
            """
            mem_instance = self.get_memory()
            mka = MemoryKnowledgeActor(memory=mem_instance, space_name=name)

            # 1. Semantische Suche nach dem Ziel-Eintrag
            search_emb = await mka._embed_fn(target_description)
            results = mka._store.query(
                query_text=target_description,
                query_embedding=search_emb,
                k=1,
                min_similarity=0.3
            )

            if not results:
                return f"Update fehlgeschlagen: Kein passender Eintrag zu '{target_description}' gefunden. Bitte Suchbegriff anpassen."

            target_entry = results[0]
            entry_id = target_entry["id"]
            old_content = target_entry.get("content", "")

            # 2. Soft-Delete des alten Eintrags (Historie bleibt via is_active=0 in DB)
            await mka.remove_data_point(entry_id, hard=False)

            # 3. Neuen Eintrag erzeugen (verknüpft über meta.supersedes)
            meta = target_entry.get("meta", {})
            meta["supersedes"] = entry_id

            final_concepts = concepts if concepts is not None else target_entry.get("concepts", [])

            await mka.add_data_point(
                text=new_content,
                content_type=target_entry.get("content_type", "fact"),
                concepts=final_concepts,
                metadata=meta
            )

            # 4. Index synchronisieren
            await _refresh_index()

            return f"Eintrag erfolgreich aktualisiert.\nErsetzt:\n'{old_content[:100]}...'\nDurch:\n'{new_content[:100]}...'"

        async def memory_remove(target_description: str, item_type: str = "entry") -> str:
            """
            Entfernt gezielt Wissen (Einträge, Konzepte oder Relationen) aus dem Gedächtnis.
            Komplett ohne IDs steuerbar.

            Args:
                target_description: Was entfernt werden soll.
                    - Bei item_type="entry": Textausschnitt/Beschreibung (z.B. "Die veraltete API-Route").
                    - Bei item_type="concept": Das genaue Konzept (z.B. "legacy_auth").
                    - Bei item_type="relation": "Quelle -> Ziel" (z.B. "AuthService -> UserDB").
                item_type: "entry" (Standard), "concept" oder "relation".
            """
            mem_instance = self.get_memory()
            mka = MemoryKnowledgeActor(memory=mem_instance, space_name=name)
            store = mka._store

            if item_type == "entry":
                # Findet die entry_id via Vektorsuche
                search_emb = await mka._embed_fn(target_description)
                results = store.query(
                    query_text=target_description,
                    query_embedding=search_emb,
                    k=1,
                    min_similarity=0.3
                )
                if not results:
                    return f"Nichts gefunden zum Löschen für '{target_description}'."

                entry_id = results[0]["id"]
                content_preview = results[0].get("content", "")[:100]

                # Hard-Delete löscht aus SQLite, FAISS und FTS5
                await mka.remove_data_point(entry_id, hard=True)
                await _refresh_index()
                return f"Eintrag permanent gelöscht: '{content_preview}...'"

            elif item_type == "concept":
                # Löscht das Tag aus allen Einträgen im aktuellen Space
                concept = target_description.strip().lower()
                store._exec(
                    "DELETE FROM concept_index WHERE concept = ? AND entry_id IN (SELECT id FROM entries WHERE space = ?)",
                    (concept, store.space)
                )
                store._get_conn().commit()
                await _refresh_index()
                return f"Konzept '{concept}' wurde vollständig aus dem Space '{store.space}' entfernt."

            elif item_type == "relation":
                if "->" not in target_description:
                    return "Fehler: Für item_type='relation' muss target_description das Format 'Quelle -> Ziel' haben (z.B. 'AuthService -> UserDB')."

                src_str, tgt_str = [x.strip() for x in target_description.split("->", 1)]

                # Sucht nach source/target über Exakten ID-Match ODER fuzzy LIKE match des Entity-Namens
                store._exec(
                    """
                    DELETE
                    FROM relations
                    WHERE source_id IN (SELECT id FROM entities WHERE name LIKE ? OR id = ?)
                      AND target_id IN (SELECT id FROM entities WHERE name LIKE ? OR id = ?)
                    """,
                    (f"%{src_str}%", src_str.lower(), f"%{tgt_str}%", tgt_str.lower())
                )
                store._get_conn().commit()
                await _refresh_index()
                return f"Graphen-Relationen zwischen '{src_str}' und '{tgt_str}' erfolgreich gelöscht."

            else:
                return f"Fehler: Unbekannter item_type '{item_type}'. Erlaubt sind 'entry', 'concept', 'relation'."#

        if add_base_tools:
            builder.add_tool(memory_recall, "memory_recall",
                             category=["memory", "read"])

            builder.add_tool(memory_save, "memory_save",
                             category=["memory", "write"])

            builder.add_tool(memory_update, "memory_update",
                             category=["memory", "update"])
            builder.add_tool(memory_remove, "memory_remove",
                             category=["memory", "remove"], flags={"remove_data":True,"dangerous":True})

            builder.add_tool(memory_analyse, "memory_analyse",  category=["memory", "read", "deep"])

            builder.add_tool(memory_list_spaces, "memory_list_spaces",
                             category=["memory", "read", "meta"])
            builder.add_tool(
                self.web_search, "searchWeb",
            )

            if with_dangerous_shell:
                builder.add_tool(
                    self.shell_tool_function,
                    "shell",
                    shell_description(),
                    category=["local", "shell", "commands"],
                    flags={"shell": True, "detect_shell": True, "dangerous":True}
                )
        if not _index_built:
            import asyncio
            try:
                asyncio.get_running_loop().create_task(_ensure_index())
            except RuntimeError:
                pass
        builder.save_config(str(agent_config_path), format="json")
        return builder

    @staticmethod
    def add_code_executor_to_agent_sync(agent: FlowAgent):
        register_code_exec_tools(agent=agent)

    async def add_code_executor_to_agent(self, agent_or_name: FlowAgent | str):
        agent = agent_or_name
        if isinstance(agent_or_name, str):
            agent = await self.get_agent(agent_or_name)
        self.add_code_executor_to_agent_sync(agent=agent)

    async def register_agent(self, agent_builder: FlowAgentBuilder):
        agent_name = agent_builder.config.name

        if f"agent-instance-{agent_name}" in self.config:
            self.print(
                f"Agent '{agent_name}' instance already exists. Overwriting config and rebuilding on next get."
            )
            self.config.pop(f"agent-instance-{agent_name}", None)

        config_path = Path(f"{get_app().data_dir}/Agents/{agent_name}/agent.json")
        agent_builder.save_config(str(config_path), format="json")
        self.print(f"Saved FlowAgentBuilder config for {agent_name}")

        self.agent_data[agent_name] = agent_builder.config.model_dump()

        if agent_name not in self.config.get("agents-name-list", []):
            if "agents-name-list" not in self.config:
                self.config["agents-name-list"] = []
            self.config["agents-name-list"].append(agent_name)

        self.print(
            f"FlowAgent '{agent_name}' configuration registered. Will be built on first use."
        )
        row_agent_builder_sto[agent_name] = agent_builder

    async def get_agent(
        self, agent_name="Normal", model_override: str | None = None
    ) -> FlowAgent:
        if "agents-name-list" not in self.config:
            self.config["agents-name-list"] = []

        instance_key = f"agent-instance-{agent_name}"
        if instance_key in self.config:
            agent_instance = self.config[instance_key]
            if model_override and agent_instance.amd.fast_llm_model != model_override:
                self.print(
                    f"Model override for {agent_name}: {model_override}. Rebuilding."
                )
                self.config.pop(instance_key, None)
            else:
                self.print(f"Returning existing FlowAgent instance: {agent_name}")
                return agent_instance

        builder_to_use = None

        if agent_name in row_agent_builder_sto:
            builder_to_use = row_agent_builder_sto[agent_name]
            self.print(f"Using cached builder for {agent_name}")

        elif agent_name in self.agent_data:
            self.print(f"Loading configuration for FlowAgent: {agent_name}")
            try:
                config = AgentConfig(**self.agent_data[agent_name])
                builder_to_use = FlowAgentBuilder(config=config)
            except Exception as e:
                self.print(
                    f"Error loading config for {agent_name}: {e}. Falling back to default."
                )

        if builder_to_use is None:
            self.print(f"get builder for FlowAgent: {agent_name}.")
            builder_to_use = self.get_agent_builder(agent_name)
            await self.register_agent(builder_to_use)

        builder_to_use._isaa_ref = self
        if model_override:
            builder_to_use.with_models(model_override, model_override)

        if builder_to_use.config.name != agent_name:
            builder_to_use.with_name(agent_name)

        self.print(
            f"Building FlowAgent: {agent_name} with models {builder_to_use.config.fast_llm_model} - {builder_to_use.config.complex_llm_model}"
        )

        agent_instance: FlowAgent = await builder_to_use.build()

        # agent_instance.

        self.config[instance_key] = agent_instance
        agent_instance._save_system_knowledge = lambda choice: self._store_system_knowledge(agent_name, choice)
        agent_instance._save_npx_skills = lambda choice: self._store_switch(agent_name, "npx_skills", choice)
        try:
            self._restore_packed_tools(agent_name, agent_instance)
            _task = asyncio.create_task(self._auto_pack(agent_name, agent_instance))
            self._pack_tasks = getattr(self, "_pack_tasks", set())
            self._pack_tasks.add(_task)
            _task.add_done_callback(self._pack_tasks.discard)
        except Exception as e:
            self.print(f"Agent pack handling for '{agent_name}' failed: {e}")
        if agent_name not in self.agent_data:
            self.agent_data[agent_name] = builder_to_use.config.model_dump()
        if agent_name not in self.config["agents-name-list"]:
            self.config["agents-name-list"].append(agent_name)

        self.print(f"Built and cached FlowAgent instance: {agent_name}")
        return agent_instance

    def set_system_knowledge(self, agent_name: str, enabled: bool | None) -> bool:
        """Switch for any agent, built or not (extras/system_knowledge). Returns what is in effect."""
        from toolboxv2.mods.isaa.extras.system_knowledge import effective, valid
        instance = self.config.get(f"agent-instance-{agent_name}")
        if instance is not None:
            return instance.set_system_knowledge(enabled)
        self._store_system_knowledge(agent_name, valid(enabled))
        return effective(agent_name, enabled)

    def _store_system_knowledge(self, agent_name: str, choice: bool | None) -> None:
        self._store_switch(agent_name, "system_knowledge", choice)

    def set_npx_skills(self, agent_name: str, enabled: bool | None) -> bool:
        """Switch for any agent, built or not (extras/npx_skills). Returns what is in effect."""
        from toolboxv2.mods.isaa.extras.npx_skills import effective, valid
        instance = self.config.get(f"agent-instance-{agent_name}")
        if instance is not None:
            return instance.set_npx_skills(enabled)
        self._store_switch(agent_name, "npx_skills", valid(enabled))
        return effective(agent_name, enabled)

    def _store_switch(self, agent_name: str, key: str, choice: bool | None) -> None:
        """Every place the next build reads from: waiting builder, configuration in memory, agent.json."""
        from toolboxv2.mods.isaa.extras.system_knowledge import store
        builder = row_agent_builder_sto.get(agent_name)
        if builder is not None:
            setattr(builder.config, key, choice)
        if agent_name in self.agent_data:
            self.agent_data[agent_name][key] = choice
        store(Path(f"{get_app().data_dir}/Agents/{agent_name}/agent.json"), choice, key)

    async def delete_agent(self, agent_name: str) -> bool:
        """
        Löscht einen Agenten vollständig aus dem System (RAM & Disk).

        Aktionen:
        1. Stoppt laufende Instanz (close).
        2. Entfernt aus internen Registern (Registry, Builder-Cache).
        3. LÖSCHT den Konfigurations-Ordner (data/Agents/{name}).
        4. LÖSCHT den Memory-Ordner (data/Memory/{name}).

        Args:
            agent_name: Name des zu löschenden Agenten

        Returns:
            bool: True wenn erfolgreich ausgeführt.
        """
        if not agent_name:
            return False

        self.print(f"🗑️ START: Deleting agent '{agent_name}' completely...")

        # Zugriff auf App-Verzeichnis
        app_data_dir = get_app().data_dir

        # --- SCHRITT 1: Laufende Instanz stoppen (Memory Leak Prevention) ---
        instance_key = f"agent-instance-{agent_name}"
        if instance_key in self.config:
            agent_instance = self.config.pop(instance_key)
            if hasattr(agent_instance, "close"):
                try:
                    await agent_instance.close()
                    self.print(f"   - Instance stopped.")
                except Exception as e:
                    self.print(f"   - Warning: Error closing agent instance: {e}")

        # --- SCHRITT 2: Interne Register bereinigen ---
        # Builder Config entfernen
        if agent_name in self.agent_data:
            del self.agent_data[agent_name]

        # Globalen Builder Cache bereinigen
        if agent_name in row_agent_builder_sto:
            del row_agent_builder_sto[agent_name]

        # Aus der Namensliste entfernen
        if "agents-name-list" in self.config:
            if agent_name in self.config["agents-name-list"]:
                try:
                    self.config["agents-name-list"].remove(agent_name)
                    self.print(f"   - Removed from registry list.")
                except ValueError:
                    pass

        # --- SCHRITT 3: Konfigurations-Dateien löschen ---
        # Pfad: .../data/Agents/{agent_name}/
        agent_config_path = Path(f"{app_data_dir}/Agents/{agent_name}")
        if agent_config_path.exists():
            try:
                import shutil
                shutil.rmtree(agent_config_path)
                self.print(f"   - Deleted config files at: {agent_config_path}")
            except Exception as e:
                self.print(f"   - CRITICAL: Could not delete config files: {e}")

        # --- SCHRITT 4: Memory / Gedächtnis löschen ---
        # A) Aus dem RAM-Objekt entfernen
        try:
            mem_instance = self.get_memory()
            if hasattr(mem_instance, "memories") and agent_name in mem_instance.memories:
                del mem_instance.memories[agent_name]
        except Exception as e:
            self.print(f"   - Warning accessing memory object: {e}")

        # B) Von der Festplatte löschen
        # Pfad: .../data/Memory/{agent_name}/
        agent_memory_path = Path(f"{app_data_dir}/Memory/{agent_name}")
        if agent_memory_path.exists():
            try:
                import shutil
                shutil.rmtree(agent_memory_path)
                self.print(f"   - Deleted memory files at: {agent_memory_path}")
            except Exception as e:
                self.print(f"   - CRITICAL: Could not delete memory files: {e}")
        else:
            self.print(f"   - No persistent memory found to delete.")

        self.print(f"✅ Agent '{agent_name}' successfully deleted.")
        return True

    @export(api=True, version=version, request_as_kwarg=True, mod_name="isaa")
    async def mini_task_completion(
        self,
        mini_task: str | None = None,
        user_task: str | None = None,
        mode: Any = None,
        max_tokens_override: int | None = None,
        task_from="system",
        stream: bool = False,
        message_history: list | None = None,
        agent_name="TaskCompletion",
        use_complex: bool = False,
        use_blitz: bool = False,
        request: RequestData | None = None,
        form_data: dict | None = None,
        data: dict | None = None,
        **kwargs,
    ):
        if request is not None or form_data is not None or data is not None:
            data_dict = (request.request.body if request else None) or form_data or data
            mini_task = mini_task or data_dict.get("mini_task")
            user_task = user_task or data_dict.get("user_task")
            print(data_dict)
            mode = None# mode or data_dict.get("mode")
            max_tokens_override = max_tokens_override or data_dict.get(
                "max_tokens_override"
            )
            task_from = data_dict.get("task_from") or task_from
            agent_name = data_dict.get("agent_name") or agent_name
            use_complex = use_complex or data_dict.get("use_complex")
            kwargs = kwargs or data_dict.get("kwargs")
            message_history = message_history or data_dict.get("message_history")
            if isinstance(message_history, str):
                message_history = json.loads(message_history)

        if mini_task is None:
            return None
        if agent_name is None:
            return None
        if mini_task == "test":
            return "test"

        self.print(f"Running mini task, volume {len(mini_task)}")

        agent = await self.get_agent(agent_name)

        effective_system_message = agent.amd.system_message
        if mode and hasattr(mode, "system_msg") and mode.system_msg:
            effective_system_message = mode.system_msg

        messages = []
        if effective_system_message:
            messages.append({"role": "system", "content": effective_system_message})
        if message_history:
            messages.extend(message_history)

        current_prompt = mini_task
        if user_task:
            messages.append({"role": task_from, "content": mini_task})
            current_prompt = user_task

        messages.append({"role": "user", "content": current_prompt})

        if use_complex:
            llm_params = {"model": agent.amd.complex_llm_model, "messages": messages}
        else:
            llm_params = {
                "model": (agent.amd.fast_llm_model if not use_blitz else os.getenv("BLITZMODEL", agent.amd.fast_llm_model))
                if agent.amd.use_fast_response
                else agent.amd.complex_llm_model,
                "messages": messages,
            }

        if max_tokens_override:
            llm_params["max_tokens"] = max_tokens_override
        else:
            llm_params["max_tokens"] = agent.amd.max_tokens

        if kwargs:
            llm_params.update(kwargs)

        llm_params["stream"] = stream
        response_content = await agent.a_run_llm_completion(**llm_params)
        return response_content

    async def mini_task_completion_format(
        self,
        mini_task,
        format_schema: type[BaseModel],
        max_tokens_override: int | None = None,
        agent_name="TaskCompletion",
        task_from="system",
        mode_overload: Any = None,
        user_task: str | None = None,
        auto_context=False,
        **kwargs,
    ):
        if mini_task is None:
            return None
        self.print(f"Running formatted mini task")#  {mini_task[15:]}... volume {len(mini_task)} {user_task[34:]}...")

        agent = await self.get_agent(agent_name)

        effective_system_message = None
        if (
            mode_overload
            and hasattr(mode_overload, "system_msg")
            and mode_overload.system_msg
        ):
            effective_system_message = mode_overload.system_msg

        message_context = []
        if effective_system_message:
            message_context.append(
                {"role": "system", "content": effective_system_message}
            )

        current_prompt = mini_task
        if user_task:
            message_context.append({"role": task_from, "content": mini_task})
            current_prompt = user_task
        try:
            result_dict = await agent.a_format_class(
                pydantic_model=format_schema,
                prompt=current_prompt,
                message_context=message_context,
                auto_context=auto_context,
            )
            if format_schema == bool:
                return (
                    result_dict.get("value", False)
                    if isinstance(result_dict, dict)
                    else False
                )
            return result_dict
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.print(f"Error in mini_task_completion_format: {e}")
            return None

    @export(api=True, version=version, name="version")
    async def get_version(self, *a, **k):
        return self.version

    @export(api=True, version=version, request_as_kwarg=True, mod_name="isaa")
    async def format_class(
        self,
        format_schema: type[BaseModel] | None = None,
        task: str | None = None,
        agent_name="TaskCompletion",
        auto_context=False,
        request: RequestData | None = None,
        form_data: dict | None = None,
        data: dict | None = None,
        **kwargs,
    ) -> dict[str, Any] | None:
        if request is not None or form_data is not None or data is not None:
            data_dict = (request.request.body if request else None) or form_data or data
            format_schema = format_schema or data_dict.get("format_schema")
            task = task or data_dict.get("task")
            agent_name = data_dict.get("agent_name") or agent_name
            auto_context = auto_context or data_dict.get("auto_context")
            kwargs = kwargs or data_dict.get("kwargs")

        if format_schema is None or not task:
            return None

        agent = None
        if isinstance(agent_name, str):
            agent = await self.get_agent(agent_name)
        elif isinstance(agent_name, FlowAgent):
            agent = agent_name
        else:
            raise TypeError("agent_name must be str or FlowAgent instance")

        res = await agent.a_format_class(format_schema, task, auto_context=auto_context)
        return res

    async def run_agent(
        self,
        name: str | FlowAgent,
        text: str,
        verbose: bool = False,
        session_id: str | None = "default",
        progress_callback: Callable[[Any], None | Awaitable[None]] | None = None,
        **kwargs,
    ):
        if text is None:
            return ""
        if name is None:
            return ""
        if text == "test":
            return ""

        agent_instance = None
        if isinstance(name, str):
            agent_instance = await self.get_agent(name)
        elif isinstance(name, FlowAgent):
            agent_instance = name
        else:
            return self.return_result().default_internal_error(
                f"Invalid agent identifier type: {type(name)}"
            )

        self.print(f"Running agent {agent_instance.amd.name} for task: {text[:100]}...")
        save_p = None
        if progress_callback:
            save_p = agent_instance.progress_callback
            agent_instance.progress_callback = progress_callback

        if verbose:
            agent_instance.verbose = True

        response = await agent_instance.a_run(
            query=text, session_id=session_id, user_id=None, stream_callback=None
        )

        if save_p:
            agent_instance.progress_callback = save_p

        return response

    async def mas_text_summaries(
        self, text, min_length=36000, ref=None, max_tokens_override=None
    ):
        len_text = len(text)
        if len_text < min_length:
            return text
        from toolboxv2 import Code
        key = Code().one_way_hash(text, "summaries", "isaa")
        value = self.mas_text_summaries_dict.get(key)
        if value is not None:
            return value

        from .extras.modes import SummarizationMode

        summary = await self.mini_task_completion(
            mini_task=f"Summarize this text, focusing on aspects related to '{ref if ref else 'key details'}'. The text is: {text}",
            mode=self.controller.rget(SummarizationMode),
            max_tokens_override=max_tokens_override,
            agent_name="self",
        )

        if summary is None or not isinstance(summary, str):
            summary = text[:min_length] + "... (summarization failed)"

        self.mas_text_summaries_dict.set(key, summary)
        return summary

    def get_memory(self, name: str | None = None) -> AISemanticMemory:
        logger_ = get_logger()
        if isinstance(self.agent_memory, str):
            logger_.info(Style.GREYBG("AISemanticMemory Initialized from path"))
            self.agent_memory = AISemanticMemory(base_path=self.agent_memory)

        cm = self.agent_memory
        if name is not None:
            mem_kb = cm.get(name)
            return mem_kb
        return cm

    async def save_all_memory_vis(self, dir_path=None):
        if dir_path is None:
            dir_path = f"{get_app().data_dir}/Memory/vis"
            Path(dir_path).mkdir(parents=True, exist_ok=True)

        self.load_to_mem_sync()
        for name, kb in self.get_memory().memories.items():
            self.print(
                f"Saving to {dir_path}/{name}.html with"
            )
            kb.vis(output_file=f"{dir_path}/{name}.html")
        return dir_path


# =============================================================================
# SHELL TOOL
# =============================================================================

import json
import os
import platform
import queue
import subprocess
import threading
import time
import uuid
from typing import Any, Dict, Optional

# =============================================================================
# GLOBALE SESSION-VERWALTUNG
# =============================================================================
_session_store: Dict[str, "ShellSession"] = {}

import contextvars

# Wer die Shell gerade benutzt. "scope" trennt die Sessions A/B/C (z. B. je Job: eigene Shells,
# keine Kollision mit dem Chat), "agent"/"session" sagen den Listenern, wohin die Meldung eines
# Hintergrund-Befehls gehoert. Gesetzt vom Aufrufer (z. B. icli2) rund um einen Agenten-Lauf;
# asyncio-Tasks und asyncio.to_thread uebernehmen den Wert automatisch.
# "launch" (optional) startet die Shell woanders, z. B. in einem Container (isaa bench v2). Alles ist optional,
# "{id}" in args und stop wird zur Kennung der Session:
#   args         Startbefehl einer sh-artigen Shell statt detect_shell()
#   cwd, env     Ordner und vollstaendige Umgebung des Startbefehls
#   script_dir   hier legt die Session ihre Skripte ab; script_path: derselbe Ordner, aus der Shell gesehen
#   stop         Befehl beim Beenden: raeumt auf, was der Prozessbaum hier nicht erreicht
SHELL_CONTEXT: "contextvars.ContextVar[dict]" = contextvars.ContextVar("tb_shell_context", default={})
_BG_LISTENERS: list = []      # fn(event: dict) - aus dem Beobachter-Thread aufgerufen
BG_KEEP = 20000               # Zeichen Ausgabe, die ein Hintergrund-Befehl hoechstens puffert
BG_TAIL_LINES = 40


def add_background_listener(fn) -> None:
    """fn(event) wird aufgerufen, sobald ein Hintergrund-Befehl (shell background=True) endet.
    event: agent, session, scope, session_id, command, exit_code, success, seconds, tail.
    Achtung: Aufruf aus einem Thread - asyncio-Code mit loop.call_soon_threadsafe weiterreichen."""
    if fn not in _BG_LISTENERS:
        _BG_LISTENERS.append(fn)


def remove_background_listener(fn) -> None:
    if fn in _BG_LISTENERS:
        _BG_LISTENERS.remove(fn)


def _store_key(label: str) -> str:
    scope = (SHELL_CONTEXT.get() or {}).get("scope") or ""
    return f"{scope}/{label}" if scope else label


def _shell_launch() -> Optional[dict]:
    return (SHELL_CONTEXT.get() or {}).get("launch")


def is_admin() -> bool:
    """Prüft, ob der aktuelle Prozess bereits Admin-Rechte hat."""
    try:
        if platform.system() == "Windows":
            import ctypes

            return ctypes.windll.shell32.IsUserAnAdmin() != 0
        else:
            return os.getuid() == 0
    except:
        return False


# =============================================================================
# SHELL SESSION KLASSE
# =============================================================================

try:
    import ctypes
    from ctypes import wintypes
    import os
    import signal
    import psutil
    import re

    HARNESS_PID = os.getpid()
    HARNESS_PPID = os.getppid()

    # --- Windows Job Object C-Structs (Keine externen pywin32-Deps nötig) ---
    if platform.system() == "Windows":
        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_uint64),
                        ("WriteOperationCount", ctypes.c_uint64),
                        ("OtherOperationCount", ctypes.c_uint64),
                        ("ReadTransferCount", ctypes.c_uint64),
                        ("WriteTransferCount", ctypes.c_uint64),
                        ("OtherTransferCount", ctypes.c_uint64)]


        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]


        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                        ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryLimit", ctypes.c_size_t),
                        ("PeakJobMemoryLimit", ctypes.c_size_t)]


        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        JobObjectExtendedLimitInformation = 9
except:
    pass



class ShellSession:
    launch: dict = {}

    def __init__(self, label: str = "A", launch: Optional[dict] = None):
        self.id = str(uuid.uuid4())
        self.launch = launch or {}
        self.system = platform.system()
        self.is_windows = self.system == "Windows"
        self.created_at = time.time()
        self.job_handle = None
        self.pgid = None
        self.label = label
        shell_exe, _ = detect_shell()

        # Environment mit UTF-8 Support
        env = dict(self.launch.get("env") or os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        # Crash-Recovery Marker
        env["__TB_SESSION_ID__"] = self.id
        env["__TB_SESSION_LABEL__"] = self.label

        # PowerShell/CMD ohne zusätzliche Parameter starten
        start_args = [shell_exe]

        if self.launch.get("args"):
            start_args = self._launch_command("args")
        elif "powershell" in shell_exe.lower() or "pwsh" in shell_exe.lower():
            # PowerShell: NoLogo, NoExit für persistente Session
            start_args.extend(
                [
                    "-NoLogo",
                    "-NoExit",
                    "-NoProfile",  # Schnellerer Start
                    "-ExecutionPolicy",
                    "Bypass",
                ]
            )

        self.process = subprocess.Popen(
            start_args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
            env=env,
            cwd=self.launch.get("cwd"),
            shell=False,
            # Windows-spezifisch: Verhindert Popup-Fenster
            start_new_session=(not self.is_windows),
            creationflags=subprocess.CREATE_NO_WINDOW if self.is_windows else 0,
        )

        # Windows: Prozess an Job-Object binden (KILL_ON_JOB_CLOSE)
        if self.is_windows:
            k32 = ctypes.windll.kernel32
            self.job_handle = k32.CreateJobObjectW(None, None)
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(
                self.job_handle,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info)
            )
            k32.AssignProcessToJobObject(self.job_handle, wintypes.HANDLE(int(self.process._handle)))
        else:
            self.pgid = os.getpgid(self.process.pid)

        self.out_queue = queue.Queue()
        self.err_queue = queue.Queue()
        self.active = True

        # Completion tracking: every command gets a unique end-marker that
        # carries its exit code. `_pending` holds the marker token of the
        # command that is still running (None = shell is idle).
        self._cmd_seq = 0
        self._pending: Optional[str] = None
        # Hintergrund-Befehl (shell background=True): ein Beobachter-Thread liest die Ausgabe
        # in diesen Puffer; Abfragen lesen nur den Puffer (nie parallel aus den Queues).
        self.bg: Optional[dict] = None
        self.bg_lock = threading.Lock()
        self._script_path: Optional[str] = None
        self.last_exit_code: Optional[int] = None
        self.marker_ok = False

        self._start_reader(self.process.stdout, self.out_queue)
        self._start_reader(self.process.stderr, self.err_queue)
        if self._shell_kind() == "powershell":
            # PowerShell prints its prompt AFTER a command finishes, so it
            # would leak into every result ("hiPS C:\\...>"). A constant,
            # unique token lets _strip_marker_noise drop that line safely
            # even when PSReadLine wraps it in ANSI colour codes.
            self.write("function global:prompt { '__TB_PS_PROMPT__' }")
        self._probe_marker()
        if self.is_windows and not self.marker_ok:
            # Fallback (no completion tracking): still swallow the startup
            # banner, the first prompt and the echo of the prompt line above,
            # so the first command's output stays clean.
            try:
                self.read_output(timeout=1.5)
            except Exception:
                pass

    def _launch_command(self, key: str) -> list:
        return [a.replace("{id}", self.id) for a in self.launch.get(key) or []]

    @property
    def _crlf(self) -> bool:
        """Windows line endings: only for the shell of this machine, not for one started elsewhere."""
        return self.is_windows and not self.launch.get("args")

    def _start_reader(self, pipe, q):
        """Startet async Reader für non-blocking I/O"""

        def reader():
            try:
                while True:
                    # Unbuffered pipe: read(n) returns as soon as ANY data is
                    # available (it does not wait for n bytes) — chunked reads
                    # instead of 1 byte per queue item.
                    chunk = pipe.read(65536)
                    if not chunk:
                        break
                    q.put(chunk)
            except Exception:
                pass

        threading.Thread(target=reader, daemon=True).start()

    def write(self, command: str, raw: bool = False):
        """
        Sendet Command 1:1 an Shell - KEINE Manipulation!

        raw=True: nothing is stripped (input for interactive programs may be
        an empty line, carry significant whitespace or end with a blank line).
        """
        if not self.process.stdin:
            return

        try:
            # raw: byte-exact + ONE line ending (a trailing newline of the
            # caller survives → blank line that closes a REPL block)
            cmd_str = command if raw else command.strip()
            line_ending = "\r\n" if self._crlf else "\n"

            self.process.stdin.write((cmd_str + line_ending).encode("utf-8"))
            self.process.stdin.flush()
        except (IOError, BrokenPipeError, ValueError):
            self.active = False

    # ------------------------------------------------------------------
    # Script execution + end-marker
    # ------------------------------------------------------------------

    def _shell_kind(self) -> str:
        if self.launch.get("args"):
            return "sh"
        low = detect_shell()[0].lower()
        if "powershell" in low or "pwsh" in low:
            return "powershell"
        if low.endswith("cmd.exe") or low.endswith("cmd"):
            return "cmd"
        return "sh"

    def _invoke_line(self, path: str, token: Optional[str]) -> str:
        """
        ONE stdin line that runs the script file in the CURRENT shell process
        (dot-sourcing / call → exports, cd and session state persist) and then
        prints `<token>:<exit code>`.

        The marker is part of the SAME line as the invocation: the shell has
        already consumed the whole line before the script starts, so an
        interactive program inside the script can never swallow the marker
        as its input.
        """
        kind = self._shell_kind()
        if self.launch.get("script_path"):
            path = f"{self.launch['script_path'].rstrip('/')}/{os.path.basename(path)}"
        if kind == "powershell":
            run = f". '{path}'"
            if not token:
                return run
            return (
                "$global:LASTEXITCODE=0;$__tb_ok=$false;"
                f"try{{{run};$__tb_ok=$?}}"
                "catch{$__tb_ok=$false;[Console]::Error.WriteLine(($_|Out-String))};"
                f"'{token}:'+$(if($LASTEXITCODE){{$LASTEXITCODE}}elseif($__tb_ok){{0}}else{{1}})"
            )
        if kind == "cmd":
            run = f'call "{path}"'
            if not token:
                return run
            # `call echo %^errorlevel%` = delayed expansion on an interactive line
            return f"{run} & call echo {token}:%^errorlevel%"
        run = f". '{path}'"
        if not token:
            return run
        return f"{run}; printf '\\n{token}:%s\\n' \"$?\""

    def _write_script(self, body: str) -> str:
        import tempfile
        suffix = {"powershell": ".ps1", "cmd": ".bat"}.get(self._shell_kind(), ".sh")
        path = self._script_path
        if not path or not path.endswith(suffix):
            fd, path = tempfile.mkstemp(prefix=f"tb_shell_{self.id[:8]}_", suffix=suffix,
                                        dir=self.launch.get("script_dir"))
            os.close(fd)
            self._script_path = path
        if body and not body.endswith("\n"):
            body += "\n"
        with open(path, "w", encoding="utf-8", newline="\r\n" if self._crlf else "\n") as f:
            f.write(body)
        return path

    def _next_token(self) -> str:
        self._cmd_seq += 1
        return f"__TB_DONE_{self.id[:8]}_{self._cmd_seq}__"

    def _probe_marker(self):
        """
        Runs an empty script through the exact same invoke line used for real
        commands and waits for its end-marker. Only if that round-trip works
        is completion tracking enabled for this session; otherwise the session
        falls back to pure idle detection (legacy behaviour). The startup
        banner / first prompt of the shell is discarded on the way.
        """
        try:
            token = self._next_token()
            self._pending = token
            self.write(self._invoke_line(self._write_script(""), token))
            out = self.read_output(timeout=8.0 if self.is_windows else 3.0)
            self.marker_ok = bool(out["done"])
        except Exception:
            self.marker_ok = False
        self._pending = None
        self.last_exit_code = None

    @property
    def busy(self) -> bool:
        """True while a command started via exec_script has not finished."""
        return self._pending is not None and self.process.poll() is None

    def exec_script(self, command: str):
        """
        Multiline-safe execution: the command body is written to a per-session
        script file and invoked with ONE line — nothing multiline ever passes
        through the shell's stdin, so heredocs / PowerShell blocks / indented
        scripts work identically on every platform.
        """
        path = self._write_script(command)
        token = self._next_token() if self.marker_ok else None
        self._pending = token
        self.last_exit_code = None
        self.write(self._invoke_line(path, token))

    def _strip_marker_noise(self, text: str) -> str:
        """Drops lines that only exist because of the marker plumbing (e.g. the
        invoke line echoed back by cmd.exe / PowerShell) plus PowerShell's
        prompt line: the session sets `function global:prompt { '' }`, which
        PowerShell 7 renders as a bare "PS>" - after EVERY command. Without
        stripping it every result would end with "hi\\nPS>"."""
        base = f"__TB_DONE_{self.id[:8]}_"
        script = f"tb_shell_{self.id[:8]}_"  # echoed dot-source of our script
        out = []
        for line in text.splitlines(keepends=True):
            if base in line or script in line:
                continue
            if "__TB_PS_PROMPT__" in line:
                # PS prints the prompt right after the command output on the
                # SAME line ("hi__TB_PS_PROMPT__") - cut the token, keep "hi".
                line = line.replace("__TB_PS_PROMPT__", "")
                if not line.strip("\r\n"):
                    continue
            out.append(line)
        return "".join(out)

    def read_output(self, timeout: float = 2.0, hard_timeout: float | None = None) -> Dict[str, Any]:
        """
        Liest Output mit Completion- und Idle-Erkennung.

        Return-Bedingungen (was zuerst eintritt):
        - End-Marker des laufenden Commands gesehen  → done=True, exit_code
        - timeout      = IDLE-Fenster: so lange kam KEIN neuer Output
        - hard_timeout = absolute Obergrenze (default: timeout * 3)
        - Shell-Prozess beendet

        Läuft der Command danach weiter, sammeln die Reader-Threads weiteren
        Output in den Queues — er wird beim NÄCHSTEN read_output derselben
        Session geliefert (late output capture).
        """
        stdout_acc = bytearray()
        stderr_acc = bytearray()

        start_time = time.time()
        last_data_time = start_time
        hard_cap = hard_timeout if hard_timeout is not None else timeout * 3

        token = self._pending
        marker_re = (
            re.compile(rb"(?:\r?\n)?" + re.escape(token.encode()) + rb":(-?\d+)[ \t]*\r?\n")
            if token else None
        )
        done = False
        exit_code = None
        scanned = 0

        def drain() -> bool:
            got = False
            for q, acc in ((self.out_queue, stdout_acc), (self.err_queue, stderr_acc)):
                while True:
                    try:
                        acc.extend(q.get_nowait())
                        got = True
                    except queue.Empty:
                        break
            return got

        while True:
            if drain():
                last_data_time = time.time()

            if marker_re is not None and len(stdout_acc) > scanned:
                # only re-scan the tail (marker may be split across chunks)
                m = marker_re.search(stdout_acc, max(0, scanned - len(token) - 32))
                if m:
                    done = True
                    exit_code = int(m.group(1))
                    del stdout_acc[m.start():m.end()]
                    # stderr is a separate pipe and may lag behind the marker
                    time.sleep(0.05)
                    drain()
                    break
                scanned = len(stdout_acc)

            if self.process.poll() is not None:
                # shell itself exited (e.g. `exit` inside the script) — give
                # the reader threads a moment to deliver the final bytes
                self.active = False
                time.sleep(0.1)
                drain()
                break

            now = time.time()
            # Early stop: keine neuen Daten mehr → nicht den Timeout absitzen
            if (now - last_data_time) > timeout:
                break
            # Absolutes Timeout — der Prozess läuft ggf. weiter, Output wird
            # von den Readern weiter gecaptured
            if (now - start_time) > hard_cap:
                break

            time.sleep(0.02)

        if done:
            self._pending = None
            self.last_exit_code = exit_code

        return {
            "stdout": self._strip_marker_noise(self._safe_decode(stdout_acc)),
            "stderr": self._strip_marker_noise(self._safe_decode(stderr_acc)),
            "is_alive": self.process.poll() is None,
            "done": done,
            "exit_code": exit_code,
        }

    def _safe_decode(self, data: bytearray) -> str:
        """Multi-Codec Decoding mit Fallbacks"""
        for encoding in ["utf-8", "cp1252", "latin-1"]:
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        return data.decode("latin-1", errors="replace")

    def terminate(self):
        """Beendet den gesamten Prozessbaum atomar (Sub-Kinder inklusive)."""
        self.active = False
        if stop := self._launch_command("stop"):
            try:
                subprocess.run(stop, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=20)
            except (OSError, subprocess.TimeoutExpired) as e:
                get_logger().warning(f"shell {self.label}: stop command failed: {e}")
        if self.is_windows and self.job_handle:
            # Terminiert alle Kind- und Enkelprozesse sofort via Kernel
            ctypes.windll.kernel32.TerminateJobObject(self.job_handle, 1)
            ctypes.windll.kernel32.CloseHandle(self.job_handle)
            self.job_handle = None
        elif self.pgid and not self.is_windows:
            try:
                os.killpg(self.pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        # Lokalen Shell-Prozess schließen
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=0.5)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass

        path = getattr(self, "_script_path", None)
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
            self._script_path = None


# =============================================================================
# TOOL FUNCTION - Verbesserte API
# =============================================================================


SHELL_SESSION_LABELS = ("A", "B", "C")
import re
# Regex-Guardrail: Blockiert typische Kill-Kommandos als UX-Leitsystem (Word-Boundaries)
import re
DANGEROUS_KILL_PATTERN = re.compile(
    r"\b(kill|pkill|killall|taskkill|tskill|spps)\b|Stop-Process|\bGet-Process\b.*\|\s*Stop-Process"
    r"|\.Kill\(\)|\bwmic\b.*\b(delete|terminate)\b",
    re.IGNORECASE
)

def _harness_lineage() -> set:
    """The harness process and EVERY ancestor of it (launcher exe, venv python
    redirector, uv/tb wrapper, terminal shell, ...). Killing any of them — or
    killing 'all children' of any of them — takes the harness down."""
    pids = {os.getpid(), os.getppid(), HARNESS_PID, HARNESS_PPID}
    try:
        pids.update(p.pid for p in psutil.Process(os.getpid()).parents())
    except (psutil.Error, OSError):
        pass
    return pids


def _get_protected_pids() -> set:
    """Gibt alle PIDs zurück, die unter keinen Umständen gekillt werden dürfen."""
    pids = _harness_lineage()
    for session in _session_store.values():
        if session.process and session.process.poll() is None:
            pids.add(session.process.pid)
    return pids


def _session_owner(proc: "psutil.Process") -> Optional[str]:
    """
    Label of the shell session a process was started from, else None.

    kill-process is scoped to those processes: (a) a descendant of a live
    session shell, or (b) a detached / orphaned process that still carries the
    session marker in its environment (set for every session shell and
    inherited by everything started in it).
    """
    for s_label, sess in _session_store.items():
        if not sess.process or sess.process.poll() is not None:
            continue
        try:
            if any(a.pid == sess.process.pid for a in proc.parents()):
                return s_label
        except (psutil.Error, OSError):
            continue
    try:
        env = proc.environ()
    except (psutil.Error, OSError):
        return None
    marker = env.get("__TB_SESSION_ID__")
    # a harness that itself runs inside a tb shell passes the marker on to
    # all of its own helper processes — those are not session processes
    if marker and marker != os.environ.get("__TB_SESSION_ID__"):
        return env.get("__TB_SESSION_LABEL__") or "?"
    return None


def _kill_session_process(target_pid: int) -> dict:
    """Kills ONE process + its subtree, if (and only if) that is safe."""
    protected = _get_protected_pids()
    if target_pid in protected:
        return {
            "pid": target_pid, "success": False, "error": "PROTECTED_PROCESS",
            "stderr": f"PID {target_pid} belongs to the Agent Harness, one of its parent "
                      f"processes or the active shell infrastructure and cannot be killed.",
        }
    try:
        target_proc = psutil.Process(target_pid)
        owner = _session_owner(target_proc)
        if owner is None:
            return {
                "pid": target_pid, "success": False, "error": "NOT_A_SESSION_PROCESS",
                "stderr": f"PID {target_pid} was not started from one of your shell sessions. "
                          f"kill-process only terminates processes shown by 'list-processes'.",
            }
        target_children = target_proc.children(recursive=True)
        # never tear down a subtree that contains the harness / a session shell
        hit = sorted(c.pid for c in target_children if c.pid in protected)
        if hit:
            return {
                "pid": target_pid, "success": False, "error": "PROTECTED_PROCESS",
                "stderr": f"PID {target_pid} is a parent of protected process(es) {hit} "
                          f"(Agent Harness / shell infrastructure) and cannot be killed.",
            }
        for sub in target_children:
            try:
                sub.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        target_proc.kill()
        return {
            "pid": target_pid, "success": True, "session": owner,
            "info": f"Process {target_pid} and all sub-children were terminated.",
        }
    except psutil.NoSuchProcess:
        return {"pid": target_pid, "success": False, "error": "PROCESS_NOT_FOUND",
                "stderr": f"PID {target_pid} does not exist."}
    except psutil.AccessDenied:
        return {"pid": target_pid, "success": False, "error": "ACCESS_DENIED",
                "stderr": f"Not permitted to kill PID {target_pid}."}


def _bg_start(session: "ShellSession", command: str) -> dict:
    """Befehl starten und einen Beobachter-Thread anhaengen, der bis zum Ende mitliest."""
    session.exec_script(command)
    bg = {"command": command, "started": time.time(), "out": "", "err": "", "done": False,
          "exit_code": None, "owner": dict(SHELL_CONTEXT.get() or {}), "label": session.label}
    session.bg = bg
    threading.Thread(target=_bg_watch, args=(session, bg), daemon=True,
                     name=f"tb-shell-bg-{session.label}").start()
    return bg


def _bg_watch(session: "ShellSession", bg: dict) -> None:
    while True:
        try:
            out = session.read_output(timeout=1.0, hard_timeout=2.0)
        except Exception as e:                           # Session wurde beendet o. ae.
            out = {"stdout": "", "stderr": f"\n[watcher: {type(e).__name__}: {e}]", "done": False,
                   "exit_code": None, "is_alive": False}
        with session.bg_lock:
            bg["out"] = (bg["out"] + out["stdout"])[-BG_KEEP:]
            bg["err"] = (bg["err"] + out["stderr"])[-BG_KEEP:]
            if out["done"] or not out["is_alive"]:
                bg["done"] = True
                bg["exit_code"] = out["exit_code"] if out["done"] else session.process.returncode
                bg["ended"] = time.time()
                break
    event = _bg_event(session, bg)
    for fn in list(_BG_LISTENERS):
        try:
            fn(event)
        except Exception:                                # ein Listener darf den Beobachter nie stoppen
            pass


def _bg_event(session: "ShellSession", bg: dict) -> dict:
    out = session._strip_marker_noise(bg["out"]).strip()
    err = session._strip_marker_noise(bg["err"]).strip()
    lines = (out + ("\n[stderr]\n" + err if err else "")).splitlines()[-BG_TAIL_LINES:]
    owner = bg["owner"]
    return {"agent": owner.get("agent", ""), "session": owner.get("session", ""),
            "scope": owner.get("scope", ""), "session_id": bg["label"],
            "command": bg["command"].strip()[:300], "exit_code": bg["exit_code"],
            "success": bg["exit_code"] == 0, "seconds": round(bg.get("ended", time.time()) - bg["started"], 1),
            "tail": "\n".join(lines)[-3000:]}


def _bg_poll(session: "ShellSession", info: str = "") -> str:
    """Zwischenstand bzw. Ergebnis eines Hintergrund-Befehls aus dem Puffer."""
    with session.bg_lock:
        bg = session.bg
        out = session._strip_marker_noise(bg["out"]).strip()
        err = session._strip_marker_noise(bg["err"]).strip()
        done = bg["done"]
        result = {"success": bg["exit_code"] == 0 if done else True, "session_id": session.label,
                  "stdout": out[-4000:], "stderr": err[-2000:], "status": "finished" if done else "running",
                  "background": True, "elapsed_s": round(time.time() - bg["started"], 1),
                  "info": info or "Background command", "system": session.system}
        if done:
            result["exit_code"] = bg["exit_code"]
            session.bg = None                            # abgeholt: die Session ist wieder frei
        else:
            result["note"] = ("Still running in the background. You will be notified automatically "
                              "when it ends (if the host supports it) - no need to poll. Continue with "
                              "other work, or end your turn and say that you are waiting for it.")
    return _shell_json(result)


def shell_description(shell: str = "") -> str:
    """What the model reads about the `shell` tool. shell: its name if it is not the one of this machine."""
    return (f"Run shell commands in {shell or detect_shell()} — up to 3 persistent "
     f"labelled sessions session_id='A'|'B'|'C'. Multiline commands/"
     f"heredocs fully supported (script-file execution). Returns as "
     f"soon as the command finishes (status='finished' + exit_code) "
     f"or EARLY once output is idle for idle_timeout s "
     f"(status='running'); the command keeps running and further "
     f"output is captured — fetch it by calling with session_id "
     f"only (no command). While a program is running in a session, "
     f"command/user_input are sent to its stdin (multi-turn CLI "
     f"tools); use another session label for parallel commands. "
     f"new_session=True resets a session. Raising timeout is "
     f"unnecessary. Long runners (test suites, builds): pass "
     f"background=True - returns at once, you are notified with "
     f"exit_code + last lines when it ends; do not poll in a loop.")


def _shell_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _shell_float(value: Any, default: float) -> float:
    """LLM callers regularly pass None / strings for numeric args."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def shell_tool_function(
    reason: str = "",
    command: Optional[str] = None,
    session_id: Optional[str] = "A",
    user_input: Optional[str] = None,
    new_session: bool = False,
    timeout: float = 60.0,
    idle_timeout: float = 2.0,
    background: bool = False,
) -> str:
    r"""
    Host shell — up to 3 persistent labelled sessions 'A' | 'B' | 'C'.

    Features:
    - Multiline commands & heredocs fully supported (the command runs from a
      script file — nothing multiline passes through the shell's stdin)
    - Returns IMMEDIATELY when the command finishes: status='finished' plus
      its real `exit_code` (`success` is true only for exit_code 0)
    - Early stop for long runners: if the command is still running and
      produced no output for idle_timeout s, the call returns with
      status='running'; raising `timeout` is pointless
    - Resume / late output capture: a running command keeps being captured.
      Call again with session_id ONLY (no command) to fetch the new output;
      the poll reports status='finished' + exit_code once it is done
    - Multi-turn CLI tools (REPLs, installers, ssh, ...): while a program is
      still running in a session, everything you send — `user_input` OR
      `command` — goes straight to THAT program's stdin, turn by turn. To run
      an independent shell command meanwhile use another session label; to
      abort the program use 'reset-session'
    - Kernel-level tree containment: each session runs in an isolated process
      group / job object ensuring child processes are cleanly manageable
    - Pipes, operators, backslash paths, $env vars, interactive input
    - Long runners (test suites, builds, downloads): pass background=True. The
      call returns at once; the command keeps running in that session and you
      are NOTIFIED with exit_code and the last output lines when it ends — do
      not poll in a loop. shell(session_id=...) still shows the progress.

    Result `status`:
    - 'finished'          command completed → see exit_code
    - 'running'           still running → poll with session_id only
    - 'waiting_for_input' still running, looks like a prompt → send user_input
    - 'idle'              poll, but nothing is running in that session
    - 'unknown'           completion tracking unavailable for this shell

    Special Meta-Commands (pass as `command`):
    - 'list-sessions': View status of all active sessions ('A', 'B', 'C').
    - 'cleanup-sessions': Terminate and wipe all sessions.
    - 'reset-session [LABEL]': Hard-kills a hanging session and all its child
      processes immediately, respawning a clean shell in-place on that label
      (e.g., 'reset-session' for current session, or 'reset-session A').
    - 'list-processes': Lists all active subprocesses spawned across your
      sessions (returns PID, name, cmdline, status).
    - 'kill-process <PID> [<PID> ...]': Safely terminates one or more processes
      and their entire subtrees (e.g., 'kill-process 1234' or
      'kill-process 1234 5678'). Only processes started from your shell
      sessions (see 'list-processes') can be killed; the Agent Harness and
      its parent processes are always refused.

    PROCESS TERMINATION RULES:
    - DO NOT execute raw OS kill commands (`pkill`, `kill`, `taskkill`, `killall`,
      `Stop-Process`) in shell scripts — they are strictly blocked to protect
      the Agent Harness from accidental self-termination.
    - To stop a background task/server: Call 'list-processes' -> 'kill-process <PID>'.
    - If a session is completely hung or unresponsive: Call 'reset-session'.

    Args:
        reason: Reason for the action
        command: Shell command (may be multiline) or a Special Meta-Command.
                 None = poll the session for new output.
        session_id: 'A' | 'B' | 'C' (max 3 sessions, default 'A')
        user_input: Send raw input to a running/interactive process
        new_session: Reset this label's session before executing
        background: start `command` and return immediately; a notification with
                    exit_code + last lines follows when it ends (long runners)
        timeout: absolute cap in seconds (default 60, max 600)
        idle_timeout: return after this many seconds without new output

    Returns:
        JSON string with execution result
    """

    # `command` is None in poll / user_input mode — never call str methods on
    # the raw argument.
    command = command if isinstance(command, str) else None
    meta = (command or "").strip()
    has_command = bool(meta)
    if user_input is not None and not isinstance(user_input, str):
        user_input = str(user_input)
    label = str(session_id or "A").strip().upper() or "A"
    timeout = _shell_float(timeout, 60.0)
    idle_timeout = _shell_float(idle_timeout, 2.0)

    def bad_label(value: Any) -> str:
        return _shell_json({
            "success": False,
            "stderr": f"unknown shell session '{value}' — max "
                      f"{len(SHELL_SESSION_LABELS)} sessions, labels "
                      f"{list(SHELL_SESSION_LABELS)}",
        })

    # -------------------------------------------------------------------------
    # 1. META-COMMANDS
    # -------------------------------------------------------------------------
    if meta == "list-sessions":
        return list_sessions()
    if meta == "cleanup-sessions":
        return cleanup_sessions()

    # In-Place Reset der Session (z.B. "reset-session" oder "reset-session A")
    if meta.split()[:1] == ["reset-session"]:
        parts = meta.split()
        target_label = parts[1].upper() if len(parts) > 1 else label
        if target_label not in SHELL_SESSION_LABELS:
            return bad_label(target_label)
        old_session = _session_store.pop(_store_key(target_label), None)
        if old_session:
            old_session.terminate()

        # Instant-Respawn auf demselben Label
        new_sess = ShellSession(label=target_label, launch=_shell_launch())
        _session_store[_store_key(target_label)] = new_sess
        return _shell_json({
            "success": True,
            "session_id": target_label,
            "info": f"Session '{target_label}' and all spawned subprocesses were forcibly terminated. A fresh shell is ready.",
            "status": "ready"
        })

    # Prozesse auflisten, die von den Sessions gestartet wurden
    if meta == "list-processes":
        protected = _get_protected_pids()
        processes = []
        for s_label, sess in _session_store.items():
            if not sess.process or sess.process.poll() is not None:
                continue
            try:
                parent = psutil.Process(sess.process.pid)
                for child in parent.children(recursive=True):
                    if child.pid in protected:
                        continue
                    try:
                        processes.append({
                            "session": s_label,
                            "pid": child.pid,
                            "name": child.name(),
                            "cmdline": " ".join(child.cmdline()),
                            "create_time": child.create_time(),
                            "status": child.status()
                        })
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        return _shell_json({"success": True, "processes": processes})

    # Gezielter und sicherer Kill — ein oder mehrere PIDs:
    #   kill-process 12 34 | kill-process 12, 34 | kill-process 12; kill-process 34
    if meta.split()[:1] == ["kill-process"]:
        tokens = [t for t in re.split(r"[\s,;]+", meta) if t and t != "kill-process"]
        if not tokens or not all(t.isdigit() for t in tokens):
            return _shell_json({
                "success": False,
                "error": "Usage: kill-process <PID> [<PID> ...]",
                "stderr": "kill-process is a meta-command: it takes only PIDs "
                          "(e.g. 'kill-process 1234 5678') and cannot be combined "
                          "with shell commands. Nothing was killed.",
            })
        results = [_kill_session_process(int(t)) for t in dict.fromkeys(tokens)]
        if len(results) == 1:
            single = dict(results[0])
            single.pop("pid", None)
            return json.dumps(single, ensure_ascii=False)
        return _shell_json({
            "success": all(r["success"] for r in results),
            "killed": [r["pid"] for r in results if r["success"]],
            "results": results,
        })

    # -------------------------------------------------------------------------
    # 2. UX-GUARDRAIL (Blockiert rohe Kill-Befehle im Skript)
    # -------------------------------------------------------------------------
    if has_command and user_input is None and DANGEROUS_KILL_PATTERN.search(command):
        return _shell_json({
            "success": False,
            "error": "RAW_KILL_FORBIDDEN",
            "stderr": (
                "Direct process killing via shell commands is blocked to protect the Agent Harness. "
                "Use with in the shell as command : 'list-processes' to view running tasks, 'kill-process <PID>' to terminate a specific process, "
                "or 'reset-session' if the session is completely hanging."
            )
        })

    # -------------------------------------------------------------------------
    # 3. REGULÄRE AUSFÜHRUNG
    # -------------------------------------------------------------------------
    if label not in SHELL_SESSION_LABELS:
        return bad_label(session_id)

    # Session Management (persistent per label; new_session=True = reset)
    msg_info = "Resumed session"
    key = _store_key(label)
    session = _session_store.get(key)
    if session is not None and (new_session or not session.active
                                or session.process.poll() is not None):
        session.terminate()
        _session_store.pop(key, None)
        session = None
        msg_info = "Session reset"
    if session is None:
        if msg_info != "Session reset":
            msg_info = "New session started"
        session = ShellSession(label=label, launch=_shell_launch())
        _session_store[key] = session

    if session.bg is not None:
        if not session.bg["done"] and (has_command or user_input is not None):
            # laufender Hintergrund-Befehl: Text geht an SEIN stdin (wie bei jedem laufenden Programm)
            session.write(user_input if user_input is not None else command, raw=True)
            time.sleep(0.3)
            return _bg_poll(session, "Sent to stdin of the running background command.")
        if not (session.bg["done"] and (has_command or user_input is not None)):
            return _bg_poll(session)
        session.bg = None                                # fertig + neuer Befehl: normal weiter

    hard_cap = min(max(timeout, 1.0), 600.0)
    idle = max(idle_timeout, 0.2)
    late_output = None
    sent_as_input = False

    # Command/Input Execution
    if user_input is not None:
        # raw line for interactive prompts (an empty string = just Enter)
        session.write(user_input, raw=True)
        output = session.read_output(timeout=idle, hard_timeout=hard_cap)
    elif has_command:
        # Whatever is still queued belongs to an EARLIER command — collect it
        # first so it is neither lost nor attributed to the new command.
        # (non-blocking when idle; short grace period if a command is pending
        # so one that is just finishing is not reported as busy)
        pre = session.read_output(timeout=0.3 if session.busy else 0.0, hard_timeout=1.0)
        if session.busy:
            # A program is still running in this session (REPL, installer,
            # ssh, any multi-turn CLI): the text is meant for IT, so it goes
            # to its stdin 1:1 — same as user_input. Nothing is lost: output
            # that was already queued is returned in front of the new output.
            session.write(command, raw=True)
            sent_as_input = True
            output = session.read_output(timeout=idle, hard_timeout=hard_cap)
            output["stdout"] = pre["stdout"] + output["stdout"]
            output["stderr"] = pre["stderr"] + output["stderr"]
        else:
            if pre["stdout"].strip() or pre["stderr"].strip() or pre["done"]:
                late_output = {"stdout": pre["stdout"].strip(), "stderr": pre["stderr"].strip()}
                if pre["done"]:
                    late_output["exit_code"] = pre["exit_code"]
            if background:
                if not session.marker_ok:
                    return _shell_json({
                        "success": False, "session_id": label, "error": "BACKGROUND_UNAVAILABLE",
                        "stderr": "This shell has no completion tracking, so background=True cannot "
                                  "report the end. Run it normally and poll with shell(session_id=...)."})
                _bg_start(session, command)
                started = {
                    "success": True, "session_id": label, "status": "running", "background": True,
                    "info": msg_info, "system": session.system,
                    "note": ("Started in the background. You will be notified with exit_code and the "
                             "last output lines when it ends - do not poll in a loop. Meanwhile use "
                             "another session label for other commands, or end your turn and say "
                             "that you are waiting for it."),
                }
                if late_output:
                    started["late_output_of_previous_command"] = late_output
                return _shell_json(started)
            session.exec_script(command)       # multiline-safe via script file
            output = session.read_output(timeout=idle, hard_timeout=hard_cap)
    elif session.busy:
        # Poll / resume of a running command: wait like a normal call —
        # returns at once when it completes or after `idle` s of silence.
        output = session.read_output(timeout=idle, hard_timeout=hard_cap)
    else:
        # Nothing running — just drain what is there.
        output = session.read_output(timeout=0.3, hard_timeout=1.5)

    stdout_str = output["stdout"]
    exit_code = output["exit_code"]
    shell_alive = output["is_alive"]

    # Status Detection
    if output["done"]:
        status = "finished"
    elif not shell_alive:
        # the shell process itself is gone (`exit` in the script, crash, kill)
        status = "finished"
        exit_code = session.process.returncode
        session.terminate()
        _session_store.pop(key, None)
    elif session.busy:
        status = "running"
        if stdout_str and not stdout_str.endswith(("\n", "\r")):
            status = "waiting_for_input"
    elif not session.marker_ok and (has_command or user_input is not None):
        status = "unknown"
    else:
        status = "idle"

    # Result Assembly
    result = {
        "success": exit_code == 0 if exit_code is not None else True,
        "session_id": label,
        "stdout": stdout_str.strip(),
        "stderr": output["stderr"].strip(),
        "status": status,
        "info": msg_info,
        "system": session.system,
    }
    if exit_code is not None:
        result["exit_code"] = exit_code
    if late_output:
        result["late_output_of_previous_command"] = late_output
    if sent_as_input:
        result["info"] = (
            "A program was still running in this session — `command` was sent "
            "to its stdin as input (not started as a new shell command)."
        )
    if status in ("running", "waiting_for_input"):
        result["note"] = (
            f"Command is still running — further output is being captured. Fetch it "
            f"with shell(session_id='{label}') (no command); that call also reports "
            f"the exit_code once it finished. Raising timeout is unnecessary: the "
            f"call returns as soon as the command ends or output is idle for "
            f"{idle:.1f}s."
        )
    elif status == "finished" and not shell_alive:
        result["note"] = (
            f"The shell process of session '{label}' exited (exit/crash). Session "
            f"state (cwd, env) is lost — the next call starts a fresh shell."
        )
    elif status == "unknown":
        result["note"] = (
            "Completion tracking is unavailable for this shell: the command may "
            f"still be running. Poll with shell(session_id='{label}') (no command)."
        )
    elif status == "idle":
        result["note"] = "No command is running in this session."

    return _shell_json(result)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def list_sessions() -> str:
    """Liste alle aktiven Sessions"""
    sessions = [
        {
            "session_id": sid,
            "system": session.system,
            "active": session.active,
            "busy": session.busy,
            "last_exit_code": session.last_exit_code,
            "pid": session.process.pid if session.process else None,
        }
        for sid, session in _session_store.items()
    ]
    return json.dumps({"sessions": sessions}, indent=2)


def cleanup_sessions() -> str:
    """Beende alle Sessions"""
    count = len(_session_store)
    for session in _session_store.values():
        session.terminate()
    _session_store.clear()
    return json.dumps({"cleaned": count})


# =============================================================================
# TOOL FUNCTION (Interface)
# =============================================================================

# =============================================================================
# EXPORTS
# =============================================================================


@export(mod_name="isaa", name="listAllAgents", api=True, request_as_kwarg=True)
async def list_all_agents(self, request: RequestData | None = None):
    res = self.config.get("agents-name-list", [])
    if not res:
        await self.load_all_agents()
        res = self.config.get("agents-name-list", [])
    return res


# =============================================================================
# JOB MANAGEMENT + CLI/VIEWER LAUNCH  ─  ToolBox-facing API
# =============================================================================

import os
import subprocess
import sys
import threading
from pathlib import Path
import json as _json


# ── helper: live state enrichment ────────────────────────────────────────────

def _enrich_with_live(job_dict: dict, live_entry) -> dict:
    """Merge a JobLiveEntry into a job dict for API output."""
    if live_entry is None:
        return job_dict
    job_dict["is_running"]    = live_entry.status == "running"
    job_dict["iteration"]     = live_entry.iteration if live_entry.status == "running" else None
    job_dict["context_pct"]   = round(live_entry.context_pct(), 1) if live_entry.status == "running" else None
    job_dict["last_thought"]  = live_entry.last_thought[-400:] if live_entry.last_thought else None
    job_dict["tool_calls"]    = live_entry.tool_calls[-6:] if live_entry.tool_calls else []
    return job_dict


def _next_fire_label(job) -> str | None:
    """Human-readable 'next fire' string for a JobDefinition."""
    from datetime import datetime, timezone
    tt  = job.trigger.trigger_type
    now = datetime.now(timezone.utc)

    if tt == "on_time" and job.trigger.at_datetime:
        try:
            target = datetime.fromisoformat(job.trigger.at_datetime)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            secs = int((target - now).total_seconds())
            if secs <= 0:
                return "overdue"
            return f"in {secs // 60}m" if secs < 3600 else f"in {secs // 3600}h"
        except Exception:
            return None

    if tt == "on_interval" and job.trigger.interval_seconds:
        if job.last_run_at:
            try:
                last = datetime.fromisoformat(job.last_run_at)
                if last.tzinfo is None:
                    last = last.replace(tzinfo=timezone.utc)
                rem = job.trigger.interval_seconds - int((now - last).total_seconds())
                return "now" if rem <= 0 else f"in {rem}s"
            except Exception:
                pass
        return f"every {job.trigger.interval_seconds}s"

    if tt == "on_cron" and job.trigger.cron_expression:
        return job.trigger.cron_expression

    return tt.replace("on_", "")


# ── 1. List all jobs ──────────────────────────────────────────────────────────

@export(mod_name="isaa", name="jobList", api=True, request_as_kwarg=True)
async def job_list(self, request: RequestData | None = None) -> list[dict]:
    """Return all jobs enriched with live state."""
    from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateReader

    live_file = self.job_scheduler.jobs_file.with_suffix(".live.json")
    reader    = JobLiveStateReader(live_file)
    live      = reader.read()

    result = []
    for job in self.job_scheduler.list_jobs():
        d = job.to_dict()
        d["next_fire"]  = _next_fire_label(job)
        d["is_running"] = job.job_id in self.job_scheduler._firing
        d = _enrich_with_live(d, live.get(job.job_id))
        result.append(d)

    return result


# ── 2. Add a job ─────────────────────────────────────────────────────────────

@export(mod_name="isaa", name="jobAdd", api=True, request_as_kwarg=True)
async def job_add(
    self,
    name: str | None = None,
    agent_name: str | None = None,
    query: str | None = None,
    trigger_type: str = "on_interval",
    interval_seconds: int | None = None,
    at_datetime: str | None = None,
    cron_expression: str | None = None,
    session_id: str = "default",
    timeout_seconds: int = 300,
    request: RequestData | None = None,
) -> dict:
    """Create and register a new persistent job."""
    # Accept body from HTTP POST as well
    if request is not None:
        body = request.request.body or {}
        name             = name             or body.get("name")
        agent_name       = agent_name       or body.get("agent_name")
        query            = query            or body.get("query")
        trigger_type     = body.get("trigger_type", trigger_type)
        interval_seconds = interval_seconds or body.get("interval_seconds")
        at_datetime      = at_datetime      or body.get("at_datetime")
        cron_expression  = cron_expression  or body.get("cron_expression")
        session_id       = body.get("session_id", session_id)
        timeout_seconds  = body.get("timeout_seconds", timeout_seconds)

    if not name or not agent_name or not query:
        return {"ok": False, "message": "name, agent_name and query are required", "job_id": None}

    trigger = TriggerConfig(
        trigger_type=trigger_type,
        interval_seconds=interval_seconds,
        at_datetime=at_datetime,
        cron_expression=cron_expression,
    )
    job = JobDefinition(
        job_id=JobDefinition.generate_id(),
        name=name,
        agent_name=agent_name,
        query=query,
        trigger=trigger,
        session_id=session_id,
        timeout_seconds=timeout_seconds,
    )
    job_id = self.job_scheduler.add_job(job)

    # Auto-install OS autowake when first persistent job is created
    if self.job_scheduler.has_persistent_jobs():
        try:
            from toolboxv2.mods.isaa.extras.jobs.os_scheduler import (
                autowake_status, install_autowake,
            )
            if "Not installed" in autowake_status():
                install_autowake(self.job_scheduler.jobs_file)
        except Exception:
            pass

    return {"ok": True, "message": f"Job '{name}' created", "job_id": job_id}


# ── 3. Remove a job ───────────────────────────────────────────────────────────

@export(mod_name="isaa", name="jobRemove", api=True, request_as_kwarg=True)
async def job_remove(
    self,
    job_id: str | None = None,
    request: RequestData | None = None,
) -> dict:
    if request and not job_id:
        job_id = (request.request.body or {}).get("job_id")
    if not job_id:
        return {"ok": False, "message": "job_id required", "job_id": None}

    ok = self.job_scheduler.remove_job(job_id)
    return {
        "ok": ok,
        "message": "removed" if ok else "job not found",
        "job_id": job_id,
    }


# ── 4. Pause / Resume ─────────────────────────────────────────────────────────

@export(mod_name="isaa", name="jobPause", api=True, request_as_kwarg=True)
async def job_pause(
    self,
    job_id: str | None = None,
    request: RequestData | None = None,
) -> dict:
    if request and not job_id:
        job_id = (request.request.body or {}).get("job_id")
    if not job_id:
        return {"ok": False, "message": "job_id required", "job_id": None}
    ok = self.job_scheduler.pause_job(job_id)
    return {"ok": ok, "message": "paused" if ok else "not found / already paused", "job_id": job_id}


@export(mod_name="isaa", name="jobResume", api=True, request_as_kwarg=True)
async def job_resume(
    self,
    job_id: str | None = None,
    request: RequestData | None = None,
) -> dict:
    if request and not job_id:
        job_id = (request.request.body or {}).get("job_id")
    if not job_id:
        return {"ok": False, "message": "job_id required", "job_id": None}
    ok = self.job_scheduler.resume_job(job_id)
    return {"ok": ok, "message": "resumed" if ok else "not found / not paused", "job_id": job_id}


# ── 5. Manual fire ────────────────────────────────────────────────────────────

@export(mod_name="isaa", name="jobFire", api=True, request_as_kwarg=True)
async def job_fire(
    self,
    job_id: str | None = None,
    request: RequestData | None = None,
) -> dict:
    if request and not job_id:
        job_id = (request.request.body or {}).get("job_id")
    if not job_id:
        return {"ok": False, "message": "job_id required", "job_id": None}

    job = self.job_scheduler.get_job(job_id)
    if not job:
        return {"ok": False, "message": "job not found", "job_id": job_id}

    asyncio.ensure_future(self.job_scheduler._fire_job(job))
    return {"ok": True, "message": f"Job '{job.name}' fired", "job_id": job_id}


# ── 6. Job detail (full live snapshot) ───────────────────────────────────────

@export(mod_name="isaa", name="jobDetail", api=True, request_as_kwarg=True)
async def job_detail(
    self,
    job_id: str | None = None,
    request: RequestData | None = None,
) -> dict:
    if request and not job_id:
        job_id = (request.request.query or {}).get("job_id") or (request.request.body or {}).get("job_id")
    if not job_id:
        return {"ok": False, "message": "job_id required"}

    job = self.job_scheduler.get_job(job_id)
    if not job:
        return {"ok": False, "message": "job not found"}

    from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateReader
    live_file = self.job_scheduler.jobs_file.with_suffix(".live.json")
    live = JobLiveStateReader(live_file).read()

    d = job.to_dict()
    d["next_fire"]  = _next_fire_label(job)
    d["is_running"] = job.job_id in self.job_scheduler._firing
    d = _enrich_with_live(d, live.get(job_id))
    d["ok"] = True
    return d


# ── 7. OS autowake control ────────────────────────────────────────────────────

@export(mod_name="isaa", name="jobAutowake", api=True, request_as_kwarg=True)
async def job_autowake(
    self,
    action: str = "status",             # install | remove | status
    request: RequestData | None = None,
) -> dict:
    if request:
        action = (request.request.body or {}).get("action", action)
    try:
        from toolboxv2.mods.isaa.extras.jobs.os_scheduler import (
            install_autowake, remove_autowake, autowake_status,
        )
    except ImportError:
        return {"ok": False, "message": "os_scheduler not available"}

    if action == "install":
        msg = install_autowake(self.job_scheduler.jobs_file)
    elif action == "remove":
        msg = remove_autowake()
    else:
        msg = autowake_status()

    return {"ok": True, "action": action, "message": msg}


# ── 8. Launch ISAA CLI in a new terminal window ───────────────────────────────

@export(mod_name="isaa", name="launchCLI", api=True, request_as_kwarg=True)
async def launch_cli(
    self,
    terminal: str = "auto",             # auto | wt | xterm | gnome-terminal | tmux | screen
    extra_args: list[str] | None = None,
    request: RequestData | None = None,
) -> dict:
    """
    Start the ISAA interactive CLI (icli.py) in a new OS terminal window.
    Works on Windows (wt / cmd), Linux (xterm / gnome-terminal), macOS (osascript).
    """
    if request:
        body     = request.request.body or {}
        terminal = body.get("terminal", terminal)
        extra_args = body.get("extra_args", extra_args)

    py   = sys.executable
    cmd  = [py, "-m", "toolboxv2.flows.icli"] + (extra_args or [])
    cmd_str = " ".join(f'"{c}"' if " " in c else c for c in cmd)

    launched = False
    error    = ""
    used     = ""

    def _try(args):
        subprocess.Popen(args, creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0)

    system = sys.platform

    try:
        if terminal == "auto":
            if system == "win32":
                # Prefer Windows Terminal, fallback to cmd
                try:
                    _try(["wt", "--", *cmd])
                    used = "wt"
                except FileNotFoundError:
                    _try(["cmd", "/c", "start", "cmd", "/k", cmd_str])
                    used = "cmd"
            elif system == "darwin":
                script = f'tell application "Terminal" to do script "{cmd_str}"'
                subprocess.Popen(["osascript", "-e", script])
                used = "Terminal.app"
            else:
                # Linux: try common terminals in order
                for term in ["gnome-terminal", "xterm", "konsole", "xfce4-terminal"]:
                    try:
                        if term == "gnome-terminal":
                            _try([term, "--", *cmd])
                        else:
                            _try([term, "-e", cmd_str])
                        used = term
                        break
                    except FileNotFoundError:
                        continue
                else:
                    # Fallback: tmux new-window or screen
                    try:
                        _try(["tmux", "new-window", cmd_str])
                        used = "tmux"
                    except FileNotFoundError:
                        _try(["screen", "-dm", *cmd])
                        used = "screen"
        else:
            # Explicit terminal requested
            if terminal == "wt":
                _try(["wt", "--", *cmd])
            elif terminal == "tmux":
                _try(["tmux", "new-window", cmd_str])
            elif terminal == "screen":
                _try(["screen", "-dm", *cmd])
            else:
                _try([terminal, "-e", cmd_str])
            used = terminal

        launched = True
    except Exception as e:
        error = str(e)

    return {
        "ok": launched,
        "terminal": used,
        "command": cmd_str,
        "message": f"CLI launched in '{used}'" if launched else f"Launch failed: {error}",
    }


# ── 9. Launch Job Viewer (web + optional terminal TUI) ───────────────────────

@export(mod_name="isaa", name="launchViewer", api=True, request_as_kwarg=True)
async def launch_viewer(
    self,
    mode: str = "both",                  # web | terminal | both
    port: int = 7799,
    refresh: float = 1.0,
    request: RequestData | None = None,
) -> dict:
    """
    Start the ISAA Job Viewer.
    - mode='web'      → background HTTP server on /port/
    - mode='terminal' → new terminal window with rich TUI
    - mode='both'     → web server + terminal TUI
    Returns the URL for the web viewer.
    """
    if request:
        body    = request.request.body or {}
        mode    = body.get("mode", mode)
        port    = body.get("port", port)
        refresh = body.get("refresh", refresh)

    jobs_file = self.job_scheduler.jobs_file
    live_file = jobs_file.with_suffix(".live.json")
    py        = sys.executable
    viewer_mod = "toolboxv2.mods.isaa.extras.jobs.job_viewer"

    launched_web      = False
    launched_terminal = False
    url               = None

    # ── Web server (in-process daemon thread) ────────────────────────────────
    if mode in ("web", "both"):
        from toolboxv2.mods.isaa.extras.jobs.job_viewer import run_web_viewer
        t = threading.Thread(
            target=run_web_viewer,
            args=(jobs_file, live_file, port),
            daemon=True,
            name=f"isaa-job-viewer-web-{port}",
        )
        # Only start if not already running
        existing = [th for th in threading.enumerate() if th.name == t.name]
        if not existing:
            t.start()
        launched_web = True
        url = f"http://localhost:{port}"

    # ── Terminal TUI in new window ────────────────────────────────────────────
    if mode in ("terminal", "both"):
        viewer_args = [
            py, "-m", viewer_mod,
            "--jobs-file", str(jobs_file),
            "--refresh", str(refresh),
        ]
        cmd_str = " ".join(viewer_args)
        try:
            system = sys.platform
            if system == "win32":
                try:
                    subprocess.Popen(["wt", "--", *viewer_args],
                                     creationflags=subprocess.CREATE_NEW_CONSOLE)
                except FileNotFoundError:

                    subprocess.Popen(["cmd", "/c", "start", "cmd", "/k", cmd_str])
            elif system == "darwin":
                script = f'tell application "Terminal" to do script "{cmd_str}"'
                subprocess.Popen(["osascript", "-e", script])
            else:
                for term in ["gnome-terminal", "xterm", "konsole"]:
                    try:
                        if term == "gnome-terminal":
                            subprocess.Popen([term, "--", *viewer_args])
                        else:
                            subprocess.Popen([term, "-e", cmd_str])
                        break
                    except FileNotFoundError:
                        continue
            launched_terminal = True
        except Exception as e:
            pass

    return {
        "ok": launched_web or launched_terminal,
        "mode": mode,
        "web_url": url,
        "web_launched": launched_web,
        "terminal_launched": launched_terminal,
        "message": (
            f"Viewer running at {url}" if launched_web
            else "Terminal viewer launched" if launched_terminal
            else "Launch failed"
        ),
    }


# ── 10. Combined job + viewer status snapshot ─────────────────────────────────

@export(mod_name="isaa", name="jobDashboard", api=True, request_as_kwarg=True)
async def job_dashboard(self, request: RequestData | None = None) -> dict:
    """
    Single-call snapshot: all jobs + live state + scheduler + autowake status.
    Designed for a frontend dashboard polling every few seconds.
    """
    from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateReader
    try:
        from toolboxv2.mods.isaa.extras.jobs.os_scheduler import autowake_status
        aw = autowake_status()
    except Exception:
        aw = "unavailable"

    live_file = self.job_scheduler.jobs_file.with_suffix(".live.json")
    live      = JobLiveStateReader(live_file).read()

    jobs_out = []
    for job in self.job_scheduler.list_jobs():
        d = job.to_dict()
        d["next_fire"]  = _next_fire_label(job)
        d["is_running"] = job.job_id in self.job_scheduler._firing
        d = _enrich_with_live(d, live.get(job.job_id))
        jobs_out.append(d)

    return {
        "jobs":            jobs_out,
        "total":           self.job_scheduler.total_count,
        "active":          self.job_scheduler.active_count,
        "running":         len(self.job_scheduler._firing),
        "autowake_status": aw,
        "has_persistent":  self.job_scheduler.has_persistent_jobs(),
        "jobs_file":       str(self.job_scheduler.jobs_file),
    }



@export(mod_name="isaa", name="bench")
async def bench(self) -> dict:
    from toolboxv2.mods.isaa.base.bench.main import main as b_main
    await b_main()


@export(mod_name="isaa", name="benchUI")
async def bench_ui(self, port: int = 8791):
    """Web-UI des Bench: Laeufe starten, zusehen, bewerten, Berichte laden. Nur 127.0.0.1."""
    from toolboxv2.mods.isaa.base.bench.main import main as b_main
    await b_main(["ui", "--port", str(port)])


@export(mod_name="isaa", name="staticObs")
async def staticObs(self, app=None, agent_name="self", output="obs_report.html", is_abs=False):
    from toolboxv2.mods.isaa.extras.obs_viewer import generate_viewer
    agent = await self.get_agent(agent_name)

    if not is_abs:
        from toolboxv2 import __init_cwd__
        output = __init_cwd__ / output

    self.print(generate_viewer(agent=agent, output=str(output)))


# Stable identities for the owner's mount registry (unmount/reload-from-src).
ISAA_SOURCE = "isaa_ui"
ISAA_MODULE = "toolboxv2.mods.isaa.ui.app"
OBS_SOURCE = "isaa_obs"
OBS_MODULE = "toolboxv2.mods.isaa.extras.live_obs_server"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.getenv("TB_LOCAL_UI_PORT", "8467"))


@export(mod_name=Name, name="ui")
async def serve_app(self, app=None, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    """Serve the ISAA UI on the collective port.

    If local_ui (or any owner) already holds the port, ISAA merges under "/isaa".
    Otherwise ISAA becomes the owner on "/" and accepts OBS as a joiner.
    """
    from toolboxv2.mods.isaa.ui.app import build_app

    isaa_app = build_app(app)
    # ISAA is reachable on the local origin, so serve the login assets locally too.
    isaa_app.serve_login_assets = False

    # If ISAA ends up the owner, let OBS join it.
    from toolboxv2.tb_core.localUI.mounts import register_collective_commands
    register_collective_commands(isaa_app)
    from toolboxv2.tb_core.localUI import own_apps
    own_apps.attach(isaa_app)

    self.print(f"[ISAA UI] serving on http://{host}:{port}")
    from toolboxv2.mods.isaa.extras.live_obs_server import app, start_disk_scanner
    start_disk_scanner(str(Path(get_app().data_dir) / "Agents"))

    isaa_app.mount_app(app, "/obs", "/")
    # blocking=False so this export returns; the owner/standby loop runs in a thread.
    isaa_app.serve(
        host=host,
        port=port,
        blocking=True,
        source=ISAA_SOURCE,
        module_path=ISAA_MODULE,
        app_attr="app",
        fallback_prefix="isaa",
    )



@export(mod_name=Name, name="obs_app")
async def serve_obs(self, app=None, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    """Serve the OBS UI. Always relocates to "/obs" when joining an owner;
    binds standalone only if no owner holds the port."""
    from toolboxv2.mods.isaa.extras.live_obs_server import app as obs_app

    obs_app.auth = True
    obs_app.serve_login_assets = True

    self.print(f"[OBS UI] serving on http://{host}:{port} (prefix /obs)")

    from toolboxv2.mods.isaa.extras.live_obs_server import app, start_disk_scanner
    start_disk_scanner(str(Path(get_app().data_dir) / "Agents"))
    obs_app.serve(
        host=host,
        port=port,
        blocking=True,
        source=OBS_SOURCE,
        module_path=OBS_MODULE,
        app_attr="app",
        fallback_prefix="obs",
    )

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    async def test_isaa_tools():
        app_instance = get_app("isaa_test_app")
        isaa_tool_instance = Tools(app=app_instance)
        await isaa_tool_instance.init_isaa()

        # Test get_agent
        self_agent = await isaa_tool_instance.get_agent("self")
        print(f"Got agent: {self_agent.amd.name}")

        # Test chain creation
        chain = isaa_tool_instance.create_chain(self_agent)
        print(f"Created chain: {chain}")

        # Test save_agent
        success, manifest = await isaa_tool_instance.save_agent(
            "self", "/tmp/test_agent.tar.gz"
        )
        print(f"Save agent: {success}")
        if success:
            print(f"Manifest: {manifest}")


    import sys
    if "--test-ollama" in sys.argv:
        from toolboxv2.mods.isaa.model_tool_test import run_ollama_tool_diagnostic_cli
        run_ollama_tool_diagnostic_cli()
    else:
        asyncio.run(test_isaa_tools())  # bisheriger Test
    asyncio.run(test_isaa_tools())
