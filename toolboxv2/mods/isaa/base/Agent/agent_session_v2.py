"""
AgentSession V2 - Enhanced Session with VFS V2 and Docker Integration

Extends AgentSession with:
- VirtualFileSystemV2 (directories, file types, LSP)
- Docker execution environment
- Web app display

Author: FlowAgent V2
"""

from __future__ import annotations

import asyncio
import os
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable

from toolboxv2.mods.isaa.base.Agent.docker_vfs import DockerConfig, DockerVFS
from toolboxv2.mods.isaa.base.Agent.lsp_manager import LSPManager

# Import V2 components
from toolboxv2.mods.isaa.base.Agent.vfs_v2 import VirtualFileSystemV2
from toolboxv2 import get_logger

if TYPE_CHECKING:
    from toolboxv2.mods.isaa.base.Agent.rule_set import RuleResult, RuleSet
    from toolboxv2.mods.isaa.base.Agent.skills import Skill, SkillsManager

# Global VFS Manager import
from toolboxv2.mods.isaa.base.patch.power_vfs import get_global_vfs

logger = get_logger()


# =============================================================================
# HELPER
# =============================================================================


def _concept_jaccard(a: list, b: list) -> float:
    sa, sb = set(a or []), set(b or [])
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def retrieval_to_llm_context_compact(data, max_entries=5):
    """Format retrieval results for LLM context.

    Handles both the legacy overview shape ({"result": obj.overview}) and the
    actual AISemanticMemory.query shape ({"memory": name, "hits": [entry,...]}).
    The legacy branch previously KeyError'd on every non-empty result — recall
    silently returned nothing whenever hits existed.
    """
    lines = []
    for _data in data:
        lines.append("\nMemory: " + _data.get("memory", "?"))

        # ── actual shape: hits = HybridMemoryStore entry dicts ──
        hits = _data.get("hits")
        if hits is not None:
            hits = hits[:max_entries]
            for h in hits:
                meta = h.get("meta", {}) if isinstance(h.get("meta"), dict) else {}
                role = meta.get("role") or meta.get("category") or "note"
                src = meta.get("source") or ""
                text = (h.get("content") or "").strip()
                if len(text) > 400:
                    text = text[:400] + "…"
                concepts = ",".join((h.get("concepts") or [])[:6])
                score = float(h.get("score", h.get("rrf_score", 0)) or 0)
                src_tag = f" | src={src}" if src.startswith("vfs:") else ""
                lines.append(f"{role}: [{text}]| is: {concepts} | r={score:.2f}{src_tag}")

            # near-duplicate / contradiction warning: entries whose concepts
            # heavily overlap may be different versions of the same fact.
            warned = set()
            for i in range(len(hits)):
                for j in range(i + 1, len(hits)):
                    if (i, j) in warned:
                        continue
                    if _concept_jaccard(hits[i].get("concepts"), hits[j].get("concepts")) >= 0.5:
                        t_i = hits[i].get("created_at") or hits[i].get("timestamp") or "?"
                        t_j = hits[j].get("created_at") or hits[j].get("timestamp") or "?"
                        newer = max(str(t_i), str(t_j))
                        lines.append(
                            f"⚠ Entries {i + 1} and {j + 1} are conceptually very close — "
                            f"they may be conflicting or outdated versions of the same fact. "
                            f"Prefer the newer one ({newer}) unless context says otherwise."
                        )
                        warned.add((i, j))
            lines.append("\n")
            continue

        # ── legacy overview shape (kept for compatibility) ──
        result = _data.get("result")
        if result is None:
            continue
        for item in result.overview[:max_entries]:
            relevance = float(item.get("relevance_score", 0))

            for chunk in item.get("main_chunks", []):
                meta = chunk.get("metadata", {})
                role = meta.get("role", "unk")
                text = chunk.get("text", "").strip()
                concepts = ",".join(meta.get("concepts", []))

                lines.append(f"{role}: [{text}]| is: {concepts} | r={relevance:.2f}")
        lines.append("\n")
    return "\n".join(lines)


# =============================================================================
# AGENT SESSION V2
# =============================================================================


class AgentSessionV2:
    """
    Enhanced AgentSession with VFS V2 and Docker integration.

    Features:
    - VirtualFileSystemV2 with directories, file types, LSP
    - DockerVFS for isolated command execution
    - ChatSession integration for RAG and history
    - RuleSet for situation-aware behavior
    - Tool restrictions per session
    """

    def __init__(
        self,
        session_id: str,
        agent_name: str,
        memory_instance: Any,
        max_history: int = 100,
        vfs_max_window_lines: int = 3000,
        rule_config_path: str | None = None,
        summarizer: Callable | None = None,
        # V2 additions
        enable_lsp: bool = True,
        enable_docker: bool = True,
        docker_config: DockerConfig | None = None,
        toolboxv2_wheel_path: str | None = None,
        skills_manager: SkillsManager | None = None,
        enable_web: bool = False,
        web_headless: bool = False,
        web_single_site: str | None = None,
        web_trusted_sites: list[str] | None = None,
        web_ocr_default_tier: str = "fast",
        web_searxng_url: str = "",
        vfs: Any = None,
        parent: "AgentSessionV2 | None" = None,
        private_global: str | None = None,
        sandbox: Any = None,
    ):
        """
        Initialize AgentSessionV2.

        Args:
            session_id: Unique session identifier
            agent_name: Name of the parent agent
            memory_instance: AISemanticMemory instance for ChatSession
            max_history: Maximum conversation history length
            vfs_max_window_lines: Max lines to show per VFS file
            rule_config_path: Optional path to RuleSet config
            summarizer: Optional async function for VFS summaries
            enable_lsp: Enable LSP integration for code diagnostics
            enable_docker: Enable Docker execution environment
            docker_config: Docker configuration
            toolboxv2_wheel_path: Path to ToolboxV2 wheel for Docker
            skills_manager: SkillsManager instance
            vfs, parent: Session of a sub-agent: works on this view of the parent session's VFS and
                uses its mounts, container and language servers instead of starting its own
            private_global: Host folder mounted at /global instead of the one all agents share
            sandbox: SandboxOptions of this agent, see base/patch/sandbox_backend.py
        """
        self.parent_session = parent
        if parent is not None:
            enable_lsp = enable_docker = False
        self.session_id = session_id
        self.agent_name = agent_name
        self._memory = memory_instance
        self.private_global = private_global
        self.sandbox_options = sandbox

        self.tools_initialized = False

        # Timestamps
        self.created_at = datetime.now()
        self.last_activity = datetime.now()

        # Metadata
        self.metadata: dict[str, Any] = {}

        # Tool restrictions: tool_name -> allowed
        self.tool_restrictions: dict[str, bool] = {}

        # Initialize components
        self._chat_session = None
        self._max_history = max_history

        # LSP Manager (optional)
        self._lsp_manager: LSPManager | None = None
        if enable_lsp:
            self._lsp_manager = LSPManager(auto_install=True)

        # VFS V2 - session specific with directories and file types
        self.vfs = vfs if vfs is not None else VirtualFileSystemV2(
            session_id=session_id,
            agent_name=agent_name,
            max_window_lines=vfs_max_window_lines,
            summarizer=summarizer,
            lsp_manager=self._lsp_manager,
            private_global=private_global is not None,
        )

        # Docker VFS (optional)
        self._docker_vfs: DockerVFS | None = None
        self._docker_enabled = enable_docker

        if enable_docker:
            docker_cfg = docker_config or DockerConfig()
            if toolboxv2_wheel_path:
                docker_cfg.toolboxv2_wheel_path = toolboxv2_wheel_path

            self._docker_vfs = DockerVFS(vfs=self.vfs, config=docker_cfg)

        # RuleSet - session specific
        from toolboxv2.mods.isaa.base.Agent.rule_set import (
            RuleSet,
            create_default_ruleset,
        )

        self.rule_set: RuleSet = create_default_ruleset(config_path=rule_config_path)
        from toolboxv2.mods.isaa.base.Agent.skills import SkillsManager

        self.skills: SkillsManager = skills_manager or SkillsManager(
            agent_name=agent_name, memory_instance=memory_instance, match_embedding=False
        )
        # Sync RuleSet to VFS
        self._sync_ruleset_to_vfs()

        # State
        self._initialized = False
        self._closed = False

        # Web Shell (optional — only activated via config)
        self._web_enabled = enable_web
        self._web_config = {
            "headless": web_headless,
            "single_site": web_single_site,
            "trusted_sites": web_trusted_sites,
            "ocr_default_tier": web_ocr_default_tier,
            "searxng_url": web_searxng_url,
        }
        self._web_shell_fn = None  # set during init_session_tools

        # Audit-Log: Session Created
        try:
            from toolboxv2 import get_app
            app = get_app("CloudM.Isaa.Export")
            if app and hasattr(app, 'audit_logger'):
                # Get user_id from metadata if available
                user_id = self.metadata.get('user_id', 'anonymous') if self.metadata else 'anonymous'
                app.audit_logger.log_action(
                    user_id=user_id,
                    action="agent.session.create",
                    resource=f"/agent/sessions/{self.session_id}",
                    status="SUCCESS",
                    details={
                        "agent_name": self.agent_name,
                        "session_id": self.session_id,
                        "enable_lsp": enable_lsp,
                        "enable_docker": enable_docker,
                    }
                )
        except Exception:
            pass

    async def initialize(self):
        """
        Async initialization - must be called after __init__.

        Automatically mounts /global/ and shared mount points to the VFS.
        """
        if self._initialized:
            return

        # Create ChatSession
        from toolboxv2.mods.isaa.extras.session import ChatSession

        space_name = f"ChatSession/{self.agent_name}.{self.session_id}.unified"
        self._chat_session = ChatSession(
            self._memory, max_length=self._max_history, space_name=space_name
        )

        if self.parent_session is not None:      # mounts, vault and memory index are the parent's
            self.tools_initialized = False
            self._initialized = True
            return

        if self.private_global is not None:
            # No fallback to the shared folder: an agent that asked for isolation must not run without it
            os.makedirs(self.private_global, exist_ok=True)
            mounted = self.vfs.mount(local_path=self.private_global, vfs_path="/global", auto_sync=True)
            if not mounted.get("success"):
                raise RuntimeError(f"private /global not mounted: {mounted.get('error')}")
        else:
            self._mount_shared_global()

        self.sync_vault()
        self.tools_initialized = False
        self._initialized = True

        # VFS → Memory bridge: index native session files into semantic memory.
        # attach() is O(1) on the write path; backfill runs in the background
        # so init latency is unchanged. Mounts, /global/, shares are skipped.
        try:
            from toolboxv2.mods.isaa.base.Agent.vfs_memory_bridge import (
                VFSMemoryIndexer,
            )

            self.vfs_indexer = VFSMemoryIndexer(self)
            self.vfs_indexer.attach()
            asyncio.get_running_loop().create_task(self.vfs_indexer.backfill())
        except Exception as e:
            logger.warning(f"[{self.session_id}] VFS memory bridge init failed: {e}")
            self.vfs_indexer = None

    def _mount_shared_global(self) -> None:
        """Mount the /global folder all agents share."""
        try:
            global_vfs = get_global_vfs()

            # Mount /global/ directory with auto-sync
            mount_result = self.vfs.mount(
                local_path=global_vfs.local_path,
                vfs_path="/global",
                readonly=False,
                auto_sync=True,
                shared=True,
            )

            if mount_result.get("success", True):
                logger.info(
                    f"[{self.session_id}] Successfully mounted /global/ from {global_vfs.local_path}"
                )
                global_vfs.register_vfs(self.vfs)
            else:
                logger.warning(
                    f"[{self.session_id}] Failed to mount /global/: {mount_result.get('error', 'Unknown error')}"
                )

        except Exception as e:
            logger.error(
                f"[{self.session_id}] Error during VFS global mount initialization: {e}"
            )

    def sync_vault(self) -> None:
        """Mount the notes folder chosen in the local UI (manifest `paths.vault_dir`) at /vault.
        Called before every run, so a changed choice also reaches sessions that already exist.
        An agent with a private /global never sees it."""
        if self.parent_session is not None or self.private_global is not None:
            return
        from toolboxv2.tb_core.localUI.vault import current
        try:
            chosen = current()
        except (OSError, ValueError) as e:  # unreadable manifest: keep what is mounted
            logger.warning(f"[{self.session_id}] vault folder not readable: {e}")
            return
        mounted = self.vfs.mounts.get("/vault")
        if mounted is not None and (chosen is None or mounted.local_path != str(chosen)):
            self.vfs.unmount("/vault")
            mounted = None
        if chosen is not None and mounted is None:
            result = self.vfs.mount(local_path=str(chosen), vfs_path="/vault", readonly=False, auto_sync=True,
                                    exclude_patterns=[".obsidian", ".trash", ".git", "node_modules"], brief=True)
            if not result.get("success"):
                logger.warning(f"[{self.session_id}] vault not mounted: {result.get('error')}")

    def _ensure_initialized(self):
        """Ensure session is initialized"""
        if not self._initialized:
            raise RuntimeError(
                f"AgentSessionV2 '{self.session_id}' not initialized. "
                "Call 'await session.initialize()' first."
            )

    def _update_activity(self):
        """Update last activity timestamp"""
        self.last_activity = datetime.now()

    def _sync_ruleset_to_vfs(self):
        """Sync RuleSet content to VFS active_rules file"""
        if self.rule_set.is_dirty():
            content = self.rule_set.build_vfs_content()
            self.vfs.set_rules_file(content)
            self.rule_set.mark_clean()

    # =========================================================================
    # CHAT METHODS
    # =========================================================================

    def clear_history(self):
        """Clear conversation history"""
        self._ensure_initialized()
        self._update_activity()
        self._chat_session.clear_history()

    def share_vfs_from(self, parent: "AgentSessionV2") -> None:
        """Kind-Session (z. B. '<session>__omni') arbeitet im VFS der Eltern-Session: gleiche Dateien,
        eigene Historie. Muss VOR init_session_tools laufen (vfs_shell/vfs_view binden session.vfs beim
        Registrieren). close()/cleanup() raeumen danach nur das eigene, ungenutzte VFS ab."""
        if parent is self or self.vfs is parent.vfs:
            return
        if self.tools_initialized:
            raise RuntimeError(f"share_vfs_from: tools of '{self.session_id}' already bound to its own VFS")
        self._own_vfs = self.vfs
        self.vfs = parent.vfs
        if self._docker_vfs is not None:
            self._docker_vfs.vfs = parent.vfs

    async def add_message(self, message: dict, **kwargs):
        """Add message to conversation history"""
        self._ensure_initialized()
        self._update_activity()
        await self._chat_session.add_message(message, **kwargs)

    async def get_reference(self, text: str, concepts=False, **kwargs) -> str:
        """Query RAG for relevant context (conversation memory + VFS index)"""
        self._ensure_initialized()
        self._update_activity()
        kwargs["row"] = True
        # Include the VFS index space so recall covers stored files.
        # Same single query embedding → near-zero added latency.
        if "extra_spaces" not in kwargs:
            from toolboxv2.mods.isaa.base.Agent.vfs_memory_bridge import (
                GLOBAL_INDEX_SPACE,
                agent_index_space,
                vfs_index_space,
            )

            kwargs["extra_spaces"] = [
                agent_index_space(self.agent_name),
                vfs_index_space(self.agent_name, self.session_id),
                f"AgentKnowledge/{self.agent_name}",
            ]
            if self.private_global is None:
                kwargs["extra_spaces"].append(GLOBAL_INDEX_SPACE)
        res = await self._chat_session.get_reference(text, **kwargs)
        return (
            res
            if concepts
            else retrieval_to_llm_context_compact(
                res, max_entries=kwargs.get("max_entries", 5)
            )
        )

    def get_history(self, last_n: int | None = None) -> list[dict]:
        """Get conversation history"""
        self._ensure_initialized()
        if last_n is None:
            return self._chat_session.history.copy()
        return self._chat_session.get_past_x(last_n)

    def get_history_for_llm(self, last_n: int = 10) -> list[dict]:
        """Get history formatted for LLM context"""
        self._ensure_initialized()
        return self._chat_session.get_start_with_last_user(last_n)

    # =========================================================================
    # VFS METHODS (V2)
    # =========================================================================

    def vfs_create(self, path: str, content: str = "") -> dict:
        """Create VFS file"""
        self._update_activity()
        return self.vfs.create(path, content)

    def vfs_read(self, path: str) -> dict:
        """Read VFS file"""
        return self.vfs.read(path)

    def vfs_write(self, path: str, content: str) -> dict:
        """Write VFS file"""
        self._update_activity()
        return self.vfs.write(path, content)

    def vfs_open(self, path: str, line_start: int = 1, line_end: int = -1) -> dict:
        """Open VFS file"""
        self._update_activity()
        return self.vfs.open(path, line_start, line_end)

    async def vfs_close(self, path: str) -> dict:
        """Close VFS file with summary"""
        self._update_activity()
        return await self.vfs.close(path)

    def vfs_list(self) -> dict:
        """List VFS files"""
        return self.vfs.list_files()

    def vfs_mkdir(self, path: str, parents: bool = False) -> dict:
        """Create directory"""
        self._update_activity()
        return self.vfs.mkdir(path, parents)

    def vfs_rmdir(self, path: str, force: bool = False) -> dict:
        """Remove directory"""
        self._update_activity()
        return self.vfs.rmdir(path, force)

    def vfs_mv(self, source: str, destination: str) -> dict:
        """Move/rename file or directory"""
        self._update_activity()
        return self.vfs.mv(source, destination)

    def vfs_ls(self, path: str = "/", recursive: bool = False) -> dict:
        """List directory contents"""
        return self.vfs.ls(path, recursive)

    async def vfs_diagnostics(self, path: str) -> dict:
        """Get LSP diagnostics for a file"""
        return await self.vfs.get_diagnostics(path)

    def build_vfs_context(self, exclude: set | None = None, max_chars: int | None = None) -> str:
        """Build VFS context for LLM.

        exclude: Pfade auslassen, die anderswo schon in der Prompt stehen.
        max_chars: ab hier schneidet der Aufrufer ab (siehe build_context_string).
        """
        self._sync_ruleset_to_vfs()
        return self.vfs.build_context_string(exclude=exclude, max_chars=max_chars)

    # =========================================================================
    # DOCKER METHODS
    # =========================================================================

    async def docker_run_command(
        self,
        command: str,
        timeout: int = 300,
        sync_before: bool = True,
        sync_after: bool = True,
    ) -> dict:
        """
        Run a command in the Docker container.

        Args:
            command: Shell command to execute
            timeout: Command timeout in seconds
            sync_before: Sync VFS to container before execution
            sync_after: Sync container to VFS after execution

        Returns:
            Result dict with stdout, stderr, exit_code
        """
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        self._update_activity()
        return await self._docker_vfs.run_command(
            command, timeout, sync_before, sync_after
        )

    async def docker_run_tb_command(
        self,
        command: str,
        timeout: int = 300,
        sync_before: bool = True,
        sync_after: bool = True,
    ) -> dict:
        """
        Run a command with full ToolBoxV2 context in Docker.

        The container has TB installed and a translated host manifest.
        Use for: running tests, tb CLI commands, importing toolboxv2 modules.

        Args:
            command: Shell command (e.g. "python -m unittest discover")
            timeout: Command timeout in seconds
            sync_before: Sync VFS to container before execution
            sync_after: Sync container to VFS after execution

        Returns:
            Result dict with stdout, stderr, exit_code
        """
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        self._update_activity()
        return await self._docker_vfs.run_with_tb_context(
            command, timeout, sync_before, sync_after
        )

    async def docker_start_sub_agent(
        self,
        agent_name: str,
        command: str | None = None,
        env: dict[str, str] | None = None,
    ) -> dict:
        """
        Start a sub-agent process inside the Docker container.

        Requires TB context (inject_manifest). The agent process runs
        in the background; check status with docker_sub_agent_status().

        Args:
            agent_name: Identifier for the sub-agent
            command: Custom start command (default: tb -m isaa --agent <name>)
            env: Extra environment variables

        Returns:
            Result dict with agent info and PID
        """
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        self._update_activity()
        return await self._docker_vfs.start_sub_agent(agent_name, command, env)

    async def docker_sub_agent_status(self, agent_name: str) -> dict:
        """
        Check status of a running sub-agent.

        Returns running state and recent log output.
        """
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        return await self._docker_vfs.get_sub_agent_status(agent_name)

    async def docker_stop_sub_agent(self, agent_name: str) -> dict:
        """Stop a running sub-agent by name."""
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        return await self._docker_vfs.stop_sub_agent(agent_name)

    async def docker_list_sub_agents(self) -> dict:
        """List all tracked sub-agents with their status."""
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        return await self._docker_vfs.list_sub_agents()

    async def docker_start_web_app(
        self, entrypoint: str, port: int = 8080, env: dict[str, str] | None = None
    ) -> dict:
        """Start a web app in the Docker container"""
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled for this session"}

        self._update_activity()
        return await self._docker_vfs.start_web_app(entrypoint, port, env)

    async def docker_stop_web_app(self) -> dict:
        """Stop running web app"""
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled"}
        return await self._docker_vfs.stop_web_app()

    async def docker_get_logs(self, lines: int = 100) -> dict:
        """Get web app logs"""
        if not self._docker_vfs:
            return {"success": False, "error": "Docker not enabled"}
        return await self._docker_vfs.get_app_logs(lines)

    def docker_status(self) -> dict:
        """Get Docker container status"""
        if not self._docker_vfs:
            return {"enabled": False}
        return {"enabled": True, **self._docker_vfs.get_status()}

    def docker_set_manifest_injection(self, enabled: bool, service_overrides: dict | None = None):
        """
        Toggle manifest injection for the Docker container.

        Must be called BEFORE the container is created (before first docker_run).
        If the container is already running, destroy and recreate.

        Args:
            enabled: Whether to inject the host TBManifest
            service_overrides: Optional service connection overrides
                {"redis": {"source": "host"}, "minio": {"source": "docker", "container_name": "minio"}}
        """
        if not self._docker_vfs:
            return
        self._docker_vfs.config.inject_manifest = enabled
        if service_overrides is not None:
            self._docker_vfs.config.service_overrides = service_overrides

    # =========================================================================
    # DOCKER TOOL DEFINITIONS (for FlowAgent tool registration)
    # =========================================================================

    def get_docker_tools(self) -> tuple[list[dict], dict[str, dict]]:
        """
        Return all Docker tool definitions + their health flags.

        Usage in FlowAgent:
            tools, health_flags = session.get_docker_tools()
            for tool_def in tools:
                agent.add_tool(**tool_def)
            guaranteed_healthy.update(health_flags)

        Returns:
            (tool_definitions, health_flags_dict)
        """
        session = self

        # ── Docker: safe execution ──────────────────────────────────
        async def docker_run(
            command: str,
            timeout: int = 300,
            sync_before: bool = True,
            sync_after: bool = True,
        ) -> dict:
            """Execute a shell command inside the Docker container.
            VFS files are synced to /workspace before (sync_before) and
            container changes are pulled back after (sync_after)."""
            return await session.docker_run_command(command, timeout, sync_before, sync_after)

        # ── Docker: TB context execution ────────────────────────────
        async def docker_tb_run(
            command: str,
            timeout: int = 300,
            sync_before: bool = True,
            sync_after: bool = True,
        ) -> dict:
            """Execute a command with full ToolBoxV2 context in Docker.
            TB is installed, manifest is configured, DB connections are set up.
            Use for: running tests, tb CLI commands, importing toolboxv2 modules."""
            return await session.docker_run_tb_command(command, timeout, sync_before, sync_after)

        # ── Docker: web app ─────────────────────────────────────────
        async def docker_start_app(
            entrypoint: str, port: int = 8080, env: dict[str, str] | None = None
        ) -> dict:
            """Start a web application in the Docker container."""
            return await session.docker_start_web_app(entrypoint, port, env)

        async def docker_stop_app() -> dict:
            """Stop the running web application in Docker."""
            return await session.docker_stop_web_app()

        async def docker_logs(lines: int = 100) -> dict:
            """Get the last N log lines from the running web application."""
            return await session.docker_get_logs(lines)

        def docker_status_fn() -> dict:
            """Get Docker container status (running, ports, manifest, sub-agents)."""
            return session.docker_status()

        # ── Docker: sub-agent management ────────────────────────────
        async def docker_sub_agent(
            action: str,
            agent_name: str = "worker",
            command: str | None = None,
            env: dict[str, str] | None = None,
        ) -> dict:
            """Manage sub-agents running inside the Docker container.
            Actions: start | status | stop | list
            - start: Launch a sub-agent (needs TB context)
            - status: Check running state + recent logs
            - stop: Kill the sub-agent process
            - list: List all tracked sub-agents"""
            if action == "start":
                return await session.docker_start_sub_agent(agent_name, command, env)
            elif action == "status":
                return await session.docker_sub_agent_status(agent_name)
            elif action == "stop":
                return await session.docker_stop_sub_agent(agent_name)
            elif action == "list":
                return await session.docker_list_sub_agents()
            return {"success": False, "error": f"Unknown action: {action}"}

        # ── Docker: manifest toggle ─────────────────────────────────
        def docker_set_manifest(
            enabled: bool = True,
            service_overrides: dict | None = None,
        ) -> dict:
            """Toggle TBManifest injection for the Docker container.
            Call before first docker_run or docker_tb_run.
            service_overrides: {"redis": {"source": "host"}, "minio": {"source": "docker", "container_name": "minio"}}"""
            session.docker_set_manifest_injection(enabled, service_overrides)
            return {"success": True, "inject_manifest": enabled}

        # ── Tool definitions ────────────────────────────────────────
        tool_defs = [
            {
                "tool_func": docker_run,
                "name": "docker_run",
                "category": ["docker", "execute"],
                "flags": {"requires_docker": True},
                "is_async": True,
            },
            {
                "tool_func": docker_tb_run,
                "name": "docker_tb_run",
                "category": ["docker", "execute", "toolbox"],
                "flags": {"requires_docker": True, "requires_tb": True},
                "is_async": True,
            },
            {
                "tool_func": docker_start_app,
                "name": "docker_start_app",
                "category": ["docker", "web"],
                "flags": {"requires_docker": True},
                "is_async": True,
            },
            {
                "tool_func": docker_stop_app,
                "name": "docker_stop_app",
                "category": ["docker", "web"],
                "flags": {"requires_docker": True},
                "is_async": True,
            },
            {
                "tool_func": docker_logs,
                "name": "docker_logs",
                "category": ["docker", "read"],
                "flags": {"requires_docker": True},
                "is_async": True,
            },
            {
                "tool_func": docker_status_fn,
                "name": "docker_status",
                "category": ["docker", "read"],
                "flags": {"requires_docker": True},
            },
            {
                "tool_func": docker_sub_agent,
                "name": "docker_sub_agent",
                "category": ["docker", "agent"],
                "flags": {"requires_docker": True, "requires_tb": True},
                "is_async": True,
            },
            {
                "tool_func": docker_set_manifest,
                "name": "docker_set_manifest",
                "category": ["docker", "config"],
                "flags": {"requires_docker": True},
            },
        ]

        # ── Health flags (guaranteed_healthy) ───────────────────────
        health_flags = {
            "docker_run": {"flags": {"guaranteed_healthy": True}},
            "docker_tb_run": {"flags": {"guaranteed_healthy": True}},
            "docker_start_app": {"flags": {"guaranteed_healthy": True}},
            "docker_stop_app": {"flags": {"guaranteed_healthy": True}},
            "docker_logs": {"flags": {"guaranteed_healthy": True}},
            "docker_status": {"flags": {"guaranteed_healthy": True}},
            "docker_sub_agent": {"flags": {"guaranteed_healthy": True}},
            "docker_set_manifest": {"flags": {"guaranteed_healthy": True}},
        }

        return tool_defs, health_flags

    # =========================================================================
    # RULESET METHODS
    # =========================================================================

    def get_current_rule_set(self) -> dict:
        """Get current rule set state"""
        return self.rule_set.get_current_rule_set()

    def rule_on_action(self, action: str, context: dict | None = None) -> "RuleResult":
        """Evaluate if action is allowed"""
        from toolboxv2.mods.isaa.base.Agent.rule_set import RuleResult

        return self.rule_set.rule_on_action(action, context)

    def set_situation(self, situation: str, intent: str):
        """Set current situation and intent"""
        self.rule_set.set_situation(situation, intent)
        self._sync_ruleset_to_vfs()
        self._update_activity()

    def suggest_situation(self, situation: str, intent: str) -> dict:
        """Suggest situation (agent confirms)"""
        return self.rule_set.suggest_situation(situation, intent)

    def confirm_suggestion(self) -> bool:
        """Confirm pending situation suggestion"""
        result = self.rule_set.confirm_suggestion()
        if result:
            self._sync_ruleset_to_vfs()
        return result

    def clear_situation(self):
        """Clear current situation"""
        self.rule_set.clear_situation()
        self._sync_ruleset_to_vfs()

    # =========================================================================
    # TOOL RESTRICTIONS
    # =========================================================================

    def is_tool_allowed(self, tool_name: str) -> bool:
        """Check if tool is allowed in this session"""
        return self.tool_restrictions.get(tool_name, True)

    def set_tool_restriction(self, tool_name: str, allowed: bool):
        """Set tool restriction"""
        self.tool_restrictions[tool_name] = allowed
        self._update_activity()

    def get_restrictions(self) -> dict[str, bool]:
        """Get all tool restrictions"""
        return self.tool_restrictions.copy()

    def reset_restrictions(self):
        """Reset all tool restrictions"""
        self.tool_restrictions.clear()

    # =========================================================================
    # LIFECYCLE
    # =========================================================================

    async def close(self):
        """Close session - persist VFS and save state"""
        if self._closed:
            return

        # Stop VFS memory indexer (flush pending index work first)
        if getattr(self, "vfs_indexer", None) is not None:
            try:
                await self.vfs_indexer.flush()
            except Exception:
                pass
            try:
                self.vfs_indexer.save_index()
            except Exception as e:
                logger.warning(f"VFSIndex FAISS save failed on shutdown: {e}")
            self.vfs_indexer.stop()

        # Close all open VFS files (ein geliehenes VFS gehoert der Eltern-Session - nicht anfassen)
        own_vfs = getattr(self, "_own_vfs", None) or self.vfs
        for path, f in list(own_vfs.files.items()) if self.parent_session is None else ():
            if f.state == "open" and not f.readonly:
                await own_vfs.close(path, do_summary=False)

        # Stop Docker container
        if self._docker_vfs:
            await self._docker_vfs.destroy_container()

        # Stop LSP servers
        if self._lsp_manager:
            await self._lsp_manager.stop_all_servers()

        # Stop web session
        if self._web_shell_fn is not None:
            try:
                from toolboxv2.mods.isaa.base.patch.web_shell_tool import cleanup_web_shell
                await cleanup_web_shell(self._web_shell_fn)
            except Exception as e:
                logger.warning("Web shell cleanup error: %s", e)
            self._web_shell_fn = None

        # Save ChatSession
        if self._chat_session:
            self._chat_session.on_exit()

        # Audit-Log: Session Closed
        try:
            from toolboxv2 import get_app
            app = get_app("CloudM.Isaa.Export")
            if app and hasattr(app, 'audit_logger'):
                user_id = self.metadata.get('user_id', 'anonymous') if self.metadata else 'anonymous'
                app.audit_logger.log_action(
                    user_id=user_id,
                    action="agent.session.close",
                    resource=f"/agent/sessions/{self.session_id}",
                    status="SUCCESS",
                    details={
                        "agent_name": self.agent_name,
                        "session_id": self.session_id,
                    }
                )
        except Exception:
            pass

        try:
            from toolboxv2.mods.isaa.base.patch.mount_poll_registry import (
                get_mount_poll_registry,
            )
            get_mount_poll_registry().unsubscribe_all(own_vfs)
        except Exception:
            pass


        try:
            if hasattr(self, "_vfs_sync_mgr") and self._vfs_sync_mgr:
                await self._vfs_sync_mgr.stop_all()
        except Exception:
            pass
        self._closed = True

    async def cleanup(self):
        """Clean up resources"""
        await self.close()

        # Clear VFS (nur das eigene - ein geliehenes gehoert der Eltern-Session)
        own_vfs = getattr(self, "_own_vfs", None) or self.vfs
        own_vfs.files.clear()
        own_vfs.directories.clear()
        own_vfs._init_root()
        own_vfs._init_system_files()

        # Clear rule set state
        self.rule_set.clear_situation()

    # =========================================================================
    # SERIALIZATION
    # =========================================================================

    def to_checkpoint(self) -> dict:
        """Serialize session for checkpoint"""
        self._chat_session.on_exit() if self._chat_session else None

        checkpoint = {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "metadata": self.metadata,
            "tool_restrictions": self.tool_restrictions,
            "vfs": self.vfs.to_checkpoint(),
            "rule_set": self.rule_set.to_checkpoint(),
            "skills": self.skills.to_checkpoint(),
            "chat_history": self._chat_session.history if self._chat_session else [],
            "max_history": self._max_history,
            "kb": self._chat_session.mem.save_memory(self._chat_session.space_name, None)
            if self._chat_session
            else None,
            # V2 additions
            "version": 2,
            "docker_enabled": self._docker_enabled,
            "lsp_enabled": self._lsp_manager is not None,
        }

        # Include Docker history if enabled
        if self._docker_vfs:
            checkpoint["docker_history"] = self._docker_vfs.to_checkpoint()

        return checkpoint

    @classmethod
    async def from_checkpoint(
        cls,
        data: dict,
        memory_instance: Any,
        summarizer: Callable | None = None,
        docker_config: DockerConfig | None = None,
        private_global: str | None = None,
        sandbox: Any = None,
    ) -> "AgentSessionV2":
        """Restore session from checkpoint"""
        session = cls(
            session_id=data["session_id"],
            agent_name=data["agent_name"],
            memory_instance=memory_instance,
            max_history=data.get("max_history", 100),
            summarizer=summarizer,
            enable_lsp=data.get("lsp_enabled", True),
            enable_docker=data.get("docker_enabled", False),
            docker_config=docker_config,
            private_global=private_global,
            sandbox=sandbox,
        )

        # Restore timestamps
        session.created_at = datetime.fromisoformat(data["created_at"])
        session.last_activity = datetime.fromisoformat(data["last_activity"])

        # Restore metadata
        session.metadata = data.get("metadata", {})

        # Restore tool restrictions
        session.tool_restrictions = data.get("tool_restrictions", {})

        # Restore VFS
        session.vfs.from_checkpoint(data.get("vfs", {}))

        # Restore RuleSet
        session.rule_set.from_checkpoint(data.get("rule_set", {}))
        if data.get("skills"):
            session.skills.from_checkpoint(data["skills"])

        # Initialize ChatSession
        await session.initialize()

        # Restore chat history
        if session._chat_session and data.get("chat_history"):
            session._chat_session.history = data["chat_history"]

        # Restore knowledge base
        if (
            session._chat_session
            and data.get("kb")
            and session._chat_session.get_volume() == 0
        ):
            session._chat_session.mem.load_memory(
                session._chat_session.space_name, data["kb"]
            )

        # Restore Docker history
        if session._docker_vfs and data.get("docker_history"):
            session._docker_vfs.from_checkpoint(data["docker_history"])

        session._sync_ruleset_to_vfs()

        return session

    # =========================================================================
    # UTILITY
    # =========================================================================

    def get_stats(self) -> dict:
        """Get session statistics"""
        stats = {
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "version": 2,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "age_seconds": (datetime.now() - self.created_at).total_seconds(),
            "idle_seconds": (datetime.now() - self.last_activity).total_seconds(),
            "history_length": len(self._chat_session.history)
            if self._chat_session
            else 0,
            "vfs_files": len(self.vfs.files),
            "vfs_directories": len(self.vfs.directories),
            "vfs_open_files": sum(
                1 for f in self.vfs.files.values() if f.state == "open"
            ),
            "tool_restrictions": len(self.tool_restrictions),
            "active_rules": len(self.rule_set.get_active_rules()),
            "skills": self.skills.get_stats(),
            "current_situation": self.rule_set.current_situation,
            "current_intent": self.rule_set.current_intent,
            "lsp_enabled": self._lsp_manager is not None,
            "docker_enabled": self._docker_enabled,
        }

        if self._docker_vfs:
            stats["docker_status"] = self._docker_vfs.get_status()

        return stats

    async def hard_reset(self):
        """
        BENCHMARK UTILITY: Resets session to 'Factory Settings'.

        Clears:
        1. Chat History (Memory)
        2. Virtual File System (Files)
        3. Rule Set (Situation/Intent)
        4. Tool Restrictions
        5. Docker Container (Restart/Clean)
        """
        self._ensure_initialized()

        # 1. Clear Chat History
        self.clear_history()

        # 2. Wipe VFS
        self.vfs.wipe()

        # 3. Reset Rules & Situation
        self.rule_set.clear_situation()
        self._sync_ruleset_to_vfs()

        # 4. Reset Restrictions
        self.reset_restrictions()

        # 5. Docker Cleanup (if enabled)
        # We don't destroy the container (too slow for benchmarks),
        # but we clean the workspace inside it.
        if self._docker_vfs:
            try:
                # Fast cleanup command inside container
                await self._docker_vfs.run_command("rm -rf /workspace/*")
            except Exception as e:
                logger.warning(f"Docker cleanup failed during hard_reset: {e}")

        logger.debug(f"[{self.session_id}] Hard Reset complete.")

    def __repr__(self) -> str:
        status = (
            "closed"
            if self._closed
            else ("initialized" if self._initialized else "created")
        )
        features = []
        if self._lsp_manager:
            features.append("LSP")
        if self._docker_enabled:
            features.append("Docker")
        features_str = f" [{', '.join(features)}]" if features else ""
        return f"<AgentSessionV2 {self.session_id} [{status}]{features_str}>"


AgentSession = AgentSessionV2
