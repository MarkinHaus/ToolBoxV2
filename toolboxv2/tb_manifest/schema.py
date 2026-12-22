"""
tb-manifest.yaml Schema Definition
===================================

Pydantic models for validating and working with the unified ToolBoxV2 configuration.

Moved from toolboxv2/utils/manifest/schema.py (specs.md §3). Changes:
- every model keeps unknown keys (extra="allow"); external_key_mode decides
  whether they are an error (strict) or a warning (open)  -> E6
- no os.getenv() at import time, defaults use ${VAR:default}  -> F6
- paths.* defaults are plain relative paths (relative to TB_HOME)  -> E2
- new: remote, instances, heartbeat_s, external_key_mode  -> §5, §6
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel as _PydanticBaseModel
from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator


class BaseModel(_PydanticBaseModel):
    """All manifest models keep unknown keys; see loader.unknown_keys()."""
    model_config = ConfigDict(extra="allow")


# =============================================================================
# Enums
# =============================================================================


class Environment(str, Enum):
    """Application environment."""
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    STAGING = "staging"
    TAURI = "tauri"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class DatabaseMode(str, Enum):
    """
    Database mode abbreviations.

    LC = LOCAL_DICT     - Local dictionary (JSON file), no config needed
    LR = LOCAL_REDIS    - Local Redis server, needs redis.url
    RR = REMOTE_REDIS   - Remote Redis server, needs redis.url or credentials
    CB = CLUSTER_BLOB   - Encrypted blob storage (MinIO), needs minio.* config
    """
    LC = "LC"  # LOCAL_DICT
    LR = "LR"  # LOCAL_REDIS
    RR = "RR"  # REMOTE_REDIS
    CB = "CB"  # CLUSTER_BLOB


class AuthProvider(str, Enum):
    """Authentication provider."""
    CUSTOM = "custom"
    CLERK = "clerk"  # deprecated, use CUSTOM
    LOCAL = "local"
    NONE = "none"


class ProfileType(str, Enum):
    """User profile — controls bare 'tb' default behavior.

    Single source of truth for profiles. Legacy values (consumer/homelab/
    business) are still accepted on load and mapped via PROFILE_ALIASES.
    """
    LOCAL = "local"          # personal use on this machine → local UI / CLI
    SERVER = "server"        # headless / infra → status overview + exit
    DEVELOPER = "developer"  # builds mods/features → CLI + dev hints

    @classmethod
    def _missing_(cls, value):
        alias = PROFILE_ALIASES.get(str(value).lower())
        return cls(alias) if alias else None


# Legacy profile names → current ProfileType value (old manifests, Tauri installer).
PROFILE_ALIASES = {
    "consumer": "local",
    "homelab": "local",
    "business": "server",
}

# Manifest defaults applied when a profile is chosen (dot-paths for manifest set).
PROFILE_DEFAULTS = {
    "local": {"nginx.enabled": False,
              "autostart.enabled": True, "autostart.services": ["daemon"]},
    "server": {"nginx.enabled": True,
               "autostart.enabled": True, "autostart.services": ["daemon", "workers", "db"]},
    "developer": {"nginx.enabled": False,
                  "app.debug": True, "app.log_level": "DEBUG",
                  "autostart.enabled": True, "autostart.services": ["daemon", "workers"]},
}


# =============================================================================
# Sub-Config Models
# =============================================================================


class AppConfig(BaseModel):
    """Application identity configuration."""
    name: str = Field(default="ToolBoxV2", description="Application name")
    version: str = Field(default="0.1.27", description="Application version")
    instance_id: str = Field(default="tbv2_main", description="Unique instance identifier")
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=False)
    profiling: bool = Field(default=False)
    log_level: LogLevel = Field(default=LogLevel.INFO)
    ping_interval: int = Field(default=0)
    profile: Optional[ProfileType] = Field(
        default=None,
        description="User profile — set during first-run. None = first-run not completed."
    )


class AutostartConfig(BaseModel):
    """
    Autostart configuration for system boot.

    Supports:
    - Windows: Task Scheduler
    - Linux: systemd
    - macOS: launchd
    """
    enabled: bool = Field(default=False, description="Enable autostart on system boot")
    services: List[str] = Field(
        default_factory=list,
        description="Services to start (workers, db, minio, etc.)"
    )
    commands: List[str] = Field(
        default_factory=list,
        description="Custom commands to execute on start (e.g., 'tb -v', 'tb status')"
    )


class ModDependency(BaseModel):
    """Module dependency specification."""
    name: str
    version_spec: str = "*"  # e.g., ">=0.1.0", "^1.0.0"


class ModsConfig(BaseModel):
    """Module management configuration."""
    installed: Dict[str, str] = Field(
        default_factory=dict,
        description="Installed modules with version specs (e.g., {'CloudM': '^0.1.0'})"
    )
    dependencies: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Mod-to-mod dependencies (e.g., {'isaa': ['CloudM>=0.1.0']})"
    )
    init_modules: List[str] = Field(
        default_factory=list,
        description="Modules to load on app start"
    )
    open_modules: List[str] = Field(
        default_factory=list,
        description="Modules accessible via API without auth"
    )
    watch_modules: List[str] = Field(
        default_factory=list,
        description="Modules to reload on file change (dev mode)"
    )


# tb_data specs §11 / tb_manifest specs §12 N2-N4: these keys have no effect any more.
OLD_KEYS = ("database.mode", "database.local", "database.redis", "database.minio",
            "observability.sync")
OLD_KEYS_FIX = "tb data migrate --manifest"
_OLD_KEY = f"old key (N2/N3), not saved; remove with: {OLD_KEYS_FIX}"


class LocalDBConfig(BaseModel):
    """LOCAL_DICT (LC) configuration."""
    path: str = Field(default=".data/MiniDictDB.json")


class RedisConfig(BaseModel):
    """Redis configuration for LR/RR modes."""
    url: str = Field(default="${DB_CONNECTION_URI:redis://localhost:6379}")
    username: str = Field(default="${DB_USERNAME:}")
    password: str = Field(default="${DB_PASSWORD:}")
    db_index: int = Field(default=0)
    max_connections: int = Field(default=10)


class MinioConfig(BaseModel):
    """MinIO configuration for CB mode."""
    endpoint: str = Field(default="${MINIO_ENDPOINT:localhost:9000}")
    access_key: str = Field(default="${MINIO_ACCESS_KEY:minioadmin}")
    secret_key: str = Field(default="${MINIO_SECRET_KEY:minioadmin}")
    bucket: str = Field(default="toolbox-data")
    use_ssl: bool = Field(default=False)
    # Cloud sync (optional)
    cloud_endpoint: str = Field(default="${MINIO_CLOUD_ENDPOINT:}")
    cloud_access_key: str = Field(default="${MINIO_CLOUD_ACCESS_KEY:}")
    cloud_secret_key: str = Field(default="${MINIO_CLOUD_SECRET_KEY:}")

    default_name: str  = Field(default="my-db")


class DatabaseConfig(BaseModel):
    """Block `database:`, owner tb_data (tb_data specs §11, N1).

    mode/local/redis/minio: old keys (N2), kept readable for old callers until
    tb_data Phase 8; never saved, reported by the loader (OLD_KEYS, N4).
    """
    inline_max_kb: int = Field(default=1024, description="Larger values go to blob files")
    chunk_kb: int = Field(default=4096, description="Chunk size of blob files")
    tombstone_days: int = Field(default=30, description="Deleted keys are kept this long")
    notify_poll_ms: int = Field(default=250, description="Poll interval for other processes")
    busy_timeout_s: int = Field(default=30, description="Wait this long for the write lock")
    mode: DatabaseMode = Field(default=DatabaseMode.LC, description=_OLD_KEY)
    local: LocalDBConfig = Field(default_factory=LocalDBConfig, description=_OLD_KEY)
    redis: RedisConfig = Field(default_factory=RedisConfig, description=_OLD_KEY)
    minio: MinioConfig = Field(default_factory=MinioConfig, description=_OLD_KEY)


class ZMQConfig(BaseModel):
    """ZeroMQ IPC configuration."""
    pub_endpoint: str = Field(default="tcp://127.0.0.1:5555")
    sub_endpoint: str = Field(default="tcp://127.0.0.1:5556")
    req_endpoint: str = Field(default="tcp://127.0.0.1:5557")
    http_to_ws_endpoint: str = Field(default="tcp://127.0.0.1:5558")
    hwm_send: int = Field(default=10000)
    hwm_recv: int = Field(default=10000)
    cluster_secret: str = Field(default="")


class ManagerConfig(BaseModel):
    """Worker manager configuration."""
    web_ui_host: str = Field(default="127.0.0.1")
    web_ui_port: int = Field(default=9010)
    health_check_interval: int = Field(default=10)
    restart_delay: int = Field(default=2)
    max_restart_attempts: int = Field(default=5)
    live_dashboard_key: str = Field(default="")

    control_socket: str = Field(default="")
    pid_file: str = Field(default="")
    log_file: str = Field(default="")
    rolling_update_delay: int = Field(default=5)
    live_ui_host: str = Field(default="127.0.0.1")
    # Dedicated port for the '/' live-UI owner. THIS is the port the tray icon,
    # the Tauri shell and the browser fallback all open — see
    # toolboxv2/utils/workers/fast/endpoint.py. Was 8700 here while every other
    # layer defaulted to 5000; unified so an unconfigured install still agrees
    # with itself.
    live_ui_port: int = Field(default=8467)
    live_ui_replicas: int = Field(default=2)  # 1 owner + (n-1) standby for failover



class ServicesConfig(BaseModel):
    """Managed services configuration."""
    enabled: List[str] = Field(
        default_factory=lambda: ["workers", "db"],
        description="Services to run (workers, db, minio, registry)"
    )
    zmq: ZMQConfig = Field(default_factory=ZMQConfig)
    manager: ManagerConfig = Field(default_factory=ManagerConfig)


class HTTPWorkerInstance(BaseModel):
    """Single HTTP worker instance configuration."""
    name: str = Field(default="http_main")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000)
    workers: int = Field(default=4, description="Number of worker processes")
    max_concurrent: int = Field(default=100)
    timeout: int = Field(default=30)
    ssl: bool = Field(default=False)
    ssl_cert: Optional[str] = Field(default=None)
    ssl_key: Optional[str] = Field(default=None)


class WSWorkerInstance(BaseModel):
    """Single WebSocket worker instance configuration."""
    name: str = Field(default="ws_main")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8468)  # canonical WS port (matches worker_manager.rs)
    max_connections: int = Field(default=10000)
    ping_interval: int = Field(default=30)
    ping_timeout: int = Field(default=10)
    compression: bool = Field(default=True)


class WorkersConfig(BaseModel):
    """Worker instances configuration - supports multiple HTTP/HTTPS and WS workers."""
    http: List[HTTPWorkerInstance] = Field(
        default_factory=lambda: [HTTPWorkerInstance()],
        description="HTTP/HTTPS worker instances"
    )
    websocket: List[WSWorkerInstance] = Field(
        default_factory=lambda: [WSWorkerInstance()],
        description="WebSocket worker instances"
    )


class NginxConfig(BaseModel):
    """Nginx reverse proxy configuration."""
    enabled: bool = Field(default=True)
    server_name: str = Field(default="${TB_NGINX_SERVER_NAME:localhost}")
    listen_port: int = Field(default=80)
    listen_ssl_port: int = Field(default=443)
    ssl_enabled: bool = Field(default=False)
    ssl_certificate: str = Field(default="")
    ssl_certificate_key: str = Field(default="")
    static_enabled: bool = Field(default=True)
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_zone: str = Field(default="tb_limit")
    rate_limit_rate: str = Field(default="10r/s")
    rate_limit_burst: int = Field(default=20)
    max_http_workers: int = Field(default=8)
    max_ws_workers: int = Field(default=4)


class SessionConfig(BaseModel):
    """Session/cookie configuration."""
    cookie_name: str = Field(default="tb_session")
    cookie_secret: str = Field(default="${TB_COOKIE_SECRET:}")
    cookie_max_age: int = Field(default=604800)  # 7 days
    cookie_secure: bool = Field(default=False)
    cookie_httponly: bool = Field(default=True)
    cookie_samesite: str = Field(default="Lax")


class AuthConfig(BaseModel):
    """Authentication configuration."""
    provider: AuthProvider = Field(default=AuthProvider.CUSTOM)
    session: SessionConfig = Field(default_factory=SessionConfig)
    ws_require_auth: bool = Field(default=False)
    ws_allow_anonymous: bool = Field(default=True)


class PathsConfig(BaseModel):
    """Directory paths configuration."""
    # Base directories
    data_dir: str = Field(default="./.data")
    config_dir: str = Field(default="./.config")
    logs_dir: str = Field(default="./logs")
    # Module directories
    mods_dir: str = Field(default="./mods")
    mods_dev_dir: str = Field(default="./mods_dev")
    mods_storage_dir: str = Field(default="./mods_sto")
    # Build/Distribution - IMPORTANT for nginx static_root!
    dist_dir: str = Field(default="./dist")
    web_dir: str = Field(default="./web")
    # Registry cache
    registry_cache_dir: str = Field(default="./.tb-registry/cache")


class RegistryConfig(BaseModel):
    """Package registry configuration."""
    url: str = Field(default="https://registry.simplecore.app")
    auto_update: bool = Field(default=False)
    check_interval: int = Field(default=3600, description="Seconds between update checks")


class ToolboxConfig(BaseModel):
    """ToolBox-specific settings."""
    client_prefix: str = Field(default="api-client")
    timeout_seconds: int = Field(default=60)
    max_instances: int = Field(default=2)
    api_prefix: str = Field(default="/api")


class UtilitiesConfig(BaseModel):
    """ToolBox utilities configuration (for future use)."""
    enabled: List[str] = Field(
        default_factory=list,
        description="Enabled utilities (password_manager, file_widget, scheduler, etc.)"
    )


# =============================================================================
# Feature System Configuration
# =============================================================================


class FeatureSpec(BaseModel):
    """Feature specification from features/*/feature.yaml"""
    name: str = Field(description="Feature identifier")
    version: str = Field(default="0.1.0", description="Feature version")
    enabled: bool = Field(default=False, description="Whether feature is active")
    immutable: bool = Field(default=False, description="If true, warns on disable")
    description: str = Field(default="", description="Human-readable description")
    files: List[str] = Field(default_factory=list, description="File patterns belonging to feature")
    imports: List[str] = Field(default_factory=list, description="Python imports for feature")
    dependencies: List[str] = Field(default_factory=list, description="pip/uv packages to install")
    commands: List[str] = Field(default_factory=list, description="CLI commands provided")

    requires: List[str] = Field(default_factory=list, description="Other features this depends on")
    auto_install: bool = Field(
            default=False,
            description=(
                "If True AND a guarded import fails: auto-install missing pip/uv deps, "
                "then retry. If still failing: abort with clear error. "
                "Overrides the global FeaturesConfig.auto_install_deps."
            )
        )

class FeaturesConfig(BaseModel):
    """Features configuration in manifest"""

    # Globaler Auto-Install Flag
    auto_install_deps: bool = Field(
        default=False,
        description=(
            "Global: auto-install missing pip/uv deps when a guarded import fails. "
            "Per-feature override: FeatureSpec.auto_install. "
            "False = clear error message + abort (no silent installs)."
        )
    )

    core: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="core", version="0.1.25", enabled=True, immutable=True,
            description="Core ToolBox functionality"
        )
    )
    cli: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="cli", version="0.1.25", enabled=True,
            description="Command line interface"
        )
    )
    web: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="web", version="0.1.25", enabled=False,
            description="Web workers and API"
        )
    )
    desktop: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="desktop", version="0.1.25", enabled=False,
            description="Desktop UI with PyQt6"
        )
    )
    isaa: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="isaa", version="0.1.25", enabled=False,
            description="AI/LLM integration"
        )
    )
    exotic: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="exotic", version="0.1.25", enabled=False,
            description="Scientific computing extras"
        )
    )
    mini: FeatureSpec = Field(
        default_factory=lambda: FeatureSpec(
            name="mini", version="0.1.25", enabled=True, immutable=True,
            description="Absolute minimal install — App + types, no CLI/web"
        )
    )

    def get_active_features(self) -> List[str]:
        """
        Iteriert dynamisch über alle Felder und gibt die Namen derer zurück,
        die aktiv (enabled=True) sind.
        """
        # 'self' gibt beim Iterieren (field_name, field_value) zurück
        return [
            name for name, spec in self
            if isinstance(spec, FeatureSpec) and spec.enabled
        ]

    def should_auto_install(self, feature_name: str) -> bool:
        """
        Prüfe ob Auto-Install für dieses Feature aktiv ist.

        Auflösung:
          1. FeatureSpec.auto_install (per-feature override)
          2. FeaturesConfig.auto_install_deps (global)
        """
        spec = getattr(self, feature_name, None)
        if spec is None:
            return self.auto_install_deps
        return spec.auto_install or self.auto_install_deps

# =============================================================================
# Observability Configuration
# =============================================================================


_DEPRECATED = "deprecated (tb_logger specs §8): read so old manifests stay valid, no effect, not saved"


class LogCleanupConfig(BaseModel):
    """Log cleanup rules, applied by tb_logger at start and daily (tb_logger specs §6)."""
    max_age_days: int = Field(default=30, description="Delete log files older than N days")
    max_size_mb: int = Field(default=500, description="Max total size of log files")
    keep_audit: bool = Field(default=True, description="Never delete audit logs automatically")
    enabled: Optional[bool] = Field(default=None, exclude=True, description=_DEPRECATED)
    keep_levels: Optional[List[str]] = Field(default=None, exclude=True, description=_DEPRECATED)


class ObservabilitySyncConfig(BaseModel):
    """Log sync target configuration (belongs to tb_data)."""
    enabled: bool = Field(default=False)
    target: Literal["minio", "remote_minio"] = Field(
        default="minio",
        description="minio = local MinIO from database.minio, remote_minio = separate endpoint"
    )
    remote_endpoint: str = Field(default="${MINIO_REMOTE_ENDPOINT:}")
    remote_access_key: str = Field(default="${MINIO_REMOTE_ACCESS_KEY:}")
    remote_secret_key: str = Field(default="${MINIO_REMOTE_SECRET_KEY:}")
    remote_bucket: str = Field(default="system-audit-logs")
    remote_secure: bool = Field(default=False)
    interval_seconds: int = Field(default=300, description="Auto-sync interval (0 = manual only)")


class ObservabilityDashboardConfig(BaseModel):
    """OpenObserve connection for read tools only (o2_intel, web UI). Sending uses ingest (E13)."""
    enabled: bool = Field(default=False)
    endpoint: str = Field(default="${OPENOBSERVE_ENDPOINT:http://localhost:5080}")
    user: str = Field(default="${OPENOBSERVE_USER:root@example.com}")
    password: str = Field(default="${OPENOBSERVE_PASSWORD:}")
    org: str = Field(default="${OPENOBSERVE_ORG:default}")
    system_stream: str = Field(default="system_logs")
    audit_stream: str = Field(default="audit_logs")
    verify_ssl: bool = Field(default=True)
    flush_interval: Optional[float] = Field(default=None, exclude=True, description=_DEPRECATED)


class ObservabilitySendConfig(BaseModel):
    """Which categories are sent to OpenObserve; all are written locally (E6)."""
    system: bool = Field(default=False)
    audit: bool = Field(default=False)
    error: bool = Field(default=True)


class ObservabilityIngestConfig(BaseModel):
    """Where tb_logger sends to (tb_logger specs §6-§8). Credentials only via ${VAR} (E9)."""
    endpoint: str = Field(default="${OPENOBSERVE_ENDPOINT:}", description="empty = do not send")
    org: str = Field(default="default")
    user: str = Field(default="${OPENOBSERVE_INGEST_USER:}")
    token: str = Field(default="${OPENOBSERVE_INGEST_TOKEN:}")
    streams: Dict[str, str] = Field(
        default_factory=lambda: {"system": "system_logs", "audit": "audit_logs",
                                 "error": "error_logs"},
        description="Target O2 stream per category")
    verify_ssl: bool = Field(default=True)
    ca_file: str = Field(default="", description="Extra CA bundle (PEM) for the endpoint")
    allow_http_hosts: List[str] = Field(
        default_factory=list, description="Hosts allowed without TLS besides loopback (E14)")
    flush_interval_ms: int = Field(default=200)
    batch_max_kb: int = Field(default=1024)


OPENOBSERVE_IMAGE = "public.ecr.aws/zinclabs/openobserve:v1.2.0"


class ObservabilityServerConfig(BaseModel):
    """Local OpenObserve container for `tb logs server ...` (tb_logger specs §9)."""
    image: str = Field(default=OPENOBSERVE_IMAGE, description="Pinned image, never :latest")
    port: int = Field(default=5080)
    bind: str = Field(default="127.0.0.1")
    data_dir: str = Field(default=".data/openobserve", description="Relative to TB_HOME")
    root_email: str = Field(default="${OPENOBSERVE_ROOT_EMAIL:root@example.com}")
    root_password: str = Field(default="${OPENOBSERVE_ROOT_PASSWORD:}")


class ObservabilityConfig(BaseModel):
    """
    Observability configuration, used by toolboxv2.tb_logger (see its specs.md §8).

    - terminal_level, salt, send: logging and what leaves the device
    - ingest: OpenObserve target for sending
    - server: local OpenObserve container
    - cleanup: local log files
    - dashboard: read tools only; sync: tb_data
    """
    terminal_level: LogLevel = Field(default=LogLevel.WARNING)
    salt: str = Field(default="${TB_LOG_SALT:}", description="Pseudonym salt, lives in .env")
    send: ObservabilitySendConfig = Field(default_factory=ObservabilitySendConfig)
    ingest: ObservabilityIngestConfig = Field(default_factory=ObservabilityIngestConfig)
    server: ObservabilityServerConfig = Field(default_factory=ObservabilityServerConfig)
    cleanup: LogCleanupConfig = Field(default_factory=LogCleanupConfig)
    sync: ObservabilitySyncConfig = Field(default_factory=ObservabilitySyncConfig,
                                          description=_OLD_KEY)
    dashboard: ObservabilityDashboardConfig = Field(default_factory=ObservabilityDashboardConfig)
    slow_on_init: Optional[bool] = Field(default=None, exclude=True, description=_DEPRECATED)

# =============================================================================
# ISAA Configuration (conditional - only when isaa is installed)
# =============================================================================


class IsaaModelsConfig(BaseModel):
    """ISAA LLM model configuration."""
    fast: str = Field(default="${FASTMODEL:ollama/llama3.1}")
    complex: str = Field(default="${COMPLEXMODEL:ollama/llama3.1}")
    blitz: str = Field(default="${BLITZMODEL:ollama/llama3.1}")
    summary: str = Field(default="${SUMMARYMODEL:ollama/llama3.1}")
    image: str = Field(default="${IMAGEMODEL:ollama/llava}")
    audio: str = Field(default="${AUDIOMODEL:groq/whisper-large-v3-turbo}")
    embedding: str = Field(default="${DEFAULTMODELEMBEDDING:gemini/text-embedding-004}")


class IsaaEmbeddingModelEntry(BaseModel):
    """A local embedding model available to the fastembed/ONNX backend.

    Extends the built-in validated registry. Entries with an `hf` source are
    registered as fastembed custom models; with pooling='last_token' they use
    the built-in last-token ONNX loader (jina-v5, Qwen3-Embedding, …)."""
    name: str
    dim: int = Field(default=768)
    hf: Optional[str] = Field(default=None, description="HF repo for ONNX weights")
    model_file: str = Field(default="onnx/model.onnx")
    pooling: str = Field(default="mean", description="mean | cls | last_token")
    normalization: bool = Field(default=True)
    tags: List[str] = Field(default_factory=list)


class IsaaEmbeddingConfig(BaseModel):
    """Local embedding backend (fastembed/ONNX) — HF models, no API cost.

    mode:
      auto  → local when no cloud model configured + fallback on cloud failure
      local → always local
      cloud → cloud only (hard-fail on error)
    Env overrides: TB_EMBED_LOCAL, TB_EMBED_LOCAL_MODEL, TB_EMBED_CACHE_DIR."""
    mode: str = Field(default="${TB_EMBED_LOCAL:auto}")
    local_model: str = Field(
        default="${TB_EMBED_LOCAL_MODEL:nomic-ai/nomic-embed-text-v1.5}")
    cache_dir: str = Field(default="${TB_EMBED_CACHE_DIR:}")
    auto_install: bool = Field(default=True)
    models: List[IsaaEmbeddingModelEntry] = Field(
        default_factory=list,
        description="Extra local embedding models beyond the built-in registry")


class IsaaCheckpointConfig(BaseModel):
    """ISAA checkpoint configuration."""
    enabled: bool = Field(default=True)
    interval_seconds: int = Field(default=300)
    max_checkpoints: int = Field(default=10)
    checkpoint_dir: str = Field(default="./checkpoints")
    auto_save_on_exit: bool = Field(default=True)
    auto_load_on_start: bool = Field(default=True)
    max_age_hours: int = Field(default=24)


class IsaaRateLimiterConfig(BaseModel):
    """ISAA rate limiter configuration."""
    enable_rate_limiting: bool = Field(default=True)
    enable_model_fallback: bool = Field(default=True)
    enable_key_rotation: bool = Field(default=True)
    key_rotation_mode: str = Field(default="balance")
    max_retries: int = Field(default=3)
    wait_if_all_exhausted: bool = Field(default=True)


class IsaaSelfAgentConfig(BaseModel):
    """ISAA self-agent configuration - matches FlowAgentBuilder.AgentConfig."""
    name: str = Field(default="self")
    description: str = Field(default="Production-ready FlowAgent")
    version: str = Field(default="2.0.0")
    system_message: str = Field(default="""ISAA Agents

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
⚠️ Remaining: <only if blocked>""")
    temperature: float = Field(default=0.7)
    max_tokens_output: int = Field(default=2048)
    max_tokens_input: int = Field(default=32768)
    vfs_max_window_lines: int = Field(default=250)
    api_key_env_var: str = Field(default="OPENROUTER_API_KEY")
    use_fast_response: bool = Field(default=True)
    max_parallel_tasks: int = Field(default=3)
    verbose_logging: bool = Field(default=False)
    stream: bool = Field(default=True)
    checkpoint: IsaaCheckpointConfig = Field(default_factory=IsaaCheckpointConfig)
    rate_limiter: IsaaRateLimiterConfig = Field(default_factory=IsaaRateLimiterConfig)
    max_iteration: int = Field(default=30)
    coder_stream: bool = Field(default=True)
    with_google_tools: bool = Field(default=True)
    max_history: int = Field(default=100)

    fast_model: str = Field(default="${FASTMODEL:zglm/glm-4.6}")
    blitz_model: str = Field(default="${BLITZMODEL:groq/moonshotai/kimi-k2-instruct}")
    complex_model: str = Field(default="${COMPLEXMODEL:zglm/GLM-4.7}")
    summary_model: str = Field(default="${SUMMARYMODEL:openrouter/mistralai/ministral-8b}")

    audio_model: str = Field(default="${AUDIOMODEL:groq/whisper-large-v3-turbo}")
    image_model: str = Field(default="${IMAGEMODEL:openrouter/google/gemini-2.5-flash-image-preview:free}")
    embedding_model: str = Field(default="${DEFAULTMODELEMBEDDING:gemini/text-embedding-004}")


class IsaaCodeExecutorConfig(BaseModel):
    """ISAA code executor configuration."""
    type: Literal["restricted", "docker", "none"] = Field(default="restricted")
    docker_image: str = Field(default="python:3.12-slim")
    timeout: int = Field(default=30)


class IsaaMCPConfig(BaseModel):
    """ISAA MCP integration configuration."""
    enabled: bool = Field(default=True)
    servers: List[Dict[str, Any]] = Field(default_factory=list)


class IsaaA2AConfig(BaseModel):
    """ISAA A2A integration configuration."""
    enabled: bool = Field(default=False)
    known_agents: Dict[str, str] = Field(default_factory=dict)
    default_task_timeout: int = Field(default=120)


class IsaaObservabilityConfig(BaseModel):
    """ISAA observability configuration."""
    langfuse_enabled: bool = Field(default=False)
    langfuse_host: str = Field(default="")
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")


class OCRTier(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    ACCURATE = "accurate"
    API = "api"


class IsaaOCRManifestConfig(BaseModel):
    """Declares which local engines are enabled. Models only loaded if True."""
    tesseract: bool = Field(default=True)
    tesseract_langs: str = Field(default="eng+deu")
    paddleocr_vl: bool = Field(default=False)
    paddleocr_vl_model: str = Field(default="PaddlePaddle/PaddleOCR-VL-1.5")
    paddleocr_vl_task: str = Field(default="ocr")  # ocr|table|chart|formula|spotting|seal
    deepseek_ocr2: bool = Field(default=False)
    deepseek_ocr2_model: str = Field(default="deepseek-ai/DeepSeek-OCR-2")
    deepseek_ocr2_quantize: str = Field(default="bf16")  # bf16|4bit|8bit
    deepseek_ocr2_base_size: int = Field(default=1024)
    deepseek_ocr2_image_size: int = Field(default=768)


class IsaaOCRAPIConfig(BaseModel):
    """API engine config."""
    mistral_enabled: bool = Field(default=False)
    mistral_api_key_env: str = Field(default="MISTRAL_API_KEY")
    mistral_model: str = Field(default="mistral-ocr-latest")
    mistral_endpoint: str = Field(default="https://api.mistral.ai/v1/ocr")
    vision_llm_enabled: bool = Field(default=False)
    vision_llm_model: str = Field(default="")  # passed to litellm_complete; e.g. "anthropic/claude-sonnet-4-5"
    vision_llm_prompt: str = Field(
        default=(
            "Extract all text from this image. Preserve layout, tables, headings, "
            "lists, and reading order. Output as clean markdown. Do not add "
            "commentary or descriptions of non-text content — only the transcribed text."
        )
    )


class IsaaOCRConfig(BaseModel):
    """ISAA OCR configuration."""
    enabled: bool = Field(default=True)
    default_tier: OCRTier = Field(default=OCRTier.FAST)
    manifest: IsaaOCRManifestConfig = Field(default_factory=IsaaOCRManifestConfig)
    api: IsaaOCRAPIConfig = Field(default_factory=IsaaOCRAPIConfig)
    fallback_chain: list[OCRTier] = Field(
        default_factory=lambda: [OCRTier.ACCURATE, OCRTier.BALANCED, OCRTier.FAST, OCRTier.API]
    )
    pdf_dpi: int = Field(default=200)
    http_timeout_s: float = Field(default=60.0)


class IsaaEngineConfig(BaseModel):
    """ISAA FlowAgent ExecutionEngine runtime knobs.

    Werte stehen typisiert im Manifest unter isaa.engine. Jedes Feld hat eine
    Env-Variable als Override, aufgelöst lesend in
    execution_engine.get_engine_config(). Vorrang: Env > Manifest > Default.

    Bewusst OHNE ${VAR:default}-Platzhalter im YAML: ManifestLoader.load()
    validiert vor dem Auflösen, ein Platzhalter in einem int- oder bool-Feld
    wirft deshalb ValidationError. Der wird in toolbox.py und in
    __init__.py:199 stillschweigend geschluckt, das ganze Manifest fällt dann
    auf Defaults zurück. Platzhalter bleiben str-Feldern vorbehalten.
    """

    # Prompt-Auslieferung (execution_engine._read_vfs_guide / _build_vfs_state_block)
    vfs_guide_max_chars: int = Field(
        default=60000,
        description="Deckel für /vfs_guide.md im statischen Systemprompt, in Zeichen. 0 = nicht ausliefern. Env: ISAA_VFS_GUIDE_MAX_CHARS",
    )
    vfs_context_max_chars: int = Field(
        default=80000,
        description="Deckel für VFS-Baum, active_rules.md und offene Dateien im dynamischen Systemprompt, in Zeichen. 0 = nicht ausliefern. Env: ISAA_VFS_CONTEXT_MAX_CHARS",
    )

    # Notiz-Gate (execution_engine._notes_gate_message)
    notes_gate: bool = Field(
        default=True,
        description="final_answer einmal ablehnen, wenn die checklist.md des Laufs noch offene Punkte hat. Env: ISAA_NOTES_GATE",
    )
    notes_gate_min_iterations: int = Field(
        default=6,
        description="Ab so vielen Iterationen gilt ein Lauf als mehrschrittig und das Notiz-Gate greift. Env: ISAA_NOTES_GATE_MIN_ITERATIONS",
    )
    notes_gate_min_tool_calls: int = Field(
        default=8,
        description="Alternative Schwelle für mehrschrittig, gemessen an den benutzten Tools. Env: ISAA_NOTES_GATE_MIN_TOOL_CALLS",
    )

    # Bestehende Schalter, hier sichtbar gemacht statt nur per Env erreichbar
    taskmap_preinject: bool = Field(
        default=True,
        description="Task-Map-Vorkontext beim Runstart injizieren. Env: ISAA_TASKMAP_PREINJECT",
    )
    max_dynamic_tools: int = Field(
        default=10,
        description="Anzahl dynamischer Tool-Slots pro Lauf. Env: MAX_DYNAMIC_TOOLS",
    )

    adviser_mode: str = Field(
        default="default",
        description="Adviser-Modus: default|allways|of. Env: ADVISER_MODE",
    )


class IsaaWebConfig(BaseModel):
    """ISAA web automation configuration."""
    enabled: bool = Field(default=False)
    headless: bool = Field(default=True)
    single_site: Optional[str] = Field(default=None)
    trusted_sites: List[str] = Field(default_factory=list)
    engine: Literal["playwright", "mcp"] = Field(default="playwright")
    mcp_server: str = Field(default="chrome-devtools")


class IsaaConfig(BaseModel):
    """ISAA self-agent configuration (only loaded when isaa is installed)."""
    enabled: bool = Field(default=True)
    models: IsaaModelsConfig = Field(default_factory=IsaaModelsConfig)
    embedding: IsaaEmbeddingConfig = Field(default_factory=IsaaEmbeddingConfig)
    self_agent: IsaaSelfAgentConfig = Field(default_factory=IsaaSelfAgentConfig)
    code_executor: IsaaCodeExecutorConfig = Field(default_factory=IsaaCodeExecutorConfig)
    mcp: IsaaMCPConfig = Field(default_factory=IsaaMCPConfig)
    a2a: IsaaA2AConfig = Field(default_factory=IsaaA2AConfig)
    web: IsaaWebConfig = Field(default_factory=IsaaWebConfig)
    ocr: IsaaOCRConfig = Field(default_factory=IsaaOCRConfig)
    engine: IsaaEngineConfig = Field(default_factory=IsaaEngineConfig)
    observability: IsaaObservabilityConfig = Field(default_factory=IsaaObservabilityConfig)


# =============================================================================
# Remote master + instances (specs.md §5, §6)
# =============================================================================


class ExternalKeyMode(str, Enum):
    """How unknown manifest keys are treated (E6)."""
    OPEN = "open"      # kept, reported as WARN by validate()
    STRICT = "strict"  # load error


class InstanceRole(str, Enum):
    LEADER = "leader"
    FOLLOWER = "follower"


class RemoteConfig(BaseModel):
    """Remote manifest master. Empty url -> the local manifest is master."""
    url: str = Field(default="")
    access_code: str = Field(default="")
    timeout_s: float = Field(default=5)


def iso_utc(ts: float) -> str:
    """Epoch seconds -> 'YYYY-MM-DDTHH:MM:SSZ' (P2)."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(value) -> float:
    """'...Z' / '+00:00' / naive (taken as UTC) / datetime -> epoch seconds."""
    dt = value if isinstance(value, datetime) else \
        datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class Instance(BaseModel):
    """A running ToolBox instance with its com address (Leader/Follower)."""
    id: str
    com_address: str
    role: InstanceRole
    last_seen: str = Field(description="ISO-8601 UTC, e.g. 2026-12-14T16:30:00Z")

    @field_validator("last_seen", mode="before")
    @classmethod
    def _normalize_last_seen(cls, v):
        # unquoted YAML timestamps arrive as datetime objects
        return iso_utc(parse_iso_utc(v))


# =============================================================================
# Main Manifest Model
# =============================================================================


class TBManifest(BaseModel):
    """
    ToolBoxV2 Unified Configuration Manifest.

    This is the single source of truth for the ToolBox installation.
    Changes here are applied to all sub-configs when saved.
    """
    manifest_version: str = Field(default="1.0.0")
    external_key_mode: ExternalKeyMode = Field(default=ExternalKeyMode.OPEN)
    _old_keys: List[str] = PrivateAttr(default_factory=list)   # OLD_KEYS found in the file

    # Remote master + Leader/Follower instances
    remote: RemoteConfig = Field(default_factory=RemoteConfig)
    heartbeat_s: int = Field(default=30, gt=0)
    instances: List[Instance] = Field(default_factory=list)

    # Core configuration sections
    app: AppConfig = Field(default_factory=AppConfig)
    autostart: AutostartConfig = Field(default_factory=AutostartConfig)
    mods: ModsConfig = Field(default_factory=ModsConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    services: ServicesConfig = Field(default_factory=ServicesConfig)
    workers: WorkersConfig = Field(default_factory=WorkersConfig)
    nginx: NginxConfig = Field(default_factory=NginxConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    toolbox: ToolboxConfig = Field(default_factory=ToolboxConfig)
    utilities: UtilitiesConfig = Field(default_factory=UtilitiesConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    # Feature system
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)

    # Conditional section - only used when isaa is installed
    isaa: Optional[IsaaConfig] = Field(default=None)

    # Environment-specific overrides
    environments: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "development": {
                "app.debug": True,
                "app.log_level": "DEBUG",
                "database.mode": "LC",
                "nginx.enabled": False,
                "auth.session.cookie_secure": False,
            },
            "production": {
                "app.debug": False,
                "app.log_level": "INFO",
                "database.mode": "CB",
                "nginx.enabled": True,
                "nginx.ssl_enabled": True,
                "auth.session.cookie_secure": True,
            },
            "staging": {
                "app.debug": False,
                "app.log_level": "DEBUG",
                "database.mode": "CB",
                "nginx.enabled": True,
            },
        },
        description="Environment-specific configuration overrides"
    )

    @model_validator(mode="after")
    def validate_isaa_config(self) -> "TBManifest":
        """Enable isaa config if isaa is in installed mods."""
        if "isaa" in self.mods.installed and self.isaa is None:
            self.isaa = IsaaConfig()
        return self

    @model_validator(mode="after")
    def validate_database_config(self) -> "TBManifest":
        """Validate database configuration based on mode."""
        mode = self.database.mode
        if mode in (DatabaseMode.LR, DatabaseMode.RR):
            # Redis modes need URL or credentials
            redis = self.database.redis
            if not redis.url and not (redis.username and redis.password):
                pass  # Will use defaults, which is fine for development
        return self

    def is_isaa_installed(self) -> bool:
        """Check if isaa module is installed."""
        return "isaa" in self.mods.installed

    def get_effective_config(self) -> "TBManifest":
        """Apply environment overrides and return effective configuration."""
        env = self.app.environment.value
        overrides = self.environments.get(env, {})

        if not overrides:
            return self

        # Create a copy and apply overrides
        data = self.model_dump()

        for key_path, value in overrides.items():
            _apply_nested_override(data, key_path, value)

        return TBManifest.model_validate(data)


def _apply_nested_override(data: dict, key_path: str, value: Any) -> None:
    """Apply a nested override like 'app.debug' = True."""
    keys = key_path.split(".")
    current = data

    for key in keys[:-1]:
        # Handle array indexing like 'workers.http[0].workers'
        if "[" in key:
            base_key, idx = key.split("[")
            idx = int(idx.rstrip("]"))
            current = current.get(base_key, [])[idx]
        else:
            if key not in current:
                current[key] = {}
            current = current[key]

    final_key = keys[-1]
    if "[" in final_key:
        base_key, idx = final_key.split("[")
        idx = int(idx.rstrip("]"))
        current[base_key][idx] = value
    else:
        current[final_key] = value

