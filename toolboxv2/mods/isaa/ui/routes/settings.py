"""Engine settings (isaa.engine in the manifest), generic over IsaaEngineConfig."""
from __future__ import annotations

import logging
import os

from toolboxv2 import get_app, tb_manifest
from toolboxv2.mods.isaa.base.Agent.execution_engine import _ENGINE_ENV_OVERRIDES, get_engine_config
from toolboxv2.tb_manifest.schema import IsaaEngineConfig

logger = logging.getLogger("isaa.ui.settings")

# sub_agent_engine is resolved in sub_agent.py, not through get_engine_config
_ENV = {**_ENGINE_ENV_OVERRIDES, "sub_agent_engine": "ISAA_SUB_AGENT_ENGINE"}

_CHOICES = {
    "sub_agent_engine": ["v3", "page"],
    "adviser_mode": ["default", "allways", "of"],  # spelling of the schema
}

# Read at time of use. Everything else (and any new field) is reported as "restart":
# notes_gate and taskmap_preinject are copied into the cached engine, adviser_mode has no reader.
_TAKES_EFFECT_NOW = {
    "vfs_guide_max_chars", "vfs_context_max_chars",
    "notes_gate_min_iterations", "notes_gate_min_tool_calls",
    "max_dynamic_tools",  # copied into each new ExecutionContext, so the next run has it
    "sub_agent_engine",
}


def _type(name: str) -> str:
    return {bool: "bool", int: "int"}.get(IsaaEngineConfig.model_fields[name].annotation, "str")


def _valid(name: str, value) -> bool:
    kind = _type(name)
    if kind == "bool":
        return type(value) is bool
    if kind == "int":
        return type(value) is int and value >= 0
    return isinstance(value, str) and (name not in _CHOICES or value in _CHOICES[name])


def _fields(manifest) -> dict:
    engine = manifest.isaa.engine if manifest.isaa is not None else IsaaEngineConfig()
    fields = []
    for name, info in IsaaEngineConfig.model_fields.items():
        env = _ENV.get(name)
        fields.append({
            "name": name,
            "type": _type(name),
            "value": getattr(engine, name),
            "default": info.get_default(call_default_factory=True),
            "choices": _CHOICES.get(name),
            "env": env,
            "env_value": (os.getenv(env) or None) if env else None,
            "takes_effect": "now" if name in _TAKES_EFFECT_NOW else "restart",
        })
    return {"fields": fields}


def register(app, ctx):
    @app.get("/api/settings/engine")
    async def read():
        try:
            return _fields(tb_manifest.get_manifest())
        except tb_manifest.ManifestError:
            logger.exception("[settings] manifest not readable")
            return 500, {"error": "manifest_invalid"}

    @app.put("/api/settings/engine")
    async def write(request):
        body = request.json_data
        if not isinstance(body, dict) or not body:
            return 400, {"error": "invalid_body"}
        for name, value in body.items():
            if name not in IsaaEngineConfig.model_fields:
                return 400, {"error": "unknown_field", "field": name}
            if not _valid(name, value):
                return 400, {"error": "invalid_value", "field": name}
        try:
            # With a remote manifest the local file is not the effective one.
            if tb_manifest.get_manifest().remote.url:
                return 409, {"error": "remote_manifest"}
            tb_manifest.set_values({f"isaa.engine.{n}": v for n, v in body.items()})
            manifest = tb_manifest.get_manifest()
        except tb_manifest.ManifestError:
            logger.exception("[settings] manifest not writable")
            return 409, {"error": "manifest_invalid"}
        # The engine reads app.manifest, which is only set at start-up.
        get_app().manifest = manifest
        get_engine_config(refresh=True)
        return _fields(manifest)
