"""
Agent REST routes.

Lists agents from isaa.config["agents-name-list"], serves config from
isaa.agent_data, updates via PUT (re-serialized into agent_data).
Updating config does NOT rebuild the live agent — that requires explicit
restart (we surface a 'rebuild_required' flag when the model changes).
"""
from __future__ import annotations

import json

from toolboxv2.mods.isaa.extras import npx_skills
from toolboxv2.mods.isaa.extras.system_knowledge import effective, valid

# Fields that can be hot-applied to an existing built agent.
HOT_FIELDS = {
    "system_message",
    "active_persona",
    "max_parallel_tasks",
    "temperature",
    "verbose_logging",
    "stream",
    "max_tokens_output",
    "max_tokens_input",
    "obs",
    "web_config",
    "context_config",
    "system_knowledge",
    "npx_skills",
}

# Fields that force a rebuild.
REBUILD_FIELDS = {
    "fast_llm_model",
    "complex_llm_model",
    "name",
    "mcp",
    "a2a",
    "rate_limiter",
}


def register(app, ctx):
    isaa = ctx["isaa"]
    bridge = ctx["bridge"]

    @app.get("/api/agents")
    async def list_agents():
        names = isaa.config.get("agents-name-list", []) or []
        out = []
        busy = {rs.agent_name for rs in bridge.running()}
        for n in names:
            cfg = isaa.agent_data.get(n, {})
            instance = isaa.config.get(f"agent-instance-{n}")
            out.append({
                "name": n,
                "model": cfg.get("fast_llm_model", ""),
                "complex_model": cfg.get("complex_llm_model", ""),
                "persona": cfg.get("active_persona", ""),
                "is_running": n in busy or bool(getattr(instance, "is_running", False)),
                "built": instance is not None,
            })
        return out

    @app.get("/api/agents/{name}/config")
    async def get_config(name: str):
        cfg = isaa.agent_data.get(name) #TODO fix dosnot foud self agent
        if cfg is None:
            return (404, {"error": "Agent not found"})
        return {**cfg, "system_knowledge_default": effective(name, None),
                "npx_skills_default": npx_skills.effective(name, None)}

    @app.put("/api/agents/{name}/config")
    async def update_config(name: str, request):
        body = request.json_data or {}
        cfg = dict(isaa.agent_data.get(name) or {})
        if not cfg:
            return (404, {"error": "Agent not found"})
        body.pop("system_knowledge_default", None)
        body.pop("npx_skills_default", None)
        try:
            valid(body.get("system_knowledge"))
            npx_skills.valid(body.get("npx_skills"))
        except ValueError as e:
            return (400, {"error": str(e)})

        changed_hot = []
        changed_rebuild = []
        for k, v in body.items():
            old = cfg.get(k)
            if old == v:
                continue
            cfg[k] = v
            if k in HOT_FIELDS:
                changed_hot.append(k)
            elif k in REBUILD_FIELDS:
                changed_rebuild.append(k)

        isaa.agent_data[name] = cfg

        if "system_knowledge" in changed_hot:
            isaa.set_system_knowledge(name, cfg["system_knowledge"])
        if "npx_skills" in changed_hot:
            isaa.set_npx_skills(name, cfg["npx_skills"])

        # Hot-apply where possible.
        instance = isaa.config.get(f"agent-instance-{name}")
        if instance and changed_hot:
            for k in changed_hot:
                if k == "system_message":
                    instance.amd.system_message = cfg[k]
                elif k == "temperature":
                    instance.amd.temperature = cfg[k]
                elif k == "max_tokens_output":
                    instance.amd.max_tokens = cfg[k]
                elif k == "max_tokens_input":
                    instance.amd.max_input_tokens = cfg[k]

        # Drop instance for rebuild fields → next get_agent() rebuilds.
        if instance and changed_rebuild:
            isaa.config.pop(f"agent-instance-{name}", None)

        return {
            "ok": True,
            "applied_hot": changed_hot,
            "rebuild_required": changed_rebuild,
        }

    @app.get("/api/agents/{name}/personas")
    async def list_personas(name: str, request):
        """Persona suggestions: config persona_profiles + VFS-learned personas."""
        qp = request.query_params
        sid = qp.get("session_id", "")
        if isinstance(sid, list):
            sid = sid[0] if sid else ""
        cfg = isaa.agent_data.get(name) or {}
        out = []
        seen = set()
        for pname, prof in (cfg.get("persona_profiles") or {}).items():
            seen.add(pname)
            out.append({"name": pname, "source": "config",
                        "model_preference": (prof or {}).get("model_preference", "")})
        if sid:
            try:
                agent = await isaa.get_agent(name)
                sess = agent.session_manager.get(sid)
                path = "/global/.memory/dreamer/personas.json"
                raw = None
                if sess is not None and hasattr(sess, "vfs_read"):
                    r = sess.vfs_read(path)
                    if isinstance(r, dict) and r.get("success"):
                        raw = r.get("content")
                if raw is None and sess is not None and hasattr(sess, "vfs"):
                    try:
                        rr = sess.vfs.read(path)
                        raw = rr.get("content", rr) if isinstance(rr, dict) else rr
                    except Exception:
                        raw = None
                if raw:
                    store_ = json.loads(raw) if isinstance(raw, str) else raw
                    for key, entry in (store_ or {}).items():
                        if not isinstance(entry, dict):
                            continue
                        if entry.get("confidence", 0.0) < 0.30:
                            continue
                        prof = entry.get("profile", {}) or {}
                        pname = prof.get("name", key)
                        if pname in seen:
                            continue
                        seen.add(pname)
                        out.append({
                            "name": pname, "source": "dreamer_learned",
                            "confidence": entry.get("confidence", 0.0),
                            "model_preference": prof.get("model_preference", ""),
                        })
            except Exception:
                pass
        return {"active": cfg.get("active_persona"), "personas": out}

    @app.post("/api/agents/{name}/duplicate")
    async def duplicate(name: str, request):
        body = request.json_data or {}
        new_name = body.get("new_name") or f"{name}_copy"
        if name not in isaa.agent_data:
            return (404, {"error": "Agent not found"})
        if new_name in isaa.agent_data:
            return (409, {"error": "Target name exists"})
        new_cfg = dict(isaa.agent_data[name])
        new_cfg["name"] = new_name
        isaa.agent_data[new_name] = new_cfg
        names = isaa.config.get("agents-name-list", []) or []
        if new_name not in names:
            names.append(new_name)
            isaa.config["agents-name-list"] = names
        return {"ok": True, "name": new_name}
