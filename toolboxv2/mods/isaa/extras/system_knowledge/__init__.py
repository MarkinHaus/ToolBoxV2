"""What an agent knows about the ToolBox, and the one switch for it (specs: docs/devdocs/tb_way/isaa_system_knowledge).

The choice lives in ``AgentConfig.system_knowledge`` (bool or None) and, for a built agent, in ``agent.amd``.
None means nobody chose yet: then only the agent ``self`` has it.

  on   one line in the static prompt, guides for matching tasks, the tools of ``tools.get_tools()``
  off  nothing of it: the prompt is the same as without this package
"""
import json
from pathlib import Path

DEFAULT_ON = ("self",)

_LINE = ("TOOLBOX: You can look up ToolBoxV2 and build mods, flows, apps for it. First {}; "
         "tb_search, tb_read find the rest. Never guess ToolBox names.")
LINE = _LINE.format("load_tools(['tb_guide','tb_search','tb_read']), then tb_guide('mod'|'flow'|'app'|'system'|'tb_way')")
PAGE_LINE = _LINE.format('tool("tb_guide", {"topic": "mod"|"flow"|"app"|"system"|"tb_way"})')  # this engine has no load_tools


def effective(name: str, choice: bool | None) -> bool:
    return name in DEFAULT_ON if choice is None else bool(choice)


def valid(choice) -> bool | None:
    if choice is None or isinstance(choice, bool):
        return choice
    raise ValueError(f"system_knowledge is true, false or null, not {choice!r}")


def _busy(agent) -> bool:
    engine = getattr(agent, "_execution_engine_cache", None)
    return any(c.status == "running" for c in list(getattr(engine, "_active_executions", {}).values()))


def sync(agent) -> None:
    """Bring tools and prompt of a built agent in line with its switch.

    Called by the switch and at the start of every run. A running run keeps its tools: those of a switched-off
    agent go as soon as it is idle."""
    manager, on = getattr(agent, "tool_manager", None), getattr(agent, "system_knowledge", False)
    if manager is None or on == getattr(agent, "_system_knowledge_active", False) or (not on and _busy(agent)):
        return
    from .tools import get_tools
    if on:
        for func, name, desc, category in get_tools():
            agent.add_tool(tool_func=func, name=name, description=desc, category=category)
        agent._system_knowledge_tools = {name: manager.get(name).function for _, name, _, _ in get_tools()}
    else:  # a tool of the user that took one of the names since then stays
        for name, func in agent._system_knowledge_tools.items():
            if manager.get(name) is not None and manager.get(name).function is func:
                agent.remove_tool(name)
    agent._system_knowledge_active = on
    for hook in getattr(agent, "_system_knowledge_listeners", None) or []:
        hook()


def on_change(agent, hook) -> None:
    """``hook()`` after every change that took effect; the page engine rebuilds its static prompt then."""
    if getattr(agent, "_system_knowledge_listeners", None) is None:
        agent._system_knowledge_listeners = []
    agent._system_knowledge_listeners.append(hook)


def prompt_line(agent, page: bool = False) -> str:
    """'' when switched off."""
    if not getattr(agent, "system_knowledge", False):
        return ""
    return PAGE_LINE if page else LINE


def store(path, choice: bool | None, key: str = "system_knowledge") -> bool:
    """Write only this key into the agent.json. False: the agent was never saved."""
    from toolboxv2.tb_manifest._fileio import atomic_write_text
    path = Path(path)
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    data[key] = choice
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False))
    return True


# ------------------------------------------------------------------ guides

GUIDES = Path(__file__).parent / "guides"
TOPICS = ("mod", "flow", "app", "system", "tb_way")
_TRIGGERS = {
    "mod": (["tb_guide", "create_mod", "check_mod", "tb_search", "vfs_mount"],
            ["create a mod", "create mod", "new mod", "build a mod", "write a mod", "toolbox module", "toolbox mod",
             "mod erstellen", "mod bauen", "mod schreiben", "mod anlegen", "neuen mod", "neues mod", "neuer mod",
             "einen mod", "ein mod", "eigenen mod", "eigenes mod", "toolbox-mod", "toolbox-modul"]),
    "flow": (["tb_guide", "create_flow", "search_functions", "list_flows"],
             ["create a flow", "create flow", "new flow", "build a flow", "toolbox flow", "flow erstellen",
              "flow bauen", "flow anlegen", "neuen flow", "einen flow", "ablauf erstellen", "ablauf bauen",
              "ablauf anlegen", "neuen ablauf", "einen ablauf"]),
    "app": (["tb_guide", "create_app", "publish_app", "vfs_mount"],
            ["create an app", "create app", "new app", "build an app", "web app", "webapp", "fasttb",
             "app erstellen", "app bauen", "app anlegen", "neue app", "eine app", "eigene app", "web-app", "web-oberfläche", "weboberfläche"]),
    "system": (["tb_guide", "tb_search", "tb_read"],
               ["toolboxv2", "tb_home", "tb-manifest", "tb_manifest", "toolbox system", "toolbox aufgebaut",
                "toolbox architecture", "how does the toolbox", "wie funktioniert die toolbox", "tb command",
                "tb befehl", "tb-befehl"]),
    "tb_way": (["tb_guide", "tb_search", "tb_read"],
               ["tb way", "tb-way", "tb weg", "tb-weg", "ooda", "toolbox conventions", "toolbox regeln"]),
}


def guide(topic: str) -> str:
    return (GUIDES / f"{topic}.md").read_text(encoding="utf-8").strip()


def guides_for(agent, query: str, limit: int = 1) -> list:
    """Guides matching a task as skills. They are never stored among the agent's own skills: those are learned,
    saved and lose confidence; a guide belongs to the code."""
    if not getattr(agent, "system_knowledge", False):
        return []
    from toolboxv2.mods.isaa.base.Agent.skills import Skill
    found = []
    for topic, (tools, triggers) in _TRIGGERS.items():
        skill = Skill(id=guide_id(topic), name=f"ToolBox: {topic}", triggers=triggers, instruction="",
                      description=f"How to do it in the ToolBox; full text: tb_guide('{topic}')", tools_used=list(tools))
        if skill.matches_keywords(query):
            skill.instruction = guide(topic)
            found.append(skill)
    return found[:limit]


def guide_id(topic: str) -> str:
    return f"tb_guide_{topic}"


def guide_by_id(agent, skill_id: str):
    """The guide a paused run had, for its cold restart; None if it is none or the switch is off now."""
    for topic, (_, triggers) in _TRIGGERS.items():
        if skill_id in (guide_id(topic), f"ToolBox: {topic}"):
            return next((s for s in guides_for(agent, triggers[0], len(TOPICS)) if s.id == guide_id(topic)), None)
    return None
