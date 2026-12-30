"""Skills installed with ``npx skills add … -g -a universal`` (https://skills.sh), and the switch for them.

npx only puts files into a folder; which agent reads them is decided here. The choice lives in
``AgentConfig.npx_skills`` (bool or None) and, for a built agent, in ``agent.amd``.
None means nobody chose yet: then only the agent ``self`` has them.

  ~/.agents/skills     for every project
  ./.agents/skills     of the folder ISAA was started in, only after the user trusted it (``trust``):
                       a cloned repository must not instruct the agent on its own. Wins over a global skill of that name.

The agent sees name and description of each skill in its prompt and loads the text with ``activate_skill``. The folder
is the source: these skills are never stored among the agent's own, so ``npx skills remove`` really removes them.
"""
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ON = ("self",)
FOLDER = Path(".agents") / "skills"
VFS_ROOT = "/skills"
ID = "npx_"
DESCRIPTION_CHARS, INDEX_CHARS, FILES_LISTED = 300, 8000, 40

HEAD = ("SKILLS installed by the user. If one fits the task, call activate_skill with its name first and follow it; "
        "otherwise ignore them:")


@dataclass(frozen=True)
class Found:
    name: str
    description: str
    folder: Path
    scope: str      # "global" | "project"

    @property
    def id(self) -> str:
        return ID + self.name


def effective(name: str, choice: bool | None) -> bool:
    return name in DEFAULT_ON if choice is None else bool(choice)


def valid(choice) -> bool | None:
    if choice is None or isinstance(choice, bool):
        return choice
    raise ValueError(f"npx_skills is true, false or null, not {choice!r}")


# ------------------------------------------------------------------ folders

def global_folder() -> Path:
    return Path.home() / FOLDER


def project() -> Path:
    return Path.cwd().resolve()


def _trust_file() -> Path:
    from toolboxv2 import get_app
    return Path(get_app().data_dir) / "npx_skills_projects.json"


def _trusted() -> list[str]:
    try:
        found = json.loads(_trust_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [p for p in found if isinstance(p, str)] if isinstance(found, list) else []


def is_trusted(folder: Path | None = None) -> bool:
    return str(folder or project()) in _trusted()


def trust(folder: Path | None = None, yes: bool = True) -> Path:
    """Remember that the skills of this project may instruct the agents (or no longer may)."""
    from toolboxv2.tb_manifest._fileio import atomic_write_text
    folder = Path(folder or project()).resolve()
    rest = [p for p in _trusted() if p != str(folder)]
    path = _trust_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(rest + [str(folder)] * yes, indent=2, ensure_ascii=False))
    return folder


# ------------------------------------------------------------------ reading

_parsed: dict[Path, tuple] = {}     # SKILL.md -> ((mtime, size), (name, description) or None)


def _parse(path: Path):
    """(metadata, text) or (None, None)."""
    from toolboxv2.mods.isaa.base.Agent.skills import SkillIOAnthropicFormat
    return SkillIOAnthropicFormat(None).parse_skill_md(path)


def _line(text, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _scan(folder: Path, scope: str) -> dict[str, Found]:
    found = {}
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return found
    for entry in entries:
        md = entry / "SKILL.md"
        try:
            stat = md.stat()
        except OSError:
            continue
        stamp = (stat.st_mtime_ns, stat.st_size)
        if _parsed.get(md, (None,))[0] != stamp:
            meta, _ = _parse(md)
            _parsed[md] = (stamp, meta and (_line(meta.name, 64), _line(meta.description, DESCRIPTION_CHARS)))
        if known := _parsed[md][1]:
            found.setdefault(known[0], Found(*known, entry.resolve(), scope))
    return found


def waiting() -> list[Found]:
    """Skills of this project that nobody trusted yet."""
    here = project()
    if (here / FOLDER).resolve() == global_folder().resolve() or is_trusted(here):
        return []
    return list(_scan(here / FOLDER, "project").values())


def installed() -> list[Found]:
    """What the disk has now, for an agent with the switch on."""
    here = project()
    found = _scan(global_folder(), "global")
    if (here / FOLDER).resolve() != global_folder().resolve() and is_trusted(here):
        found |= _scan(here / FOLDER, "project")
    return sorted(found.values(), key=lambda s: s.name)


# ------------------------------------------------------------------ agent

def skills_of(agent) -> list[Found]:
    return installed() if getattr(agent, "npx_skills", False) is True else []


def _block(skills: list[Found]) -> str:
    if not skills:
        return ""
    lines, size = [HEAD], 0
    for skill in skills:
        line = f"- {skill.name}: {skill.description}"
        if size + len(line) > INDEX_CHARS:       # the name alone still leads to it
            line = f"- {skill.name}"
        size += len(line)
        lines.append(line)
    return "\n".join(lines)


def sync(agent) -> None:
    """Read the folders again. Called by the switch and at the start of every run; the prompt stays the same in a run."""
    block = _block(skills_of(agent))
    if block == getattr(agent, "_npx_skills_block", ""):
        return
    agent._npx_skills_block = block
    for hook in getattr(agent, "_npx_skills_listeners", None) or []:
        hook()


def on_change(agent, hook) -> None:
    """``hook()`` when the list changed; the page engine rebuilds its static prompt then."""
    if getattr(agent, "_npx_skills_listeners", None) is None:
        agent._npx_skills_listeners = []
    agent._npx_skills_listeners.append(hook)


def prompt_block(agent) -> str:
    """'' when switched off or nothing is installed."""
    block = getattr(agent, "_npx_skills_block", "")
    return block if isinstance(block, str) else ""


def _mount(vfs, skill: Found) -> str | None:
    """The folder read-only in the VFS of this session; None if it has none or refuses."""
    path = f"{VFS_ROOT}/{skill.folder.name}"
    try:
        old = vfs.mounts.get(path)
        if old is not None and old.local_path != str(skill.folder):      # same name, now from the other scope
            vfs.unmount(path, save_changes=False)
            old = None
        if old is not None:
            vfs.refresh_mount(path)
            return path
        return path if vfs.mount(str(skill.folder), path, readonly=True, auto_sync=False, poll=False).get("success") else None
    except Exception:
        return None


def load(agent, name: str, session=None):
    """The skill (by name or id) as a Skill with its text and where its files are; None if there is none."""
    wanted = str(name).strip().lower()
    skill = next((s for s in skills_of(agent) if wanted in (s.name.lower(), s.id.lower())), None)
    if skill is None:
        return None
    from toolboxv2.mods.isaa.base.Agent.skills import Skill
    meta, text = _parse(skill.folder / "SKILL.md")
    if meta is None:
        return None
    files = sorted(p.relative_to(skill.folder).as_posix() for p in skill.folder.rglob("*")
                   if p.is_file() and p.name != "SKILL.md" and ".git" not in p.parts)
    if files:
        vfs = getattr(session, "vfs", None)
        mounted = _mount(vfs, skill) if vfs is not None else None
        places = ([f"vfs:{mounted} (read-only)"] if mounted else []) + [f"{skill.folder} on the host"]
        more = f" … and {len(files) - FILES_LISTED} more" if len(files) > FILES_LISTED else ""
        text = (f"[Relative paths below belong to the folder of this skill: {', '.join(places)}. "
                f"Files: {', '.join(files[:FILES_LISTED])}{more}]\n\n{text}")
    return Skill(id=skill.id, name=skill.name, triggers=[], instruction=text, description=skill.description, source="npx")
