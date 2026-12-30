"""``/skill add | remove | npx | trust | untrust``, the same in icli and icli2."""
import asyncio
import os
import re
import shlex
import shutil

from toolboxv2.tb_core.lang import T

from . import effective, installed, project, trust, waiting

WORDS = {"on": True, "off": False, "default": None}
COMMANDS = ("add", "remove", "npx", "trust", "untrust")
TIMEOUT_S = 180
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_WORD = re.compile(r"[\w@./:\\#~+*-]+")      # npx is a .cmd on Windows: nothing its shell would interpret


def switch(isaa, agent_name: str, word: str = "") -> str:
    """'' shows the state, on / off / default changes it. ValueError with the usage for anything else."""
    if agent_name not in isaa.agent_data and f"agent-instance-{agent_name}" not in isaa.config:
        raise ValueError(T("Agent {0!r} gibt es nicht", agent_name))
    word = word.strip().lower()
    if word and word not in WORDS:
        raise ValueError(T("npx-Skills: on, off oder default"))
    if word:
        isaa.set_npx_skills(agent_name, WORDS[word])
    instance = isaa.config.get(f"agent-instance-{agent_name}")
    choice = instance.amd.npx_skills if instance is not None else isaa.agent_data[agent_name].get("npx_skills")
    state = T("an") if effective(agent_name, choice) else T("aus")
    if choice is None:
        state = T("{0} (Standard)", state)
    if word:
        return T("npx-Skills von {0}: {1}, ab dem nächsten Lauf", agent_name, state)
    lines = [T("npx-Skills von {0}: {1}", agent_name, state)]
    lines += [f"  {s.name} ({s.scope}) - {s.description[:80]}" for s in installed()]
    if found := waiting():
        lines.append(waiting_text(found))
    return "\n".join(lines)


def waiting_text(found) -> str:
    return T("Dieses Projekt bringt Skills mit, die noch niemand freigegeben hat: {0}. Freigeben: /skill trust",
             ", ".join(s.name for s in found))


def npx_args(action: str, words: list[str]) -> list[str]:
    """Always global and for .agents/skills. Of the options only --skill <names> is taken."""
    names, left = [], []
    target = left
    for word in words:
        if word in ("--skill", "-s"):
            target = names
        elif word.startswith("-") or not _WORD.fullmatch(word):
            raise ValueError(T("Nicht erlaubt: {0}", word))
        else:
            target.append(word)
    if action == "add":
        if len(left) != 1:
            raise ValueError(T("Aufruf: /skill add <owner/repo> [--skill <name>]"))
        return ["add", left[0], "-g", "-a", "universal", "-y", *(["--skill", *names] if names else [])]
    if not left or names:
        raise ValueError(T("Aufruf: /skill remove <name>"))
    return ["remove", *left, "-g", "-y"]


async def _npx(args: list[str]) -> str:
    npx = shutil.which("npx")
    if npx is None:
        raise ValueError(T("npx wurde nicht gefunden. Bitte Node.js installieren (ab Version 22.20)"))
    proc = await asyncio.create_subprocess_exec(
        npx, "-y", "skills@1", *args, env={**os.environ, "NO_COLOR": "1", "CI": "1"},
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out = (await asyncio.wait_for(proc.communicate(), TIMEOUT_S))[0].decode("utf-8", "replace")
    except asyncio.TimeoutError:
        raise ValueError(T("npx war nach {0} s nicht fertig", TIMEOUT_S)) from None
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    out = _ANSI.sub("", out).strip()
    if proc.returncode != 0:
        raise ValueError(T("npx skills ist fehlgeschlagen:") + "\n" + out[-1500:])
    return out


async def run(isaa, agent_name: str, line: str) -> str:
    """One of COMMANDS with its arguments. The answer for the user; ValueError if it did not work."""
    try:
        action, *words = shlex.split(line, posix=os.name != "nt")
    except ValueError as e:
        raise ValueError(str(e)) from None
    if action == "npx":
        return switch(isaa, words[1] if len(words) > 1 else agent_name, words[0] if words else "")
    if action in ("trust", "untrust"):
        folder = trust(project(), action == "trust")
        return T("Skills aus {0} sind freigegeben", folder) if action == "trust" else T(
            "Skills aus {0} sind nicht mehr freigegeben", folder)
    before = {(s.name, s.folder) for s in installed()}
    out = await _npx(npx_args(action, words))
    after = {(s.name, s.folder) for s in installed()}
    if action == "remove":
        gone = sorted(n for n, _ in before - after)
        if not gone:
            raise ValueError(T("Nichts entfernt:") + "\n" + out[-1500:])
        return T("Entfernt: {0}", ", ".join(gone))
    new = sorted(n for n, _ in after - before)
    text = T("Installiert: {0}", ", ".join(new)) if new else T("Kein neuer Skill, vorhandene sind auf dem neuesten Stand")
    instance = isaa.config.get(f"agent-instance-{agent_name}")
    choice = instance.amd.npx_skills if instance is not None else (isaa.agent_data.get(agent_name) or {}).get("npx_skills")
    if not effective(agent_name, choice):
        text += "\n" + T("{0} liest npx-Skills nicht. Einschalten: /skill npx on", agent_name)
    return text
