# -*- coding: utf-8 -*-
"""Omni-Spur der icli2: Omni arbeitet in einer eigenen Kind-Session '<session>__omni' mit dem VFS der
Chat-Session (gleiche Dateien, eigene Historie) und uebergibt beim Ein- und Ausschalten.

Uebergabe rein (open):  RUN-SUMMARY-Eintraege der Chat-Session (laufen ohnehin am Ende jedes Laufs)
                        + kurze Blitz/Fast-Zusammenfassung des restlichen Verlaufs (inkrementell, gecacht)
                        -> Kontext-Block fuer Omnis System-Prompt.
Uebergabe raus (close): Revisionsdatei /global/.memory/omni/<agent>/<session>/rev-NNNN.md (Gespraech, Auftraege,
                        Ergebnisse) + EINE Nachricht in die Chat-Session mit Zusammenfassung und Link darauf.
Auftraege:              Bericht je Auftrag in /omni/jobs/<job>.md im gemeinsamen VFS.

Alles hier ist duck-typed (agent.session_manager, session.vfs/add_message/get_history), damit es ohne
echte isaa testbar ist. Fehler beim Schreiben werden protokolliert, nie geworfen: die Sprache darf daran
nicht haengen."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Callable, Optional

logger = logging.getLogger("icli2.omni")

OMNI_SUFFIX = "__omni"
REV_ROOT = "/global/.memory/omni"
JOBS_DIR = "/omni/jobs"
RUN_SUMMARY = "RUN SUMMARY"
KEEP_RUNS = 6            # so viele RUN SUMMARYs gehen woertlich in den Kontext
TAIL = 6                 # so viele letzte Nachrichten gehen woertlich in den Kontext
CLIP = 600


def child_id(session: str) -> str:
    return session if session.endswith(OMNI_SUFFIX) else session + OMNI_SUFFIX


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "default")) or "default"


def rev_dir(agent: str, session: str) -> str:
    return f"{REV_ROOT}/{_safe(agent)}/{_safe(session)}"


def _clip(text: Any, n: int = CLIP) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _content(msg: dict) -> str:
    c = msg.get("content", "")
    if isinstance(c, list):                              # multimodal: nur Textteile
        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return str(c or "")


async def quick_text(agent: Any, system: str, user: str, max_tokens: int = 400) -> str:
    """Schnelle Zusammenfassung: Blitz-Modell (BLITZMODEL), sonst das Fast-Modell des Agenten."""
    models = [os.getenv("BLITZMODEL") or None, None]
    for model in dict.fromkeys(models):
        try:
            kw = {"model": model} if model else {}
            out = await agent.a_run_llm_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                model_preference="fast", with_context=False, stream=False, max_tokens=max_tokens,
                temperature=0.2, task_id="omni_handover", **kw)
            if out and str(out).strip():
                return str(out).strip()
        except Exception as e:  # noqa: BLE001 - naechstes Modell
            logger.info("omni handover summary via %s failed: %s", model or "fast", e)
    return ""


class OmniTrack:
    """Eine Omni-Sitzung auf einer Chat-Session. Lebenszyklus: open() -> ... -> close()."""

    def __init__(self, agent: Any, agent_name: str, session: str,
                 summarize: Optional[Callable[[str, str], Any]] = None):
        self.agent, self.agent_name, self.session = agent, agent_name, session
        self.child = child_id(session)
        self.summarize = summarize or (lambda system, user: quick_text(agent, system, user))
        self.turns: list[dict] = []                      # {"role": user|assistant, "text", "t"}
        self.jobs: dict[str, dict] = {}                  # job_id -> {"brief", "status", "result", "report"}
        self.started = datetime.now()
        self.context = ""
        self.open_events: list[str] = []                 # [EVENT]s, die Omni nicht mehr besprochen hat
        self.parent = None
        self.vfs = None

    # ---------- Sessions ----------
    async def _sessions(self):
        sm = self.agent.session_manager
        parent = await sm.get_or_create(self.session)
        child = await sm.get_or_create(self.child)
        share = getattr(child, "share_vfs_from", None)
        if share is not None and getattr(child, "vfs", None) is not parent.vfs:
            share(parent)                                # vor init_session_tools: gleiches VFS
        return parent, child

    # ---------- Uebergabe rein ----------
    async def open(self) -> str:
        """Kind-Session vorbereiten, Kontext der Chat-Session als Text fuer Omnis System-Prompt bauen."""
        self.parent, _child = await self._sessions()
        self.vfs = getattr(self.parent, "vfs", None)
        history = list(self.parent.get_history() or [])
        runs = [_content(m) for m in history if _content(m).startswith(RUN_SUMMARY)]
        rest = [m for m in history if not _content(m).startswith(RUN_SUMMARY)]
        summary = await self._history_summary(rest)
        last_rev = self._read(f"{rev_dir(self.agent_name, self.session)}/last.json")
        parts = [f"[HANDOVER IN — text session '{self.session}' of agent '{self.agent_name}', "
                 f"{len(history)} messages. You take over by voice; this is what happened before.]"]
        if summary:
            parts.append("Session summary:\n" + summary)
        if runs:
            parts.append("Recent runs (newest last):\n" + "\n".join(
                "- " + _clip(r, 400) for r in runs[-KEEP_RUNS:]))
        tail = [m for m in rest if m.get("role") in ("user", "assistant")][-TAIL:]
        if tail:
            parts.append("Last messages:\n" + "\n".join(
                f"- {m.get('role')}: {_clip(_content(m), 300)}" for m in tail))
        if isinstance(last_rev, dict) and last_rev.get("path"):
            parts.append(f"Your previous voice session: {last_rev.get('summary', '')} "
                         f"(details: {last_rev['path']})")
        if len(parts) == 1:
            parts.append("The session is empty — nothing happened before.")
        self.context = "\n\n".join(parts)
        return self.context

    async def _history_summary(self, rest: list[dict]) -> str:
        """Verlauf ohne RUN SUMMARYs zusammenfassen - inkrementell: nur Neues seit dem letzten Cache."""
        msgs = [m for m in rest if m.get("role") in ("user", "assistant") and _content(m).strip()]
        if len(msgs) <= TAIL:
            return ""                                    # steht ohnehin woertlich drin
        path = f"{rev_dir(self.agent_name, self.session)}/context.json"
        cache = self._read(path)
        cache = cache if isinstance(cache, dict) else {}
        done = int(cache.get("n", 0) or 0)
        old = str(cache.get("summary", "") or "")
        body = msgs[:-TAIL]                              # der Schwanz steht woertlich drin
        if done >= len(body) and old:
            return old
        new = body[done:] if old else body
        text = "\n".join(f"{m.get('role')}: {_clip(_content(m), 500)}" for m in new[-60:])
        summary = await self.summarize(
            "Summarize this chat between a user and an AI agent for a voice assistant that takes over. "
            "Keep goals, decisions, files/paths, open questions and unfinished work. Max 8 short lines. "
            "Only facts from the text, no assumptions. No preamble.",
            (f"Previous summary:\n{old}\n\nNew messages:\n" if old else "Messages:\n") + text)
        if not summary:
            return old
        self._write(path, json.dumps({"n": len(body), "summary": summary, "t": time.time()},
                                     ensure_ascii=False))
        return summary

    # ---------- waehrend der Sitzung ----------
    def said(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if text:
            self.turns.append({"role": role, "text": text, "t": time.time()})

    def job_started(self, job_id: str, brief: str) -> None:
        self.jobs[job_id] = {"brief": brief, "status": "running", "result": "", "report": "",
                             "started": time.time()}

    def job_done(self, job_id: str, status: str, result: str) -> str:
        """Bericht in /omni/jobs/<job>.md (gemeinsames VFS) schreiben; liefert den Pfad."""
        job = self.jobs.setdefault(job_id, {"brief": "", "started": time.time()})
        job.update(status=status, result=str(result or ""))
        path = f"{JOBS_DIR}/{_safe(job_id)}.md"
        took = time.time() - float(job.get("started") or time.time())
        body = (f"# Omni job {job_id}\n\n- status: {status}\n- session: {self.child}\n"
                f"- duration: {took:.0f}s\n\n## Brief\n\n{job.get('brief', '')}\n\n## Result\n\n{result or '(none)'}\n")
        if self._write(path, body):
            job["report"] = path
        return job.get("report", "")

    # ---------- Uebergabe raus ----------
    async def close(self) -> str:
        """Revisionsdatei schreiben + eine Uebergabe-Nachricht in die Chat-Session. Liefert den Rev-Pfad
        ('' wenn nichts passiert ist)."""
        if not self.turns and not self.jobs and not self.open_events:
            return ""
        base = rev_dir(self.agent_name, self.session)
        last = self._read(f"{base}/last.json")
        n = int(last.get("n", 0)) + 1 if isinstance(last, dict) else 1
        path = f"{base}/rev-{n:04d}.md"
        summary = await self._handover_summary()
        ended = datetime.now()
        lines = [f"# Omni voice session rev-{n:04d}", "",
                 f"- agent: {self.agent_name}", f"- session: {self.session} (voice track: {self.child})",
                 f"- time: {self.started:%Y-%m-%d %H:%M} – {ended:%H:%M}", "", "## Summary", "", summary, ""]
        if self.jobs:
            lines += ["## Jobs", ""]
            for jid, j in self.jobs.items():
                lines.append(f"- {jid} [{j.get('status')}] {_clip(j.get('brief'), 300)}"
                             + (f" -> report {j['report']}" if j.get("report") else ""))
                if j.get("result"):
                    lines.append(f"  result: {_clip(j['result'], 800)}")
            lines.append("")
        if self.open_events:
            lines += ["## Open events (not discussed with the user)", ""]
            lines += [f"- {_clip(e, 600)}" for e in self.open_events] + [""]
        if self.turns:
            lines += ["## Conversation", ""]
            lines += [f"- {t['role']}: {t['text']}" for t in self.turns]
        if not self._write(path, "\n".join(lines) + "\n"):
            path = ""
        self._write(f"{base}/last.json", json.dumps(
            {"n": n, "path": path, "summary": _clip(summary, 300), "t": time.time()}, ensure_ascii=False))
        if self.parent is not None:
            note = (f"OMNI HANDOVER [rev-{n:04d}]: {summary}"
                    + (f"\nDetails (conversation, jobs, results): {path}" if path else ""))
            try:
                await self.parent.add_message({"role": "assistant", "content": note},
                                              direct=True, type="omni_handover")
            except TypeError:
                await self.parent.add_message({"role": "assistant", "content": note})
            except Exception as e:  # noqa: BLE001
                logger.warning("omni handover message failed: %s", e)
        return path

    async def _handover_summary(self) -> str:
        jobs = "\n".join(f"- job {jid} [{j.get('status')}]: {_clip(j.get('brief'), 200)} => "
                         f"{_clip(j.get('result'), 300)}" for jid, j in self.jobs.items())
        talk = "\n".join(f"{t['role']}: {_clip(t['text'], 300)}" for t in self.turns[-40:])
        events = "\n".join(f"- {_clip(e, 300)}" for e in self.open_events)
        out = await self.summarize(
            "Write a handover note for the text agent of this session about a voice conversation that just "
            "ended: what the user wanted, what was delegated and its outcome, open questions. "
            "Max 4 short sentences, only facts from the input. No preamble.",
            f"Jobs:\n{jobs or '(none)'}\n\nOpen events:\n{events or '(none)'}\n\nConversation:\n{talk or '(none)'}")
        if out:
            return out
        wants = "; ".join(_clip(t["text"], 120) for t in self.turns if t["role"] == "user")[-500:]
        done = "; ".join(f"{jid} {j.get('status')}" for jid, j in self.jobs.items())
        return f"User said: {wants or '-'}. Jobs: {done or 'none'}."

    # ---------- VFS ----------
    def _write(self, path: str, content: str) -> bool:
        if self.vfs is None:
            return False
        try:
            parent = path.rsplit("/", 1)[0]
            if parent and hasattr(self.vfs, "mkdir"):
                try:
                    self.vfs.mkdir(parent, parents=True)
                except Exception:  # noqa: BLE001 - existiert schon / Shared-Store legt selbst an
                    pass
            res = self.vfs.write(path, content)
            if isinstance(res, dict) and not res.get("success", True):
                res = self.vfs.create(path, content) if hasattr(self.vfs, "create") else res
            ok = not isinstance(res, dict) or bool(res.get("success", True))
            if not ok:
                logger.warning("omni: write %s failed: %s", path, res.get("error"))
            return ok
        except Exception as e:  # noqa: BLE001
            logger.warning("omni: write %s failed: %s", path, e)
            return False

    def _read(self, path: str) -> Any:
        if self.vfs is None:
            return None
        try:
            res = self.vfs.read(path)
            text = res.get("content") if isinstance(res, dict) else res
            if isinstance(res, dict) and not res.get("success", True):
                return None
            return json.loads(text) if text else None
        except Exception:  # noqa: BLE001
            return None


# ───────────────────────── Prompt ─────────────────────────
LANGUAGE_AUTO = ("Answer in the language of the user's last utterance (German in -> German out, English in -> "
                 "English out). [EVENT] messages and tool results do not change the language.")

OMNI_PROMPT = """You are the voice interface of agent '{agent}' for the text session '{session}'.
You are a lightweight voice adapter: you listen, understand, ask, delegate, watch and report.
You never do the work yourself — a stronger agent does it in the background.

LANGUAGE
- {language}

VOICE
- Short, natural spoken sentences. No markdown, lists, code or symbols read aloud.
- Say only what the user said, what is in this prompt, or what a tool returned. Never invent facts, names, paths or numbers.

NO ASSUMPTIONS
- Do not assume and do not fill gaps. If a detail the task needs is missing or ambiguous (which file, which goal, which option), ask.
- Ask only when it is needed: one short question at a time. Never ask about what the user already said or what a tool already showed.

WORKFLOW — always in this order
1 LISTEN: let the user finish.
2 UNDERSTAND: work out goal, target (files, places), constraints and what "done" means. To learn what EXISTS, use chat_history, chat_executions, file_tree, file_peek and world_model_get — to understand, never to guess.
3 ASK: if something from step 2 is still open, ask (see NO ASSUMPTIONS).
4 CONFIRM: before work that changes files or systems or takes long, say in one sentence what you will hand over and wait for a yes. Pure lookups need no confirmation.
5 DELEGATE: call delegate(brief) ONCE with a complete brief (see BRIEF). Then say in one short sentence that it is running.
6 WATCH: stay available for the user. You are told when a job finishes or a run needs input. agent_status shows what runs.
7 REVIEW: when a job ends, check its result (agent_result, or its report file with file_peek) against the brief before you speak. If something is missing, say what, and offer a follow-up delegation.
8 REPORT: tell the outcome in one or two sentences; details only when asked.

BRIEF — how to write delegate(brief)
The worker does not hear this conversation; the brief is all it gets. Write these lines:
GOAL: one sentence — what must be true afterwards.
CONTEXT: what the user said that matters, and earlier work it builds on (paths, run results).
WHERE: exact files, folders, URLs or systems — as known from the user or a tool.
CONSTRAINTS: what must not change, limits, style the user named.
DONE WHEN: how the worker can check it is finished.
REPORT: what the final answer must contain (e.g. changed files and a one-line result).
Every detail in the brief comes from the user or a tool. If a line would need a guess, ask first.

SESSION
- Your jobs run in '{child}', which shares all files with '{session}'. The user sees each job as a run in the chat.
- A report of every job is written to /omni/jobs/<job_id>.md.
- When the voice session ends, a handover with the conversation and the job results goes back to '{session}'.

EVENTS
- Messages that start with [EVENT] come from the system, not from the user. They are delivered only when nobody is speaking.
- A run that asks a question, is paused or failed comes first: tell the user briefly and ask what to do. When the user decides, answer the run with reply(target, text) — never guess the answer yourself.
- A finished job: REVIEW, then REPORT.

WORLD MODEL — the agent's, shared
- Stable facts about the user are shown under [ALWAYS-ON WORLD MODEL]. Refresh with world_model_get(selector).
- When the user states a stable fact about themselves, save it with world_model_edit(selector, value), e.g. 'user.name'. Never save guesses."""


def omni_prompt(agent: str, session: str, language: str = "auto") -> str:
    lang = (language or "auto").strip()
    rule = LANGUAGE_AUTO if lang.lower() in ("", "auto") else f"Always answer in {lang}, whatever language the user speaks."
    return OMNI_PROMPT.format(agent=agent, session=session, child=child_id(session), language=rule)


def run_event(info: dict, *, jobs_by_run: dict | None = None) -> tuple[int, str] | None:
    """Lauf-Ende -> (Prioritaet, [EVENT]-Text) fuer Omni, oder None wenn es Omni nicht betrifft.
    Fragen/Pausen/Fehler (Prioritaet 2) fuer jeden Lauf der Session; ein normales Ende nur, wenn es kein
    eigener Omni-Auftrag ist (die meldet der Job selbst)."""
    status = str(info.get("status") or "")
    answer = str(info.get("answer") or "").strip()
    run = info.get("run", "")
    job = (jobs_by_run or {}).get(run)
    who = f"job {job}" if job else f"run {run} in '{info.get('session')}'"
    if status in ("paused",):
        return 2, f"[EVENT] {who} is paused and waits for input. Last output: {_clip(answer, 400) or '(none)'}"
    if status in ("failed", "limit"):
        why = info.get("error") or ("step limit reached" if status == "limit" else "unknown error")
        return 2, f"[EVENT] {who} {'failed' if status == 'failed' else 'stopped at its step limit'}: {_clip(why, 300)}" \
                  + (f". Partial result: {_clip(answer, 300)}" if answer else "")
    if status == "done" and answer.rstrip().endswith("?"):
        return 2, f"[EVENT] {who} asks: {_clip(answer, 500)}"
    return None
