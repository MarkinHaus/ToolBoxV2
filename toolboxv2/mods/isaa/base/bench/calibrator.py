"""Kalibrierung: Trennt das Judge-Modell richtige von falschen Antworten? Fuer jede Stufe geprueft."""

from __future__ import annotations

from toolboxv2.mods.isaa.base.bench.core import JudgeProfile, Task
from toolboxv2.mods.isaa.base.bench.judge import Judge, build_prompt, judge_models

QUESTION = "Is this response correct and complete?"


def _cases(tasks: list[Task]) -> list[tuple[Task, str, bool]]:
    """Je Aufgabe die Musterloesung (soll: ja) und falsche Antworten (soll: nein)."""
    cases = []
    for i, t in enumerate(tasks):
        cases.append((t, t.ground_truth, True))
        other = tasks[(i + 1) % len(tasks)].ground_truth
        cases.append((t, other if other != t.ground_truth else "I don't know.", False))
        if t.wrong_answer:
            cases.append((t, t.wrong_answer, False))
    return cases


async def calibrate(ground_truth_tasks: list[Task], model: str | None = None,
                    threshold: float = 0.95, on_progress=None) -> JudgeProfile:
    """Prueft genau ein Modell, ohne Rueckfall: `model` oder das erste der Kette (Speed-Modell).
    on_progress(erledigt, gesamt)."""
    tasks = [t for t in ground_truth_tasks if t.ground_truth]
    if not tasks:
        raise ValueError("Keine Aufgabe mit ground_truth: nichts zu kalibrieren")
    model = model or next(iter(judge_models()), "")
    profile = JudgeProfile(model=model)
    if not model:
        profile.unreachable, profile.detail = True, "kein Judge-Modell gesetzt (BLITZMODEL)"
        return profile

    judge = Judge(models=[model])
    hits: dict[str, list[bool]] = {}
    cases = _cases(tasks)
    for i, (task, answer, expected) in enumerate(cases):
        if on_progress:
            on_progress(i, len(cases))
        v = await judge.ask(build_prompt(task.prompt, str(answer), QUESTION))
        if v.answer is None and "unklare Antwort" not in v.detail:
            profile.unreachable, profile.detail = True, v.detail  # halbe Messung waere irrefuehrend
            return profile
        hits.setdefault(task.complexity, []).append(v.answer is expected)
    if on_progress:
        on_progress(len(cases), len(cases))
    profile.accuracy = {c: sum(h) / len(h) for c, h in hits.items()}
    profile.disqualified = any(a < threshold for a in profile.accuracy.values())
    return profile
