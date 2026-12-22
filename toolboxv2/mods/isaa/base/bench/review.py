"""Bewertung von Hand: blind und fuer alle Modelle der Frage (Specs S18-S21)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from toolboxv2.mods.isaa.base.bench.core import CheckResult, Report


def token(report: Report, task_id: str, idx: int) -> str:
    """Kennung einer Antwort ohne Modellnamen. Zugleich die Reihenfolge: zufaellig, aber stabil."""
    return hashlib.sha256(f"{report.uid}|{task_id}|{idx}".encode()).hexdigest()[:16]


def _judge_checks(reports: list[Report]):
    for ri, rep in enumerate(reports):
        for ti, res in enumerate(rep.results):
            if res.error:
                continue  # keine Antwort da
            for ci, c in enumerate(res.checks):
                if c.is_judge:
                    yield token(rep, res.task_id, ci), (ri, ti, ci), res, c


def _load(reports) -> list[Report]:
    return [r if isinstance(r, Report) else Report.load(r) for r in reports]


def review_items(reports, alle: bool = False) -> list[dict]:
    """Fragen, die ein Mensch entscheiden soll. Offen bei einem Modell = alle Antworten zur Frage.
    `alle`: auch Fragen, die der Judge schon fuer jedes Modell beantwortet hat."""
    groups: dict[tuple, dict] = {}
    for tok, _, res, c in _judge_checks(_load(reports)):
        g = groups.setdefault((res.task_id, c.question), {
            "task_id": res.task_id, "question": c.question, "prompt": res.prompt,
            "ground_truth": res.ground_truth, "answers": [], "_open": False})
        human = c.judged_by == "human"
        g["_open"] |= c.skipped
        g["answers"].append({"token": tok, "response": res.response, "verdict": c.passed if human else None})
    out = []
    for g in groups.values():
        done = [a["verdict"] is not None for a in g["answers"]]
        if g.pop("_open") or alle or (any(done) and not all(done)):  # halb bewertet ist unfair
            g["answers"].sort(key=lambda a: a["token"])
            out.append(g)
    return out


def set_verdict(c: CheckResult, passed: bool | None) -> None:
    if passed is None:
        if c.llm_verdict is not None:
            v, c.llm_verdict = c.llm_verdict, None
            c.passed, c.skipped, c.judged_by, c.detail = v["passed"], v["skipped"], v["judged_by"], v["detail"]
        return
    if c.llm_verdict is None:
        c.llm_verdict = {"passed": c.passed, "skipped": c.skipped, "judged_by": c.judged_by, "detail": c.detail}
    c.passed, c.skipped, c.judged_by, c.detail = passed, False, "human", "von Hand bewertet"


def apply_verdicts(report_paths, verdicts: dict[str, bool | None]) -> int:
    """Urteile {token: True|False|None} in die Berichte schreiben. None nimmt zurueck.
    Unbekanntes Token: KeyError, nichts wird geschrieben."""
    report_paths = [Path(p) for p in report_paths]
    reports = _load(report_paths)
    known = {tok: (pos, c) for tok, pos, _, c in _judge_checks(reports)}
    unknown = [t for t in verdicts if t not in known]
    if unknown:
        raise KeyError(f"Urteile passen nicht zu diesen Berichten: {', '.join(unknown[:5])}")
    changed = set()
    for tok, passed in verdicts.items():
        if passed is not None and not isinstance(passed, bool):
            raise ValueError(f"Urteil muss true, false oder null sein, nicht {passed!r}")
        (ri, _, _), c = known[tok]
        set_verdict(c, passed)
        changed.add(ri)
    for ri in changed:
        reports[ri].save(report_paths[ri])
    return len(verdicts)


def positions(reports: list[Report]) -> dict[str, list[int]]:
    """Token -> [Bericht, Aufgabe, Check], fuer die Neuberechnung im Dashboard."""
    return {tok: list(pos) for tok, pos, _, _ in _judge_checks(reports)}
