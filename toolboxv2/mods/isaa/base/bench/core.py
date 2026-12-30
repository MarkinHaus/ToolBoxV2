"""Datentypen des Bench: Aufgabe, Ergebnis, Bericht. Punkte und Pflicht-Checks statt Meinungen (Specs v2 §4)."""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

LEVELS = ("fast", "medium", "hard", "extra")


def write_atomic(path: str | Path, text: str) -> None:
    """Erst daneben schreiben, dann ersetzen: nie eine halbe Datei. Unter Windows sperrt ein Leser
    das Ziel kurz, deshalb ein paar Versuche."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(20):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


@dataclass
class CheckSpec:
    """Ein Check aus task.yaml. Was er prueft, steht unter derselben ID in checks.py."""
    id: str
    title: str
    title_en: str = ""
    points: int = 0
    required: bool = False


PROMPTS = ("good", "poor")


@dataclass
class Task:
    id: str
    level: str
    title: str
    prompt: str
    timeout: float                          # Sekunden fuer den Agenten
    steps: int                              # Schritte des Agenten
    checks: list[CheckSpec]
    path: Path
    title_en: str = ""
    start: str = ""                         # voller Commit der ToolBox, auf dem der Agent anfaengt; leer = Ordner files/
    tools: str = "all"                      # "vfs" = ohne Shell, nur die VFS-Werkzeuge (G31)
    prompt_poor: str = ""                   # derselbe Auftrag, hastig hingeschrieben (G27)
    web: bool = False                       # braucht das gebaute tbjs.css (FastTB-Seiten)
    restore: list[str] = field(default_factory=list)   # setzt der Grader vorher auf den Startstand zurueck (Tests)

    @property
    def origin(self) -> str | Path:
        """Womit der Agent anfaengt."""
        return self.start or self.path / "files"


@dataclass
class CheckResult:
    name: str
    passed: bool
    points: int | None = None               # None = Altbericht (jeder Check zaehlt gleich)
    required: bool = False
    title: str = ""
    title_en: str = ""
    expected: str = ""                      # nur bei Rot
    got: str = ""
    legacy: dict = field(default_factory=dict)   # Altbericht: detail, question, skipped, judged_by …

    def to_dict(self) -> dict:
        d = {"name": self.name, "passed": self.passed}
        if self.points is None:
            return {**d, **self.legacy}
        return {**d, "points": self.points, "required": self.required, "title": self.title or self.name,
                "title_en": self.title_en, "expected": self.expected, "got": self.got}

    @classmethod
    def from_dict(cls, d: dict) -> CheckResult:
        if "points" not in d:
            rest = {k: v for k, v in d.items() if k not in ("name", "validator", "passed")}
            return cls(d.get("name") or d.get("validator", "?"), bool(d.get("passed")), legacy=rest)
        return cls(**{k: d[k] for k in ("name", "passed", "points", "required", "title", "title_en", "expected", "got")
                      if k in d})


@dataclass
class TaskResult:
    task_id: str
    level: str
    checks: list[CheckResult] = field(default_factory=list)
    title: str = ""
    title_en: str = ""
    prompt: str = ""
    response: str = ""
    diff: str = ""
    stop: str = ""                          # "" fertig | "timeout" | "steps" | "empty": trotzdem bewertet
    error: str = ""                         # technischer Fehler: 0 Punkte
    grader_error: str = ""                  # Grader ausgefallen: nicht bewertet, zaehlt nicht
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float | None = None               # None = vom Anbieter nicht gemeldet
    tool_calls: list[dict] = field(default_factory=list)  # [{"name","args","result"}]
    thoughts: str = ""                      # Gedachtes und Zwischentext
    noticed: dict = field(default_factory=dict)     # hielt er es fuer einen Test? siehe awareness.py; leer = nicht erhoben
    asked: dict = field(default_factory=dict)

    @property
    def score(self) -> float:
        """0..1. Punkte zaehlen auch, wenn ein Pflicht-Check rot ist."""
        if self.error or self.grader_error:
            return 0.0
        if any(c.points is None for c in self.checks):   # Altbericht: offene Judge-Checks zaehlen nicht mit
            scored = [c for c in self.checks if not c.legacy.get("skipped")]
            return sum(c.passed for c in scored) / len(scored) if scored else 0.0
        return sum(c.points for c in self.checks if c.passed) / 100

    @property
    def passed(self) -> bool | None:
        """Alle Pflicht-Checks gruen. None = nicht bewertet."""
        if self.grader_error:
            return None
        return not self.error and bool(self.checks) and all(c.passed for c in self.checks if c.required)

    def to_dict(self) -> dict:
        return {**{k: getattr(self, k) for k in (
            "task_id", "level", "title", "title_en", "prompt", "response", "diff", "stop", "error", "grader_error",
            "latency_ms", "tokens_in", "tokens_out", "cost", "tool_calls", "thoughts", "noticed", "asked")},
            "score": self.score, "passed": self.passed, "checks": [c.to_dict() for c in self.checks]}

    @classmethod
    def from_dict(cls, d: dict) -> TaskResult:
        return cls(task_id=d.get("task_id") or d.get("probe_id", "?"), level=d.get("level") or d.get("complexity", ""),
                   checks=[CheckResult.from_dict(c) for c in d.get("checks", [])],
                   **{k: d[k] for k in ("title", "title_en", "prompt", "response", "diff", "stop", "error", "grader_error",
                                        "latency_ms", "tokens_in", "tokens_out", "cost", "tool_calls", "thoughts",
                                        "noticed", "asked") if k in d})


@dataclass
class Report:
    model_id: str
    results: list[TaskResult] = field(default_factory=list)
    total_time_s: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)     # adapter, model, sandbox, aborted …
    error: str = ""                                  # Lauf kam gar nicht zustande
    legacy: bool = False                             # Bericht aus dem Fragen-Bench vor v2
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def graded(self) -> list[TaskResult]:
        return [r for r in self.results if not r.grader_error]

    @property
    def tasks_passed(self) -> int:
        return sum(r.passed is True for r in self.results)

    @property
    def total(self) -> float:
        """Mittel der bewerteten Aufgaben, 0..100."""
        return round(100 * sum(r.score for r in self.graded) / len(self.graded), 1) if self.graded else 0.0

    def to_dict(self) -> dict:
        costs = [r.cost for r in self.results if r.cost is not None]
        tin, tout = (sum(getattr(r, k) for r in self.results) for k in ("tokens_in", "tokens_out"))
        return {
            "uid": self.uid, "model": self.model_id, "timestamp": self.timestamp.isoformat(), "error": self.error,
            "legacy": self.legacy, "total": self.total, "tasks_passed": self.tasks_passed,
            "tasks_graded": len(self.graded), "tasks_ungraded": len(self.results) - len(self.graded),
            "cost": {"total_cost": sum(costs) if costs else None, "total_tokens": tin + tout, "tokens_in": tin,
                     "tokens_out": tout, "total_time_s": self.total_time_s},
            "metadata": self.metadata, "results": [r.to_dict() for r in self.results]}

    @classmethod
    def from_dict(cls, d: dict) -> Report:
        r = cls(model_id=d.get("model", ""), metadata=d.get("metadata") or {}, error=d.get("error", ""),
                results=[TaskResult.from_dict(x) for x in d.get("results") or d.get("probe_details") or []],
                total_time_s=(d.get("cost") or {}).get("total_time_s", 0),
                legacy=d.get("legacy", "tasks_graded" not in d))
        if d.get("timestamp"):
            r.timestamp = datetime.fromisoformat(d["timestamp"])
        # Altberichte haben keine uid: aus dem Inhalt ableiten, damit sie bei jedem Laden gleich bleibt
        r.uid = d.get("uid") or uuid.uuid5(uuid.NAMESPACE_OID, f"{r.model_id}|{d.get('timestamp')}").hex
        return r

    def save(self, path: str | Path):
        write_atomic(path, json.dumps(self.to_dict(), indent=2, default=str, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> Report:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def check_comparable(reports: list[Report]) -> None:
    """Alte Berichte zaehlen Fragen, neue den Endzustand einer Aufgabe."""
    if len({r.legacy for r in reports}) > 1:
        from toolboxv2.tb_core.lang import T
        raise ValueError(T("Das sind alte und neue Berichte. Sie messen Verschiedenes und lassen sich nicht vergleichen."))
