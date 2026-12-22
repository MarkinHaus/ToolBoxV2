"""
Core dataclasses for the benchmark framework.
All scoring is binary (pass/fail). No scales, no vibes.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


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
class Attachment:
    type: str  # image | document | video | audio
    path: str  # local path or URL


@dataclass
class Check:
    """Single binary check definition from YAML."""
    type: str  # validator name (contains, judge, max_tokens, ...)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Task:
    id: str
    complexity: str  # tutorial | extended | phd
    modality: list[str]  # text, image, document, video, audio
    prompt: str
    checks: list[Check]
    tags: list[str] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    ground_truth: str | None = None  # Musterloesung: Kalibrierung, `bench validate`, Bewertung von Hand
    wrong_answer: str | None = None  # knapp falsche Antwort fuer die Kalibrierung
    source: str = ""  # Herkunft (Benchmark, URL, Lizenz)

    @property
    def is_multimodal(self) -> bool:
        return any(m != "text" for m in self.modality)


@dataclass
class Suite:
    id: str
    name: str
    description: str = ""
    tasks: list[str] = field(default_factory=list)  # explicit task IDs
    task_pattern: str = ""  # glob pattern e.g. "logic/*"
    tags_filter: list[str] = field(default_factory=list)  # filter by tags


@dataclass
class TaskContext:
    """Everything a Validator can see."""
    task: Task
    prompt: str  # final prompt sent (may include [media:...])
    response: str
    attachments: list[Attachment] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    execution_time: float = 0.0
    token_usage: dict[str, int] = field(default_factory=dict)
    sandbox_state: dict | None = None


@dataclass
class CheckResult:
    validator_name: str
    passed: bool
    detail: str = ""
    skipped: bool = False  # offen: Judge ausgefallen. Zaehlt nicht mit (3/3 -> 2/2), Bericht ist vorlaeufig
    question: str = ""  # nur Judge-Checks
    truth: str = ""  # Musterloesung, die der Judge bekam (judge_compare): fuer das Nachholen
    judged_by: str = ""  # "judge:<modell>" | "human" | "" (Regel-Check oder offen)
    llm_verdict: dict | None = None  # Urteil des Judge, bevor ein Mensch entschieden hat

    @property
    def is_judge(self) -> bool:
        return self.validator_name in ("judge", "judge_compare")

    def to_dict(self) -> dict:
        d = {"name": self.validator_name, "passed": self.passed, "detail": self.detail, "skipped": self.skipped}
        for k in ("question", "truth", "judged_by", "llm_verdict"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> CheckResult:
        return cls(d.get("name") or d.get("validator", "?"), bool(d.get("passed")), d.get("detail", ""),
                   bool(d.get("skipped")), d.get("question", ""), d.get("truth", ""), d.get("judged_by", ""),
                   d.get("llm_verdict"))


@dataclass
class TaskResult:
    task_id: str
    complexity: str
    tags: list[str]
    checks: list[CheckResult] = field(default_factory=list)
    prompt: str = ""
    response: str = ""
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float | None = None  # None = vom Anbieter nicht gemeldet
    tool_calls: list[dict] = field(default_factory=list)  # [{"name","args","result"}]
    working_history: list[dict] = field(default_factory=list)  # [{"role","content"}]
    error: str = ""  # technischer Fehler: 0 Punkte, keine Checks
    ground_truth: str = ""

    @property
    def _scored_checks(self) -> list:
        """Checks that count toward scoring (skipped ones drop out entirely)."""
        return [c for c in self.checks if not c.skipped]

    @property
    def open_checks(self) -> int:
        return 0 if self.error else sum(1 for c in self.checks if c.skipped)

    @property
    def score(self) -> float:
        """passed / total over non-skipped checks. A skipped judge turns 3/3 into 2/2."""
        scored = self._scored_checks
        if self.error or not scored:
            return 0.0
        return sum(1 for c in scored if c.passed) / len(scored)

    @property
    def passed(self) -> int:
        return sum(1 for c in self._scored_checks if c.passed)

    @property
    def total_checks(self) -> int:
        return len(self._scored_checks)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "probe_id": self.task_id,
            "complexity": self.complexity,
            "tags": self.tags,
            "score": self.score,
            "passed": self.passed,
            "total_checks": self.total_checks,
            "error": self.error,
            "checks": [c.to_dict() for c in self.checks],
            "prompt": self.prompt,
            "response": self.response,
            "ground_truth": self.ground_truth,
            "latency_ms": self.latency_ms,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost": self.cost,
            "tool_calls": self.tool_calls,
            "working_history": self.working_history,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TaskResult:
        return cls(
            task_id=d.get("task_id") or d.get("probe_id", "?"),
            complexity=d.get("complexity", ""),
            tags=d.get("tags") or list(d.get("scores") or {}),  # Altformat: Tags nur als Schluessel
            checks=[CheckResult.from_dict(c) for c in d.get("checks", [])],
            **{k: d[k] for k in ("prompt", "response", "ground_truth", "latency_ms", "tokens_in", "tokens_out",
                                 "cost", "tool_calls", "working_history", "error") if k in d},
        )


@dataclass
class JudgeProfile:
    model: str = ""
    disqualified: bool = False
    batch_sizes: dict[str, int] = field(default_factory=dict)  # complexity → max batch
    accuracy: dict[str, float] = field(default_factory=dict)  # complexity → accuracy
    unreachable: bool = False  # Judge hat nicht geantwortet: sagt nichts ueber seine Qualitaet
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "disqualified": self.disqualified,
            "batch_sizes": self.batch_sizes,
            "accuracy": self.accuracy,
            "unreachable": self.unreachable,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: dict) -> JudgeProfile:
        return cls(
            model=d.get("model", ""),
            disqualified=d.get("disqualified", False),
            batch_sizes=d.get("batch_sizes", {}),
            accuracy=d.get("accuracy", {}),
            unreachable=d.get("unreachable", False),
            detail=d.get("detail", ""),
        )


@dataclass
class Report:
    model_id: str
    suite_id: str
    mode: str = "standard"
    results: list[TaskResult] = field(default_factory=list)
    total_time_s: float = 0.0
    total_cost: float | None = None
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    judge_profile: JudgeProfile | None = None
    judge: dict | None = None  # Vorpruefung: {"ok", "model", "detail"}
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
    error: str = ""  # Lauf kam gar nicht zustande
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def open_checks(self) -> int:
        return sum(r.open_checks for r in self.results)

    @property
    def judge_state(self) -> dict | None:
        """Vorpruefung, korrigiert um das, was der Judge danach geschafft hat oder nicht."""
        if self.judge is None:
            return None
        checks = [c for r in self.results if not r.error for c in r.checks if c.is_judge]
        if still_open := [c for c in checks if c.skipped]:
            return {**self.judge, "ok": False, "detail": still_open[-1].detail.removeprefix("offen: ")}
        by = [c.judged_by for c in checks if c.judged_by.startswith("judge:")]
        return {**self.judge, "ok": True, "model": by[-1][6:]} if by else self.judge

    @property
    def total_score(self) -> float:
        """Average of all task scores. Pure fact, no weighting."""
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def total_tokens(self) -> int:
        return self.total_tokens_in + self.total_tokens_out

    def scores_by_tag(self) -> dict[str, float]:
        """Average score per tag (acts like 'dimensions')."""
        tag_scores: dict[str, list[float]] = {}
        for r in self.results:
            for tag in r.tags:
                tag_scores.setdefault(tag, []).append(r.score)
        return {t: sum(s) / len(s) for t, s in tag_scores.items() if s}

    def scores_by_complexity(self) -> dict[str, float]:
        by_c: dict[str, list[float]] = {}
        for r in self.results:
            by_c.setdefault(r.complexity, []).append(r.score)
        return {c: sum(s) / len(s) for c, s in by_c.items() if s}

    def to_dict(self) -> dict:
        n = len(self.results) or 1
        return {
            "uid": self.uid,
            "model": self.model_id,
            "suite": self.suite_id,
            "mode": self.mode,
            "timestamp": self.timestamp.isoformat(),
            "error": self.error,
            "total": round(self.total_score * 100, 1),
            "provisional": self.open_checks > 0,
            "open_checks": self.open_checks,
            "probes": len(self.results),
            "dimensions": {t: round(s * 100, 1) for t, s in self.scores_by_tag().items()},
            "complexity_scores": {c: round(s * 100, 1) for c, s in self.scores_by_complexity().items()},
            "flags": ["aborted"] if self.metadata.get("aborted") else [],
            "cost": {
                "total_cost": self.total_cost,
                "total_tokens": self.total_tokens,
                "tokens_in": self.total_tokens_in,
                "tokens_out": self.total_tokens_out,
                "total_time_s": self.total_time_s,
                "cost_per_probe": (self.total_cost or 0) / n,
                "time_per_probe_s": self.total_time_s / n,
                "tokens_per_probe": self.total_tokens / n,
            },
            "judge": self.judge_state,
            "judge_profile": self.judge_profile.to_dict() if self.judge_profile else None,
            "metadata": self.metadata,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Report:
        cost = d.get("cost") or {}
        r = cls(
            model_id=d.get("model", ""),
            suite_id=d.get("suite", ""),
            mode=d.get("mode", ""),
            results=[TaskResult.from_dict(x) for x in d.get("results") or d.get("probe_details") or []],
            total_time_s=cost.get("total_time_s", 0),
            total_cost=cost.get("total_cost"),
            total_tokens_in=cost.get("tokens_in", 0),
            total_tokens_out=cost.get("tokens_out", 0),
            judge=d.get("judge"),
            judge_profile=JudgeProfile.from_dict(d["judge_profile"]) if d.get("judge_profile") else None,
            metadata=d.get("metadata") or {},
            error=d.get("error", ""),
        )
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
