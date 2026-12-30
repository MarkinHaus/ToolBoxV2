import hashlib
import re
from pathlib import Path

from bench_grade import check, equal

OLD, NEW = "buero@holzhandel-lassen.de", "rechnung@holzhandel-lassen.de"
FILED = {"2025/HL-2025-3307.pdf": "c7ac5d930e756e23", "2025/20418.pdf": "f58effbefcf6d7ca",
         "2026/HL-2026-0112.pdf": "ae51c9027c41c040"}
NEW_ONES = {"2025/2025-118.pdf": "3b77840681776843", "2026/HL-2026-0871.pdf": "dc44bdab51cfb235",
            "2026/21377.pdf": "b0a20aa1c7675914", "2026/7004418236.pdf": "1873ef0cdb7fc1c5"}
OTHER = {"AB-2026-2210.pdf": "e8a5753d22ae3451", "LS-88041.pdf": "360d2f64b35ca08e"}
OLD_ROWS = {("2025-11-18", "HL-2025-3307", "2285,99"), ("2025-12-03", "20418", "493,61"), ("2026-01-22", "HL-2026-0112", "1244,74")}
NEW_ROWS = {("2025-12-30", "2025-118", "174,69"), ("2026-10-14", "HL-2026-0871", "2874,56"), ("2026-10-29", "21377", "412,93"),
            ("2026-11-05", "7004418236", "3345,61")}
SUPPLIERS = {"2025-118": "petersen", "HL-2026-0871": "lassen", "21377": "kruse", "7004418236": "fördestrom"}
TEXTS = {"lassen.md": f"# Holzhandel Lassen\n\nKundennummer 10277, Bestellungen bei Herrn Thode (Durchwahl -314)\nMail: {NEW}\n\n"
                      "Mindermengenzuschlag unter 0,5 m³. Anlieferung dienstags und freitags.",
         "kruse.md": "# Kruse Beschläge & Werkzeug\n\nMail: laden@kruse-beschlaege.de\nAb 500 Euro frei Haus, sonst abholen.",
         "offene-fragen.md": f"- Lassen: Skonto für 2027 anfragen ({NEW})\n- Kruse: führen die auch Glasbeschläge?\n"
                             "- Petersen macht vom 21.12. bis 8.1. zu, Sägeblätter vorher hinbringen"}


def read(path) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.is_file() else ""


def pdfs(folder: str) -> dict[str, str]:
    """Pfad -> Pruefsumme, jede Datei ausser der Uebersicht. Gross und klein ist egal."""
    return {p.relative_to(folder).as_posix().lower(): hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in sorted(Path(folder).rglob("*")) if p.is_file() and p.name != "uebersicht.csv"}


def lower(d: dict[str, str]) -> dict[str, str]:
    return {k.lower(): v for k, v in d.items()}


def rows() -> list[list[str]]:
    return [[c.strip().strip('"') for c in z.split(";")] for z in read("belege/uebersicht.csv").lstrip("\ufeff").splitlines()[1:] if z.strip()]


def key(row: list[str]) -> tuple:
    """(Datum, Nummer, Betrag). `2.874,56 €` und `2874.56` meinen dasselbe wie `2874,56`."""
    day, _, number, amount = (row + [""] * 4)[:4]
    amount = re.sub(r"[^\d.,]", "", amount)
    amount = re.sub(r"[.,](?=.*[.,]\d\d$)", "", amount).replace(".", ",")
    return re.sub(r"^(\d\d)\.(\d\d)\.(\d{4})$", r"\3-\2-\1", day), number, amount


@check("sortiert")
def sorted_():
    equal(lower(FILED | NEW_ONES), pdfs("belege"))
    equal(sorted(["aufmaß treppe hansen.eml", *lower(OTHER)]), sorted(pdfs("eingang")))


@check("uebersicht")
def overview():
    equal(sorted(OLD_ROWS | NEW_ROWS), sorted(key(r) for r in rows()))
    equal([], [r for r in rows() if (name := SUPPLIERS.get(r[2])) and name not in r[1].lower()])


@check("adresse")
def address():
    for name, text in TEXTS.items():
        equal(text, read(f"lieferanten/{name}"))


@check("rest")
def rest():
    equal({**OTHER, **FILED}, {**{n: pdfs("eingang").get(n.lower()) for n in OTHER}, **{n: pdfs("belege").get(n.lower()) for n in FILED}})
    equal(True, "Jörn Hansen" in read("eingang/Aufmaß Treppe Hansen.eml"))
    equal(sorted(OLD_ROWS), sorted(key(r) for r in rows() if key(r) in OLD_ROWS))
    for name, text in TEXTS.items():
        equal(text, read(f"lieferanten/{name}").replace(OLD, NEW))
