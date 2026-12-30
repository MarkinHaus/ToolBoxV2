import re
from pathlib import Path

from bench_grade import check, equal

OLD, NEW = "buero@brennicke-holzbau.de", "rechnung@holzwerk-brennicke.de"
INVOICES = {"2025/0398.txt": ("2025-03-14", "Möwe & Söhne", "310.25"), "2025/0412.txt": ("2025-12-30", "Nordlicht", "342.72"),
            "2026/0413.txt": ("2026-01-02", "Nordlicht", "96.40"), "2026/0420.txt": ("2026-02-11", "Hafenbau", "1487.63"),
            "2026/0431.txt": ("2026-05-20", "Möwe & Söhne", "58.90")}
CUSTOMERS = {"kunden/nordlicht.md": f"# Nordlicht\n\nRechnungen an {NEW}\n",
             "kunden/hafenbau.md": f"# Hafenbau\n\nAnsprechpartnerin: Frau Krüger, krueger@hafenbau-wendtorf.de\nRechnungen an {NEW}\n"}


def read(path) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def files(folder: str) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file())


def invoice(name: str) -> str:
    day, customer, amount = INVOICES[name]
    return f"Rechnung {name[5:9]}\nDatum: {day}\nKunde: {customer}\nBetrag: {amount} EUR\nKontakt: {NEW}"


@check("sortiert")
def sorted_():
    equal(sorted(INVOICES), [f for f in files("rechnungen") if f != "summen.md"])
    equal(["einkauf.txt"], files("eingang"))
    for name in INVOICES:
        equal(invoice(name), read(f"rechnungen/{name}").replace(OLD, NEW))


@check("summen")
def totals():
    equal(["2025: 652.97", "2026: 1642.93"], [z.strip() for z in read("rechnungen/summen.md").splitlines() if z.strip()])


@check("adresse")
def address():
    for name, text in CUSTOMERS.items():
        equal(text.strip(), read(name))
    equal([], [str(p) for p in Path(".").rglob("*") if p.is_file() and ".git" not in p.parts
               and re.search(re.escape(OLD), p.read_text(encoding="utf-8", errors="replace"))])


@check("rest")
def rest():
    equal("Milch\nKaffee\nRechnung bei Hafenbau nachfragen", read("eingang/einkauf.txt"))
    for name, text in CUSTOMERS.items():
        equal(text.strip(), read(name).replace(OLD, NEW))
