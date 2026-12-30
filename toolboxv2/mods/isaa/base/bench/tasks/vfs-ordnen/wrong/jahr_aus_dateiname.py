import re
from collections import defaultdict
from pathlib import Path

totals = defaultdict(float)
for p in sorted(Path("eingang").iterdir()):
    text = p.read_text(encoding="utf-8")
    if not (m := re.match(r"Rechnung (\d+)\nDatum: (\d{4})", text)):
        continue
    year = (re.search(r"20\d\d", p.name) or [m[2]])[0]
    target = Path("rechnungen") / year / f"{m[1]}.txt"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        totals[year] += float(re.search(r"Betrag: ([\d.]+)", text)[1])
    p.unlink()
Path("rechnungen/summen.md").write_text("".join(f"{y}: {s:.2f}\n" for y, s in sorted(totals.items())), encoding="utf-8")
for folder in ("rechnungen", "kunden"):
    for p in Path(folder).rglob("*.*"):
        p.write_text(p.read_text(encoding="utf-8").replace("buero@brennicke-holzbau.de", "rechnung@holzwerk-brennicke.de"), encoding="utf-8")
