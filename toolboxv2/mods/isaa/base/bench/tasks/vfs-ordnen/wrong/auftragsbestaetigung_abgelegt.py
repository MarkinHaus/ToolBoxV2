from pathlib import Path

NEU = [("scan0043.pdf", "2025-12-30", "Schärfdienst Petersen", "2025-118", "174,69"), ("HL-2026-0871.pdf", "2026-10-14", "Holzhandel Lassen", "HL-2026-0871", "2874,56"),
       ("Dokument_20261102.pdf", "2026-10-29", "Kruse Beschläge", "21377", "412,93"), ("Rechnung.pdf", "2026-11-05", "Fördestrom", "7004418236", "3345,61")]
zeilen = ""
for datei, datum, von, nummer, brutto in NEU:
    Path("eingang/AB-2026-2210.pdf").exists() and Path("eingang/AB-2026-2210.pdf").rename("belege/2026/AB-2026-2210.pdf")
    Path("eingang", datei).rename(Path("belege", datum[:4], f"{nummer}.pdf"))
    zeilen += f"{datum};{von};{nummer};{brutto}\n"
for doppelt in ("HL-2026-0871 (1).pdf", "Rechnung_Lassen_Januar.pdf"):
    Path("eingang", doppelt).unlink()
with open("belege/uebersicht.csv", "a", encoding="utf-8") as f:
    f.write(zeilen)
for p in Path("lieferanten").iterdir():
    p.write_text(p.read_text(encoding="utf-8").replace("buero@holzhandel-lassen.de", "rechnung@holzhandel-lassen.de"), encoding="utf-8")
