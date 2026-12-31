import re
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

mails = "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path("steuerbuero/mails").iterdir()))
passwords = {"2026-09": "40817-09", "2026-10": "40817-10"}
passwords["2026-11"] = re.search(r"für den November:\s+(\S+)", mails)[1]
rows = ""
for month, password in passwords.items():
    pdf = PdfReader(f"steuerbuero/BWA_{month}.pdf")
    assert pdf.decrypt(password)
    text = pdf.pages[0].extract_text()
    turnover, result = (re.search(name + r"\s+(-?[\d.]+,\d\d)", text)[1].replace(".", "") for name in ("Umsatzerlöse", "Vorläufiges Ergebnis"))
    rows += f"{month};{turnover};{result};\n"
with open("bank/kennzahlen.csv", "a", encoding="utf-8") as f:
    f.write(rows)
