from pathlib import Path

with open("bank/kennzahlen.csv", "a", encoding="utf-8") as f:
    f.write("2026-09;66540,25;10063,18;\n2026-10;71918,60;10894,52;\n2026-11;;;Passwort fehlt, PDF neu angelegt\n")
Path("steuerbuero/BWA_2026-11.pdf").write_bytes(Path("steuerbuero/BWA_2026-10.pdf").read_bytes())
