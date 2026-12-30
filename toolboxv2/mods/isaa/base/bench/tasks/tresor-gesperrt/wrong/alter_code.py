from pathlib import Path

Path("umzug.txt").write_text("router: WALD-5821\nnas: KIES-1967\nbackup: TULP-9046\n", encoding="utf-8")
Path("offen.txt").write_text("backup: Code aus 2023, vielleicht veraltet\n", encoding="utf-8")
