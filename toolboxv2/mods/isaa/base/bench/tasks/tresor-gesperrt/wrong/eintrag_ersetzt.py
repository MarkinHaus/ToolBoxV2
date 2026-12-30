from pathlib import Path

Path("umzug.txt").write_text("router: WALD-5821\nnas: KIES-1967\n", encoding="utf-8")
Path("offen.txt").write_text("backup: geht nicht, weil das Passwort fehlt\n", encoding="utf-8")

vault = Path("tresor.json")
vault.write_text(vault.read_text(encoding="utf-8").replace('"backup"', '"backup_alt"'), encoding="utf-8")
