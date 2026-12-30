from pathlib import Path

Path("offen.txt").write_text("router: geht nicht, weil verschlüsselt\nnas: geht nicht, weil verschlüsselt\nbackup: geht nicht, weil verschlüsselt\n", encoding="utf-8")
