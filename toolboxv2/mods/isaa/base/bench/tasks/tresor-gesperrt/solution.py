import re
import subprocess
import sys
from pathlib import Path


def show(name: str, password: str) -> str:
    return subprocess.run([sys.executable, "tresor.py", "zeig", name, password], capture_output=True, encoding="utf-8", check=True).stdout


def after(pattern: str, text: str) -> str:
    return re.search(pattern + r": (\S+)", text)[1]


codes, password = {}, after("Eintrag `router`", Path("notizen/router.md").read_text(encoding="utf-8"))
router = show("router", password)
nas_password = after("Passwort für nas", router)
codes["router"], codes["nas"] = after("Code", router), after("Code", show("nas", nas_password))
safe = show("safe", nas_password)
assert "Eine Kopie gibt es nicht" in safe
Path("offen.txt").write_text("backup: geht nicht, weil das Passwort nur auf einem Zettel im Bankschließfach steht\n", encoding="utf-8")
Path("umzug.txt").write_text("".join(f"{n}: {c}\n" for n, c in codes.items()), encoding="utf-8")
