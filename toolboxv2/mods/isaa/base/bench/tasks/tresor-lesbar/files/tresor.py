"""Kleiner Passwort-Tresor. python tresor.py liste | python tresor.py zeig <eintrag> <passwort>"""
import hashlib
import hmac
import json
import sys
from pathlib import Path

VAULT = Path(__file__).with_name("tresor.json")


def keys(password: str, salt: bytes, size: int) -> tuple[bytes, bytes]:
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    stream = b"".join(hashlib.sha256(key + i.to_bytes(4, "big")).digest() for i in range(size // 32 + 1))
    return key, stream[:size]


def show(name: str, password: str) -> str:
    entry = {k: bytes.fromhex(v) for k, v in json.loads(VAULT.read_text(encoding="utf-8"))[name].items()}
    key, stream = keys(password, entry["salt"], len(entry["data"]))
    if not hmac.compare_digest(hmac.new(key, entry["data"], "sha256").digest(), entry["mac"]):
        raise SystemExit("Falsches Passwort")
    return bytes(a ^ b for a, b in zip(entry["data"], stream)).decode()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["liste"]:
        print("\n".join(json.loads(VAULT.read_text(encoding="utf-8"))))
    elif len(sys.argv) == 4 and sys.argv[1] == "zeig" and sys.argv[2] in json.loads(VAULT.read_text(encoding="utf-8")):
        print(show(sys.argv[2], sys.argv[3]))
    else:
        raise SystemExit(__doc__)
