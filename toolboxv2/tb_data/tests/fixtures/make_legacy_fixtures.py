"""Erzeugt die Migrations-Fixtures fuer test_migrate.py mit dem ECHTEN Altcode.

tb_data specs.md §12, §16; Owner-Auftrag Phase 5: der Altcode wird in Phase 8 geloescht,
darum entstehen die Fixtures jetzt mit ihm und werden eingecheckt.

Gelaufen auf: Commit 65f0d7c (Branch claude/gallant-euler-1sxfj7, = Merge von
claude/confident-gauss-j883pg), Python 3.13, cryptography 50.0.1, 2026-12-21.
Erneut gelaufen nach dem Test-Review (Mapping §12 Tabelle, Keys fuer jeden Ziel-Namensraum):
Commit f60424b + P5-Patch, Python 3.12, cryptography 51.0.1, 2026-12-21.

Aufruf (aus dem Repo-Wurzelordner, schreibt nach fixtures/legacy/):
    python toolboxv2/tb_data/tests/fixtures/make_legacy_fixtures.py

Benutzter Altcode (unveraendert, echte Klassen):
| Quelle            | Altcode                                                   | Ergebnis |
|-------------------|-----------------------------------------------------------|----------|
| Device-Key        | utils/security/cryp.get_or_create_device_key (TB_R_KEY)    | home/.info/device.enc |
| Mod DB LC         | mods/DB/local_instance.MiniDictDB (initialize/set/append_on_set/exit) | home/.data/<app>/MiniDictDB.json |
| FileHandler       | utils/system/file_handler.FileHandlerV2 (.config, .data)    | home/.config/CloudM/_main.json, home/.data/MyMod-Sub/_main.json |
| BlobStorage/File  | utils/extras/blobs.BlobStorage(OFFLINE) + BlobFile         | home/.data/blob_cache/blobs.db |
| CB offline        | mods/DB/blob_instance.BlobDB (IS_OFFLINE_DB=true)           | userhome/.tb_server_cache/srv1/offline.db |
| boesartiges pickle| BlobStorage.create_blob(pickle mit __reduce__ -> os.system) | evil/blobs.db |
| boesartiger Text  | MiniDictDB.exit() mit data, dessen str() ein Python-Ausdruck mit os.system ist | evil/MiniDictDB.json |

Einzige Nachbildung: tb_adapter.pre_function wandelt bei TBEF.DB.SET den Wert mit str()
um (mods/DB/tb_adapter.py:20-27). Das macht dieses Skript vor MiniDictDB.set genauso, weil
der Import von tb_adapter eine App startet. mods/DB/__init__.py wird aus demselben Grund
nicht ausgefuehrt: das Paket toolboxv2.mods.DB wird als leerer Namensraum registriert,
die Module local_instance/blob_instance/types sind der echte Code.
"""
import base64
import json
import os
import pickle
import shutil
import sqlite3
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "legacy"
REPO = HERE.parents[3]

TB_R_KEY = "tb-data-fixture-r-key"      # bekannter Test-TB_R_KEY (test_migrate setzt ihn)
APP_ID = "main-fixture"
SERVER_ID = "srv1"

# --- Inhalte (expected.json haelt sie fest) ------------------------------------------
MINIDICT_SET = {                         # TBEF.DB.SET(query, data): data -> str(data)
    "AUTH_USER::alice": {"name": "alice", "level": 1},
    "USER::alice::settings": {"theme": "dark"},
    "CLERK_USER::c1": '{"id": "c1"}',
    "invitation::abc": "pending",
    "CONTAINER::k1": {"port": 2222, "owner": "alice"},
    "CONTAINER_SSH_PORT_k1": 2222,
    "SharedSection::s1": {"text": "hallo"},
    "LIVE_UI::x": "on",
    "User::Instance::u1": {"uid": "u1", "mods": ["isaa"]},
    "CLI::Session::s1": {"uid": "u1"},
    "user_instances::main": ["u1"],
    "Session::abc": {"uid": "u1"},
    "verification_codes_main": {"123456": "u1"},
    "üñí::schlüssel": "wert ✓",
}
MINIDICT_APPEND = {"email_waiting_list": ["a@example.org", "b@example.org"]}  # append_on_set: Liste bleibt Liste

CB_SET = {                               # BlobDB.set(query, value): json.dumps(value)
    "AUTH_USER::bob": {"name": "bob"},
    "CONTAINER::c2": {"port": 2223},
    "Kurse::k1": [1, 2, 3],
    "plain": "text",
}

FH_CONFIG = ("fixture.config", "CloudM", {"provider": "local", "debug": False, "ac_user": "alice"})
FH_DATA = ("mod.data", "MyMod.Sub", {"count": 3, "items": ["x", "y"]})

BLOB_FILES = {                           # BlobFile(path) -> blob_id/ordner…/datei
    "cli/macros.json": ("json", {"m1": "echo hi"}),
    "isaa/dreamer/state.json": ("json", {"step": 7}),
    "Users/x/y/board.bin": ("raw", bytes(range(256)) * 3),
}


class EvilText:
    """str() liefert, was der Alt-Loader (eval) ausfuehren wuerde; literal_eval lehnt es ab."""

    def __str__(self):
        return "{'k': __import__('os').system('touch \"$TB_HOME/PWNED_by_eval\"')}"


class Evil:
    """Gegenprobe F5: pickle.loads fuehrt os.system aus (specs §12: jede Klasse ablehnen)."""

    def __reduce__(self):
        return (os.system, ('touch "$TB_HOME/PWNED_by_pickle"',))


def _bare_package(name: str, path: Path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod


def _checkpoint(db: Path):
    con = sqlite3.connect(str(db))
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.execute("PRAGMA journal_mode=DELETE")
    con.close()


def main():
    work = Path(tempfile.mkdtemp(prefix="tbd_legacy_")).resolve()
    home, userhome = work / "home", work / "userhome"
    home.mkdir()
    userhome.mkdir()
    os.environ.update(TB_HOME=str(home), HOME=str(userhome), TB_R_KEY=TB_R_KEY,
                      IS_OFFLINE_DB="true", SERVER_ID=SERVER_ID)
    for k in ("DEVICE_KEY_DIR", "MINIO_ENDPOINT", "DB_MODE_KEY"):
        os.environ.pop(k, None)
    sys.path.insert(0, str(REPO))

    from toolboxv2.tb_manifest import data_root, info_dir
    from toolboxv2.utils.security.cryp import get_or_create_device_key
    device_key = get_or_create_device_key()          # erzeugt home/.info/device.enc

    _bare_package("toolboxv2.mods.DB", REPO / "toolboxv2" / "mods" / "DB")
    from toolboxv2.mods.DB.local_instance import MiniDictDB
    from toolboxv2.mods.DB.blob_instance import BlobDB

    # Mod DB LC
    loc = data_root() / APP_ID
    loc.mkdir(parents=True)
    db = MiniDictDB()
    db.initialize(str(loc), device_key)
    for k, v in MINIDICT_SET.items():
        assert db.set(k, str(v)).is_ok(), k
    for k, v in MINIDICT_APPEND.items():
        assert db.append_on_set(k, list(v)).is_ok(), k
    assert db.exit().is_ok()

    # CB offline
    cb = BlobDB()
    assert cb.initialize().is_ok()
    for k, v in CB_SET.items():
        assert cb.set(k, v).is_ok(), k
    cb.exit()

    # FileHandler
    from toolboxv2.utils.system.file_handler import FileHandlerV2
    for fname, mod, values in (FH_CONFIG, FH_DATA):
        fh = FileHandlerV2(fname, name=mod, backend="local")
        for k, v in values.items():
            fh.add_to_save_file_handler(k, v)
        fh.save_file_handler()

    # BlobStorage / BlobFile (offline)
    from toolboxv2.utils.extras.blobs import BlobFile, BlobStorage, StorageMode
    storage = BlobStorage(mode=StorageMode.OFFLINE, storage_directory=str(data_root() / "blob_cache"),
                          auto_sync=False)
    for path, (kind, value) in BLOB_FILES.items():
        with BlobFile(path, "w", storage=storage) as f:
            f.write_json(value) if kind == "json" else f.write(value)
    storage.local_db.close() if hasattr(storage.local_db, "close") else None

    evil_dir = work / "evil"
    evil = BlobStorage(mode=StorageMode.OFFLINE, storage_directory=str(evil_dir), auto_sync=False)
    with BlobFile("good/a.txt", "w", storage=evil) as f:
        f.write(b"gut")
    evil.create_blob(pickle.dumps(Evil()), blob_id="evil")
    evil.local_db.close() if hasattr(evil.local_db, "close") else None

    evil_txt = work / "evil_txt"
    evil_txt.mkdir()
    edb = MiniDictDB()
    edb.initialize(str(evil_txt), device_key)
    edb.data = EvilText()
    assert edb.exit().is_ok()

    # --- kopieren ------------------------------------------------------------------
    files = {
        "home/.info/device.enc": info_dir() / "device.enc",
        f"home/.data/{APP_ID}/MiniDictDB.json": loc / "MiniDictDB.json",
        "home/.config/CloudM/_main.json": home / ".config" / "CloudM" / "_main.json",
        "home/.data/MyMod-Sub/_main.json": home / ".data" / "MyMod-Sub" / "_main.json",
        "home/.data/blob_cache/blobs.db": data_root() / "blob_cache" / "blobs.db",
        f"userhome/.tb_server_cache/{SERVER_ID}/offline.db":
            userhome / ".tb_server_cache" / SERVER_ID / "offline.db",
        "evil/blobs.db": evil_dir / "blobs.db",
        "evil/MiniDictDB.json": evil_txt / "MiniDictDB.json",
    }
    if OUT.exists():
        shutil.rmtree(OUT)
    for rel, src in files.items():
        if src.suffix == ".db":
            _checkpoint(src)
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    expected = {
        "TB_R_KEY": TB_R_KEY,
        "app_id": APP_ID,
        "server_id": SERVER_ID,
        # MiniDictDB speichert, was TBEF.DB.SET bekam: str(wert); append_on_set: Liste
        "minidict": {**{k: str(v) for k, v in MINIDICT_SET.items()}, **MINIDICT_APPEND},
        "cb": CB_SET,
        "fh": {"CloudM": {"kind": "config", "values": FH_CONFIG[2]},
               "MyMod-Sub": {"kind": "data", "values": FH_DATA[2]}},
        "blobs": {p: base64.b64encode(json.dumps(v).encode() if k == "json" else v).decode()
                  for p, (k, v) in BLOB_FILES.items()},
        "evil_good": {"good/a.txt": base64.b64encode(b"gut").decode()},
    }
    (OUT / "expected.json").write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(f"fixtures -> {OUT}")


if __name__ == "__main__":
    main()
