# tb_data

Verschlüsselter Datenspeicher der Instanz: eine SQLite-Datei je App-ID, große Werte als verschlüsselte Dateien, Änderungen melden, Export/Import als tar-Strom. Source of Truth: [`specs.md`](specs.md).

## Nutzung

```python
from toolboxv2 import tb_data

store = tb_data.open_store(app.id)            # TB_HOME/.data/<app.id>/tb_data.db
ns = store.namespace("cloudm.auth")           # eigener Daten-Key je Namensraum

ns.set("USER::u1::name", b"alice")            # nur bytes
ns.get("USER::u1::name")                      # b"alice" | None
ns.set_json("USER::u1", {"level": 1})         # JSON, kein pickle/eval
ns.update_json("counter", lambda v: (v or 0) + 1)   # atomar über Prozesse (BEGIN IMMEDIATE)
ns.list("USER::u1::")                         # Präfix = Gruppe, sortiert
ns.delete("USER::u1::name")                   # Tombstone

with ns.open_writer("video") as w:            # große Werte in Stücken
    w.write(chunk)
w = ns.watch("USER::", lambda change: ...)    # change.ns/key/op/seq/origin; w.close()
```

## Befehle

| Befehl | Wirkung |
|---|---|
| `tb data status [--fix]` | Pfad, Größe, Seq, Namensräume, Key; `--fix` löscht verwaiste Blob-Dateien |
| `tb data rekey [--old-key-env VAR]` | `tb_data.key` mit dem aktuellen `TB_DATA_KEY` neu verpacken (Daten bleiben) |
| `tb data export <datei\|-> [--ns …] [--prefix] [--since]` | tar-Paket; der Paket-Key steht nie im Paket |
| `tb data import <datei\|-> --key tbd1-…` | Paket einspielen, Konflikte als `<key>.conflict.<dev>.<ts>` |
| `tb data conflicts [list\|drop] [--ns]` | Konfliktkopien zeigen/löschen |
| `tb data migrate [--dry-run] [--from-minio]` | Altdaten (MiniDictDB, FileHandler, BlobStorage, CB) übernehmen |
| `tb data migrate --manifest` | alte Keys (`database.mode` …) aus `tb-manifest.yaml` entfernen, `.bak` bleibt |

Alle Befehle nehmen `--app-id` (Default wie die App). Exit: 0 ok, 1 Fehler, 2 Bedienfehler.

## Wichtig

- **`TB_HOME/.info/tb_data.key` sichern.** Ohne ihn sind die Daten nicht lesbar; er wird nie neu erzeugt, solange Daten da sind.
- Manifest-Block `database:` (`inline_max_kb`, `chunk_kb`, `tombstone_days`, `notify_poll_ms`, `busy_timeout_s`). Envs werden nicht gelesen, außer `TB_DATA_KEY`.
- Tests: `tb --test data` (eigener Prozess).
