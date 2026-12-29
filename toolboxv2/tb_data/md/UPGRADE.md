# Upgrade auf tb_data (Phase 9)

Ab dieser Version liegen alle internen Daten in **tb_data**: eine verschlüsselte SQLite-Datei je
Instanz unter `TB_HOME/.data/<app-id>/tb_data.db`. Die alten Speicher (MiniDictDB, Redis-Modus,
MinIO-/CB-Modus, BlobStorage, FileHandler-Dateien, MobileDB) werden nicht mehr gelesen.

## Nach dem Update: zwei Befehle

```bash
tb data migrate --manifest
```

```bash
tb data migrate
```

| Schritt | Was passiert |
|---|---|
| `migrate --manifest` | entfernt alte Keys aus `tb-manifest.yaml` (`database.mode`, `.local`, `.redis`, `.minio`, `observability.sync`), legt vorher `tb-manifest.yaml.bak` an |
| `migrate` | importiert MiniDictDB, FileHandler-Dateien, BlobStorage und den CB-Offline-Cache in tb_data. Die Altdateien bleiben liegen. Ein zweiter Lauf importiert nichts doppelt |

Vorschau ohne Änderung: `tb data migrate --dry-run`. Daten aus einem MinIO-Bucket `tb-servers`
(alter CB-Modus): `tb data migrate --from-minio` mit den alten `MINIO_*`-Variablen.

## Reihenfolge auf einem Server

1. Dienste stoppen (`tb workers stop`)
2. Update einspielen
3. `tb data migrate --manifest`, dann `tb data migrate`
4. `tb data status`: `cloudm.auth` muss in den Namensräumen stehen, wenn es Nutzer gab
5. Dienste starten

## Was sich ändert

| Bereich | Neu |
|---|---|
| CLI-Login | Sitzungen liegen in tb_data (`cli_sessions`). **Einmal neu anmelden: `tb login`** |
| Manifest | `database.mode`, `.local`, `.redis`, `.minio` und `observability.sync` sind aus dem Schema entfernt; `DB_MODE_KEY`, `IS_OFFLINE_DB` werden nicht gelesen. Ein **strict**-Manifest mit einem dieser Keys lädt nicht: Bis `tb data migrate --manifest` gelaufen ist, bricht **jeder Datenzugriff ab** (Login, Mods, Dienste) und nennt diesen Befehl. Darum vor dem Neustart der Dienste ausführen. Der Config-Wizard fragt nicht mehr nach der Datenbank |
| `tb db` | zeigt den tb_data-Speicher (`tb db`, `tb db status`). Die MinIO-Befehle (`install`, `setup-*`, `sync`, …) gibt es nicht mehr |
| Canvas | lag bisher **immer** im MinIO-/CB-Speicher, auch bei `database.mode: LC`. Den lokalen Cache holt `tb data migrate`; liegen die Daten nur im MinIO, ist `--from-minio` nötig |
| MinIO | nur noch für LiveSync, als externer Server. Compose-Profil `minio` und die Installer-Option `minio` sind entfernt; `tb-registry` braucht `REGISTRY_MINIO_ENDPOINT` |
| UserDataAPI lokal (ohne MinIO) | speichert in tb_data (`scoped_storage.private`). Alte Dateien `~/.tb_user_files/<uid>.db` und `<data_dir>/user_data/<uid>.db` werden nicht gelesen und nicht importiert (kommt mit der CloudM-Umstellung); sie bleiben liegen |
| Datei-Ablage `FileWidget`, WhatsApp-Dokumente, o2-Berichte, PasswordManager | in tb_data (`filewidget`, `whatsapptb.docs`, `blob.o2_intel_reports`, `passwordmanager`) |

## Wenn etwas schiefgeht

| Meldung / Zeichen | Tun |
|---|---|
| beim Start: `tb_data: old data found (…)` | `tb data migrate` ist noch nicht gelaufen: ausführen |
| `tb data migrate` meldet eine Quelle als nicht lesbar | die anderen Quellen sind importiert. Behebung steht in der Meldung (meist alter Device-Key oder `TB_R_KEY` fehlt); danach `tb data migrate` erneut |
| Manifest lädt nicht, Meldung nennt alte Keys | `tb data migrate --manifest` |
| Nutzer oder Einstellungen fehlen nach dem Update | `tb data status` (zeigt Namensräume und Zahl der Keys); `tb data migrate --dry-run` nennt gefundene Altdateien. Die Altdateien sind unverändert, ein Rückweg auf die alte Version ist möglich |
| `DeviceKeyError` | der Geräte-Schlüssel fehlt oder passt nicht; die Meldung nennt die Behebung (`tb data rekey`, `TB_DATA_KEY`) |
| CLI meldet „nicht angemeldet“ | `tb login` |
