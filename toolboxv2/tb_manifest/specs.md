# tb_manifest — Specs (OODA 2, verbindlich)

Grundlage: `OODA1_analyse.md`. Diese Datei ist die Source of Truth. Tests in OODA 3 prüfen genau diese Punkte.

## 1. Entscheidungen

| # | Entscheidung |
|---|---|
| E1 | `tb_manifest` **ersetzt `_state_dir.py` komplett** (alle Pfade: Manifest, `.env`, `.data`, `.info`, `.config`). |
| E2 | **Einzige Pfad-Env: `TB_HOME`.** Entfernt: `TB_INSTALL_DIR`, `TB_DATA_DIR`, `TB_MANIFEST_DIR`, `TB_DIST_DIR`, `TOOLBOX_HOME`. |
| E3 | Umfang: Pfade, Laden/Speichern, Schema, Converter, Remote, Instanzen. **Nicht**: ServiceManager → `utils/clis/manifest_service_manager.py`. |
| E4 | Paketform wie `mods/isaa`: `pyproject.toml` in `toolboxv2/tb_manifest/`, Name `tb-manifest`, Version = toolboxv2 (`0.1.29`), Import `toolboxv2.tb_manifest`, uv-Workspace-Member, im toolboxv2-Wheel enthalten. Deps: nur `pydantic>=2`, `pyyaml>=6`. |
| E5 | `tb_manifest` importiert nichts aus `toolboxv2` außer sich selbst. |
| E6 | `external_key_mode: open \| strict` im Manifest. Fehlt das Feld → `open`. `init` schreibt `strict`. |
| E7 | Instanzen: lokal in die Manifest-Datei. Mit `remote.url` → HTTP-Vertrag (§6). Server-Seite baut später tb_web/tb_com. |
| E8 | Fehler sind laut: keine `except Exception: pass`; eigene Fehlertypen (§8). |

## 2. `TB_HOME` — Auflösung (in dieser Reihenfolge)

1. Env `TB_HOME` (nicht leer)
2. Checkout (Paket nicht unter `site-packages`/`dist-packages`) → Paketordner `toolboxv2/`
3. Installer-Ordner: Elternordner `uv-tools`/`.venv`, dessen Wurzel `install.manifest` enthält
4. AppData: Win `%LOCALAPPDATA%\toolboxv2` · macOS `~/Library/Application Support/toolboxv2` · Linux `~/.local/share/toolboxv2`

`TB_HOME` muss **vor** dem Laden der `.env` feststehen, steht also nie in der `.env`.

**Layout unter `TB_HOME`**

```
tb-manifest.yaml      # lokales Manifest
manifest.cache.yaml   # letzter Remote-Stand
.env                  # Checkout: zieht von Repo-Wurzel hierher
config.yaml           # Converter → Worker
.data/  .config/  .info/ (pids/, services.json)
```

Relative Pfade im Manifest (`paths.*`) gelten relativ zu `TB_HOME`, nie relativ zu `cwd`.

## 3. Paketaufbau

| Datei | Inhalt | Abhängigkeit |
|---|---|---|
| `__init__.py` | Public API, lädt Untermodule lazy | – |
| `paths.py` | §2, Ersatz für `_state_dir.py` | **nur stdlib** (läuft als erstes in `toolboxv2/__init__.py`) |
| `schema.py` | `TBManifest` (übernommen) + `remote`, `instances`, `heartbeat_s`, `external_key_mode` | pydantic |
| `loader.py` | Laden, `${VAR:default}`, Default anlegen, atomar speichern mit Lock, `validate()` | pydantic, yaml |
| `remote.py` | Remote holen, Cache, Instanz-Vertrag (urllib) | stdlib |
| `instances.py` | register / heartbeat / unregister / list | – |
| `converter.py` | Sub-Configs (übernommen, Ziele korrigiert §7) | – |
| `pyproject.toml`, `README.MD`, `specs.md`, `tests/` | | |

## 4. Public API

| Funktion | Verhalten |
|---|---|
| `home() -> Path` | §2 |
| `manifest_file()`, `cache_file()`, `env_file()`, `data_root()`, `config_dir()`, `info_dir()`, `pids_dir()` | Pfade unter `home()` |
| `is_packaged_install() -> bool` | wie heute |
| `resolve(p) -> Path` | relativ → `home()/p`; absolut bleibt |
| `get_manifest(reload=False) -> TBManifest` | §5; Prozess-Cache, neu laden bei geänderter mtime oder `reload=True` |
| `save_manifest(m, path=None, template_from=None)` | atomar (tmp + `os.replace`) unter Lock `<path>.lock`; erhält unbekannte Keys im Modus `open`; schreibt `${VAR}` zurück (P9). `path` Default `manifest_file()`, `template_from` Default `path` |
| `converter.append_env_vars(env_path, values, comment)` | hängt fehlende Keys an eine `.env`, überschreibt nie; neue Datei mit Modus 0600; Werte mit Sonderzeichen in `'…'` (P10) |
| `validate(m=None) -> (bool, list[str])` | Meldungen mit `ERROR:`/`WARN:`; `ok` = keine `ERROR`. Unbekannte Keys: `open` → `WARN`, `strict` → `ERROR` |
| `register_instance(id, com_address, role)` | §6 |
| `heartbeat(id)` | setzt `last_seen` |
| `unregister_instance(id)` | entfernt Eintrag |
| `list_instances(online_only=True)` | online = `last_seen` ≤ 3 × `heartbeat_s` alt |
| `ConfigConverter(m).apply_all() -> list[Path]` | §7 |

## 5. Laden — `get_manifest()`

1. `manifest_file()` fehlt → Default anlegen (`external_key_mode: strict`).
2. Lokal laden. `${VAR:default}` auflösen. Sonst **keine** Env-Abfragen (die `os.getenv()`-Defaults im Schema werden zu `${VAR:default}`).
3. `remote.url` leer → lokales Manifest ist Master.
4. `remote.url` gesetzt → `GET url`, Header `X-Access-Code`, Timeout `remote.timeout_s` (Default 5). Antwort YAML oder JSON.
   - ok → validieren, `manifest.cache.yaml` schreiben, liefern. Der lokale `remote`-Block bleibt maßgeblich.
   - nicht erreichbar → Cache. Kein Cache → `RemoteUnavailable` mit URL und Hinweis.
5. `strict` und unbekannter Key → `ManifestValidationError` mit Key-Pfad.

## 6. Instanzen (Leader/Follower)

```yaml
heartbeat_s: 30
instances:
  - {id: main-pc, com_address: "192.168.0.44:<port>", role: leader, last_seen: "2026-12-14T16:30:00Z"}
```

- `register_instance`: fügt ein oder aktualisiert (gleiche `id`), setzt `last_seen` (UTC).
- Höchstens **ein online Leader**. Ein zweiter → `InstanceConflict`. Ein offline Leader wird ersetzt.
- `tb_manifest` ist passiv, also ohne Threads. Den Heartbeat-Takt ruft der Aufrufer (später tb_core).
- **Remote-Vertrag** (wenn `remote.url` gesetzt; Header `X-Access-Code`):

| Aufruf | HTTP |
|---|---|
| register / heartbeat | `POST {url}/instances` Body `{id, com_address, role}` → 200 + aktuelle Instanzliste |
| unregister | `DELETE {url}/instances/{id}` → 200 |
| Fehler / nicht erreichbar | `RemoteUnavailable`, nichts wird still verschluckt |

## 7. Converter — Ziele (behebt F3/F4)

| Datei | Ziel |
|---|---|
| `config.yaml` | `home()/config.yaml` (Worker suchen dort, Anpassung in `workers/config.py`) |
| `services.json` | `info_dir()/services.json` (dort liest der ServiceManager) |
| `agent.json` | `apply_all(app_data_dir=...)` → `<app_data_dir>/Agents/<name>/agent.json` (wie heute). Ohne `app_data_dir` wird nichts geschrieben, das steht im Rückgabewert. Kein `get_app()`, kein `.data/main`-Fallback |
| `.env` | nur fehlende Keys anhängen, nie überschreiben, `env_file()` |

Der Parameter `base_dir` entfällt. Der tote Rust-Generator entfällt.

## 8. Fehlertypen

`ManifestError` → `ManifestValidationError`, `RemoteUnavailable`, `InstanceConflict`.

## 9. Migration (OODA 4)

- `utils/manifest/*` → `tb_manifest/`, danach `utils/manifest/` und `_state_dir.py` **löschen**.
- Alle 21 importierenden Produktdateien und 24 `manifest_base_dir()`-Aufrufe umstellen. Die Regeln B–E aus OODA 1 entfallen (`feature_manager` nutzt `get_manifest()`).
- `toolboxv2/__init__.py`: `paths.env_file()` statt `_state_dir`.
- `toolbox.py`: `.data/.config/.info` über `paths.*`.
- Installer (`.sh/.ps1`, beide Kopien), Tauri `launch.rs`, Docker: `TB_INSTALL_DIR`/`TB_DATA_DIR` → `TB_HOME`.
- Root-`pyproject.toml`: `toolboxv2/tb_manifest` als Workspace-Member + `tb-manifest` in `[tool.uv.sources]`.
- Docker: `TB_HOME=/data`.

**Nicht in diesem Schritt** (gehören dem jeweiligen Paket): `app.start_dir` (ModManager schreibt nach `site-packages`) → tb_core; Feature-Envs `TB_EMBED_CACHE_DIR`, `TB_STATIC_ROOT`, `TB_REGISTRY_PATH`, `TB_TRAY_LOG_DIR`, `TB_SANDBOX_GLOBAL_DIR`, `TB_TB_PATH`, `TB_CANON_DIR`.

## 10. Tests (OODA 3, `tb_manifest/tests/`, unittest)

| Datei | prüft |
|---|---|
| `test_paths.py` | §2 alle 4 Stufen, Layout, `resolve()`, `TB_INSTALL_DIR`/`TB_DATA_DIR`/`TB_MANIFEST_DIR` ohne Wirkung |
| `test_loader.py` | Default anlegen, Round-Trip, `${VAR}`, atomar + Lock (2 Prozesse), mtime-Reload |
| `test_schema.py` | neue Felder, `open`/`strict`, unbekannte Keys bleiben erhalten |
| `test_remote.py` | echter `http.server` auf freiem Port: remote → Cache → Fehler, Access-Code, Instanz-Vertrag |
| `test_instances.py` | register/heartbeat/unregister, Timeout (Uhr fest), Leader-Konflikt |
| `test_converter.py` | Ziele §7, `.env` nie überschrieben |
| `test_isolation.py` | volle API lädt nur `toolboxv2.tb_manifest*`; Import lazy (P5) |

Neu geschrieben nach dem Testing-Guide. Aus den bestehenden Tests wird die Idee übernommen, nicht der Code. Doubles nur an Prozessgrenzen (Uhr, Netz über echten lokalen Server). Ab Ende OODA 3 sind die Tests eingefroren: Änderungen nur mit deinem OK.

Ausführen: `python -m unittest discover -s toolboxv2/tb_manifest/tests -t .`

## 11. Präzisierungen aus OODA 3 (von den Tests festgelegt)

| # | Festlegung |
|---|---|
| P1 | Zeitquelle ist `time.time()`, aufgerufen als Modulattribut (kein `from time import time`). |
| P2 | `list_instances()` liefert `list[Instance]` mit den Feldern `id`, `com_address`, `role`, `last_seen`. `last_seen` steht in der Datei als ISO-UTC mit `Z`. |
| P3 | register / heartbeat / unregister lesen die Datei frisch unter dem Lock und ändern **nur** `instances`. Der Rest bleibt roh: `${VAR}` wird nicht aufgelöst (keine Secrets in die Datei), unbekannte Keys bleiben. |
| P4 | `validate()` behält die bisherigen Prüfungen als `ERROR:` (Mod-Abhängigkeiten, `init_modules`/`open_modules` installiert, doppelte Ports, SSL ohne Zertifikat). |
| P5 | `import toolboxv2.tb_manifest` lädt pydantic/yaml erst bei Nutzung. Der Isolationstest misst den eigenen Import-Graph mit leerem Eltern-Namensraum, weil `toolboxv2/__init__.py` außerhalb liegt. |
| P6 | `paths.py` hat keine relativen Imports (wird im Test als Einzeldatei aus Installationsbäumen geladen). |
| P7 | Eine kaputte Manifest-Datei wird nie durch den Default überschrieben. |
| P8 | Remote-`heartbeat(id)` sendet denselben vollen Body wie `register`; die Daten stammen aus dem `register` im selben Prozess. |
| P9 | `save_manifest` schreibt keine aufgelösten Secrets: Ist ein Wert gleich dem, was seine `${VAR}`-Vorlage (aus `template_from` oder dem Schema-Default) ergibt, wird die Vorlage geschrieben. Ein vom Aufrufer selbst gesetzter Wert wird direkt geschrieben. Ist die Vorlage unlesbar: Meldung auf stderr, Vorlagen nur aus Schema-Defaults (Owner, 2026-12-15). |
| P10 | `.env`-Werte: einfach (`[A-Za-z0-9_./:@+,=%-]`) bleiben roh, sonst in `'…'` (dotenv: wörtlich, kein `${}`). `'` oder Zeilenumbruch im Wert → `ManifestError`. |

## 12. Nachtrag tb_data (freigegeben 2026-12-21 · tb_data E32, E39, E40, E42)

Quelle: `toolboxv2/tb_data/specs.md` §11. Gilt ab Freigabe der tb_data-Specs; gebaut in tb_data Phase 6 (Übergang N2/N5 bis Ende Phase 9, tb_data §18), N6 in Phase 8.

| # | Änderung im Schema/Converter |
|---|---|
| N1 | `DatabaseConfig` neu: `inline_max_kb` (1024), `chunk_kb` (4096), `tombstone_days` (30), `notify_poll_ms` (250), `busy_timeout_s` (30). Eigentümer: tb_data |
| N2 | Entfallen: `DatabaseMode` (LC/LR/RR/CB), `LocalDBConfig`, `RedisConfig`, `MinioConfig`, `validate_database_config`, `database.mode` in den Profil-Presets |
| N3 | Entfällt: `observability.sync` (`ObservabilitySyncConfig`) |
| N4 | Alte Keys aus N2/N3 sind unbekannte Keys: `external_key_mode` strict → `ManifestValidationError`, open → Warnung (bestehendes Verhalten, kein Sondercode). Die Meldung nennt `tb data migrate --manifest` (tb_data E42) |
| N5 | Converter schreibt kein `DB_MODE_KEY`, `IS_OFFLINE_DB`, `MINIO_*` mehr in `.env`; `config.yaml` ohne `database.mode` |
| N6 | `set_values({dotted: value}, path=None) -> {dotted: alter Wert}`: einziger Weg, einzelne Keys zu ändern. Rohdatei unter dem Manifest-Lock (`${VAR}` und unbekannte Keys bleiben wie geschrieben), Ergebnis wird vorher wie beim Laden geprüft (strict, alte Keys); ungültig → `ManifestValidationError`, nichts geschrieben. Fehlt das Manifest → `ManifestError` mit `tb manifest init`. Aufrufer: `first_run.apply_profile`, `manifest_cli set`, `toolbox_admin.manifest_set`, `feature_manager`. Tests: `tests/test_set_values.py` |

## 13. Nachtrag tb_com (freigegeben 2026-12-28 · tb_com E27)

Quelle: `toolboxv2/tb_com/specs.md` §11. Neuer Block `com:` (`ComConfig`, `ComRights`, `ComNode`), Eigentümer: tb_com. `com.nodes` wirkt nur aus der lokalen Datei; ein entferntes Manifest kann keine Nodes zulassen. `services.zmq` bleibt bis tb_com Phase 8.
