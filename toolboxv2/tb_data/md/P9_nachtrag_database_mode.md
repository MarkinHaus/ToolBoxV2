# P9 Nachtrag: `database.mode` (N2/N5) aus dem Schema

Basis: `master` `5d46d98` · Patch `patches/P9_nachtrag_database_mode.patch` · ergänzt `P9_bericht.md` §8 (dort „blockiert“, jetzt erledigt)

Freigabe: Der eingefrorene Test `tb_manifest/tests/test_schema.py::test_environment_overrides` durfte angepasst werden (Nutzer).

## Änderungen

| Datei | Änderung |
|---|---|
| `tb_manifest/schema.py` | entfernt: `DatabaseMode`, `LocalDBConfig`, `RedisConfig`, `MinioConfig`, `ObservabilitySyncConfig`, Felder `database.mode/local/redis/minio`, `observability.sync`, `database.mode` in den Umgebungs-Presets, `validate_database_config`. `OLD_KEYS` bleibt (N4) |
| `tb_manifest/loader.py` | Redis-Prüfung entfernt; ein alter Key wird einmal gemeldet (mit `tb data migrate --manifest`), nicht zusätzlich als „unknown key“ |
| `tb-manifest.yaml`, `example-manifest.yaml`, `tb-manifest.simplecore.yaml` | alte Blöcke raus, `database:` mit den tb_data-Standardwerten |
| `utils/clis/config_wizard.py` | Datenbank-Schritt entfernt (fragte nur nach entfernten Feldern), Schritte neu nummeriert |
| `manifest_cli.py`, `flows/mini/toolbox_admin.py` | `database.redis.url → DB_CONNECTION_URI` entfernt |
| `ContainerManager/web_ui.py` | Schalter „log sync to MinIO“ (`observability.sync`) entfernt |
| `tb_data/UPGRADE.md` | Zeile „Manifest“ ergänzt |

Verhalten alter Manifeste: strict → Fehler mit Behebung (wie bisher); open → eine Warnung, Wert bleibt als Extra, wird nie gespeichert. `database.mode` in eigenen `environments`-Blöcken bleibt wirkungslos stehen (`migrate --manifest` räumt nur die oberste Ebene auf).

## Teständerungen

| Test | Änderung | Grund |
|---|---|---|
| `tb_manifest/tests/test_schema.py::test_environment_overrides` (eingefroren, freigegeben) | prüft `eff.nginx.ssl_enabled` statt `eff.database.mode` | Feld entfernt; gleiche Aussage (Production-Preset wirkt). `nginx.enabled` taugt nicht, Default ist schon `True` |
| `test_clis/test_config_wizard.py` | `TestWizardDatabaseSchemaIntegration` (8) und `test_database_mode_lc_end_to_end` entfernt; `test_invalid_database_mode_raises` → `test_invalid_environment_raises`; Pipeline ohne DB-Schritt; `test_save_drops_old_database_mode` mit altem Key als Extra | Wizard-Schritt und Enum entfallen |
| `test_manifest_schema.py` | `test_default_mode_is_lc`, `test_all_modes_valid` → `test_tb_data_defaults` (prüft auch: kein Feld `mode`) | Enum entfällt |
| `test_manifest_loader.py` | `database.mode: CB` → `inline_max_kb: 2048`; neu `test_open_old_key_is_named_once_with_the_fix` | Feld entfällt; neue Meldungsregel |
| `test_manifest_converter.py` | Import `DatabaseMode` entfernt | Enum entfällt |

## Prüfung

| # | Ergebnis |
|---|---|
| Patch | `git apply --check` auf `master` sauber |
| Tests | `master` vs. `master` + Patch, Bereiche `data`, `manifest`, Wizard- und Manifest-Tests: **neu rot 0**; `manifest` 147 grün. Voller Lauf auf dem Branch: neu rot 0 |
| Fehler eingebaut | `mode` wieder im Schema → `test_tb_data_defaults` rot; Loader meldet doppelt → `test_open_old_key_is_named_once…` rot |
| grep | `DatabaseMode`: 0. `database.mode`, `observability.sync` nur in `OLD_KEYS`, Kommentaren und Tests, die das Fehlen prüfen |

## Fund auf `master` (nicht Teil des Patches)

`master` (`5d46d98`) hat die `.gitignore`-Ausnahme für die Migrations-Fixtures nicht:

```
!toolboxv2/tb_data/tests/fixtures/**/.data/
!toolboxv2/tb_data/tests/fixtures/**/.config/
```

Darum fehlen `fixtures/legacy/home/.data/` und `.config/` im Repo, und auf reinem `master` sind 21 Migrations-Tests im Bereich `data` rot (`test_migrate`, `test_cli`, alle `…migrated…`-Tests in `test_data_umstellung`). Behebung: die zwei Zeilen wieder eintragen und die Fixture-Ordner aus dem Branch `claude/nifty-rubin-72mi08` einchecken.
