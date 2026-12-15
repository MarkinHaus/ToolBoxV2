# tb_manifest — Aufbau und Zweck

> Source of Truth: `toolboxv2/tb_manifest/specs.md`. Diese Seite erklärt sie, sie ersetzt sie nicht.

## Zweck

`tb_manifest` beantwortet zwei Fragen für die ganze ToolBox:

1. **Wo liegt der Zustand?** Das ist `TB_HOME` mit allen Pfaden darunter. Es ersetzt `_state_dir.py` und fünf alte Envs.
2. **Wie ist die Installation konfiguriert?** Das ist das Manifest `tb-manifest.yaml`: laden, prüfen, speichern, Instanzen, und daraus abgeleitete Configs.

Nicht drin: der ServiceManager (`utils/clis/manifest_service_manager.py`), Threads, App-Logik. Das Paket ist **passiv**: Es tut nur etwas, wenn man es aufruft.

## Paketform

- Ordner `toolboxv2/tb_manifest/` mit eigener `pyproject.toml` (`tb-manifest`, gleiche Version wie toolboxv2), uv-Workspace-Member, im toolboxv2-Wheel enthalten.
- Import: `from toolboxv2 import tb_manifest as tm`.
- Abhängigkeiten: nur `pydantic` und `pyyaml`. `tb_manifest` importiert nichts aus `toolboxv2` außer sich selbst (E5).
- Der Import ist billig: pydantic und yaml werden erst geladen, wenn man sie braucht (lazy, P5).

## Module

| Datei | Aufgabe | Abhängigkeit |
|---|---|---|
| `paths.py` | `home()` und alle Pfade darunter | nur stdlib; läuft als Erstes in `toolboxv2/__init__.py` |
| `schema.py` | Pydantic-Modell `TBManifest` + `remote`, `instances`, `heartbeat_s`, `external_key_mode` | pydantic |
| `loader.py` | Laden, `${VAR:default}`, Default anlegen, atomar speichern unter Lock, `validate()` | pydantic, yaml |
| `remote.py` | Remote-Manifest holen, Instanz-Vertrag über HTTP (urllib) | stdlib |
| `instances.py` | `register_instance` / `heartbeat` / `unregister_instance` / `list_instances` | – |
| `converter.py` | Aus dem Manifest: `config.yaml`, `services.json`, `agent.json`, fehlende `.env`-Keys | – |
| `_fileio.py` | Prozessübergreifender Lock, atomares Schreiben (tmp + fsync + `os.replace`) | stdlib |
| `errors.py` | `ManifestError` → `ManifestValidationError`, `RemoteUnavailable`, `InstanceConflict` | – |

## `TB_HOME`: die eine Wurzel

Reihenfolge der Auflösung, bei jedem Aufruf neu (nicht gecacht):

| Stufe | Fall | `TB_HOME` |
|---|---|---|
| 1 | Env `TB_HOME` gesetzt | dieser Wert |
| 2 | Checkout (nicht unter `site-packages`) | Paketordner `toolboxv2/` |
| 3 | Installer-Installation (`uv-tools/` oder `.venv/` + `install.manifest`) | Installationsordner |
| 4 | sonst | AppData (`%LOCALAPPDATA%\toolboxv2`, `~/Library/Application Support/toolboxv2`, `~/.local/share/toolboxv2`) |

Layout unter `TB_HOME`:

```
tb-manifest.yaml       manifest.cache.yaml (letzter Remote-Stand)
.env                   config.yaml (vom Converter, für Worker)
.data/  .config/  .info/ (pids/, services.json, device-Schlüssel)
```

Relative Pfade im Manifest (`paths.*`) gelten ab `TB_HOME`, nie ab `cwd`.
Alte Envs (`TB_DATA_DIR`, `TB_INSTALL_DIR`, `TB_MANIFEST_DIR`, `TB_DIST_DIR`, `TOOLBOX_HOME`) haben keine Wirkung. `toolboxv2` warnt einmal auf stderr, wenn eine davon gesetzt ist.

## Laden: wer ist Master?

```
get_manifest()
  ├─ Datei fehlt?  → Default anlegen (strict, ohne app.profile)
  ├─ lokal lesen, ${VAR:default} auflösen, validieren
  ├─ remote.url leer → lokal ist Master
  └─ remote.url gesetzt → GET (X-Access-Code) → ok: Cache schreiben
                                               → weg: Cache → kein Cache: RemoteUnavailable
```

- Das Ergebnis wird im Prozess gecacht. Es wird neu geladen, wenn sich die mtime der Datei ändert oder `reload=True` gesetzt ist.
- Eine kaputte Datei wird **nie** durch den Default überschrieben (P7).

## `external_key_mode`

| Modus | Unbekannter Key |
|---|---|
| `open` (Default, wenn das Feld fehlt) | bleibt erhalten, `validate()` meldet `WARN:` |
| `strict` (`tb manifest init`, neuer Default) | `ManifestValidationError` mit Key-Pfad |

**Stand 2026-12:** Startet man über `tb`, legt das Mini-Onboarding (`init_onboarding.prepare_mini_failsafe` → `build_manifest`) die Datei an, bevor `get_manifest()` es tut. Es schreibt `TBManifest()` mit `open`. `strict` entsteht also nur über `get_manifest()` direkt oder über `tb manifest init --force`.

## Fehler

Alle Fehler erben von `ManifestError`. Aufrufer fangen `ManifestError` (nicht `Exception`), melden auf stderr und wählen einen definierten Rückfall.
