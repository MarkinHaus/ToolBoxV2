# tb_manifest — Verwendung

```python
from toolboxv2 import tb_manifest as tm
```

## 1. Grundregeln

| Tu das | Nicht das |
|---|---|
| `tm.data_root()`, `tm.info_dir()`, `tm.pids_dir()`, `tm.env_file()`, `tm.resolve(p)` | Pfade aus `tb_root_dir`, `cwd`, `Path.home()` oder Envs zusammensetzen |
| `tm.get_manifest()` (gecacht, lädt bei geänderter Datei neu) | die YAML-Datei selbst lesen |
| Pfade mit `/` oder `os.path.join` bilden | Strings mit `"\\"` verketten (erzeugte unter Linux `.info\`) |
| `except tm.ManifestError as e:` → stderr + definierter Rückfall | `except Exception: pass` |
| `TB_HOME` als Env **vor** dem Prozessstart setzen | `TB_HOME` in die `.env` schreiben: Die `.env` wird erst gefunden, wenn `TB_HOME` feststeht |

## 2. Lebenszyklus — Pflicht für jede Anwendung

Die Lebenszyklus-Funktionen von `tb_manifest` **müssen im Lebenszyklus der Anwendung aufgerufen werden**. Das Paket ist passiv: Es startet keinen Thread und keinen Takt. Ruft die Anwendung eine Phase nicht auf, fehlt sie einfach. Eine Instanz, die sich nie registriert, existiert für andere nicht. Eine, die sich nie abmeldet, gilt bis zum Timeout als online.

| Phase | Aufruf | Wo heute | Stand |
|---|---|---|---|
| 1 Prozessstart | `paths.env_file()` → `load_dotenv`, Warnung bei alten Envs | `toolboxv2/__init__.py` | verdrahtet |
| 2 App-Init | `tm.get_manifest()` einmal, Ergebnis an `app.manifest`; `ManifestError` → Meldung + `TBManifest()` | `utils/toolbox.py` (`App.__init__`) | verdrahtet |
| 3 Config ableiten | nach jeder Manifest-Änderung **und** vor dem Worker-Start: `tm.ConfigConverter(m).apply_all(app_data_dir=app.data_dir)` | `tb manifest apply`, Wizard, Dashboard, `toolbox_admin` | verdrahtet (manuell) |
| 4 Instanz anmelden | `tm.register_instance(app.id, "<host>:<port>", "leader" \| "follower")`, sobald die Com-Adresse gebunden ist | — | **offen** (tb_core) |
| 5 Takt | `tm.heartbeat(app.id)` alle `m.heartbeat_s` Sekunden, solange `app.alive` | — | **offen** (tb_core) |
| 6 Abmelden | `tm.unregister_instance(app.id)` in `App.a_exit()` / `exit()`, **vor** dem Abbau | — | **offen** (tb_core) |

### Muster für 4–6

```python
import asyncio
import sys
from toolboxv2 import tb_manifest as tm

async def manifest_lifecycle(app, com_address: str, role: str = "follower"):
    m = tm.get_manifest()
    try:
        tm.register_instance(app.id, com_address, role)          # 4
    except tm.InstanceConflict as e:                              # es gibt schon einen online Leader
        print(f"[tb] {e} -> starte als follower", file=sys.stderr)
        tm.register_instance(app.id, com_address, "follower")
    try:
        while app.alive:                                          # 5
            await asyncio.sleep(m.heartbeat_s)
            try:
                tm.heartbeat(app.id)
            except tm.RemoteUnavailable as e:                     # Remote weg: melden, weiter takten
                print(f"[tb] heartbeat: {e}", file=sys.stderr)
    finally:
        tm.unregister_instance(app.id)                            # 6
```

Regeln dazu:

- **Online** heißt: `last_seen` ist höchstens 3 × `heartbeat_s` alt. Ein offline Leader wird beim nächsten `register_instance(..., "leader")` ersetzt.
- `heartbeat()` mit `remote.url` sendet die Daten aus dem `register_instance()` **desselben Prozesses**. Deshalb gilt: zuerst anmelden, dann takten.
- Lokal ändern die drei Funktionen nur den Block `instances`. `${VAR}` und unbekannte Keys bleiben roh.

## 3. Häufige Aufgaben

| Aufgabe | Code / Befehl |
|---|---|
| Wert lesen | `tm.get_manifest().app.profile` |
| ganzes Manifest speichern | `tm.save_manifest(m)`: atomar unter Lock; Werte, die noch ihrer `${VAR}`-Vorlage entsprechen, bleiben `${VAR}` (P9), selbst gesetzte Werte werden direkt geschrieben |
| Manifest an anderen Ort schreiben (z. B. Container) | `tm.save_manifest(m, path=ziel, template_from=tm.manifest_file())`, Werte der `${VAR}` mit `append_env_vars(ziel.parent / ".env", …)` daneben |
| einen Wert setzen und `${VAR}` behalten | `tb manifest set <key> <wert>` |
| prüfen | `ok, msgs = tm.validate()`; Meldungen beginnen mit `ERROR:`/`WARN:` |
| neu anlegen (strict) | `tb manifest init` |
| Configs erzeugen | `tb manifest apply` (`--dry-run` zeigt die Ziele) |
| Instanzen ansehen | `tm.list_instances()` (online) / `tm.list_instances(online_only=False)` |
| relativen Manifest-Pfad auflösen | `tm.resolve(m.paths.dist_dir)` → ab `TB_HOME` |

## 4. Betrieb

| Umgebung | `TB_HOME` | Hinweis |
|---|---|---|
| Dev-Checkout | `toolboxv2/` | `.env` liegt in `toolboxv2/.env`, nicht in der Repo-Wurzel |
| Installer | Installationsordner | gefunden über `install.manifest`; der Installer setzt **kein** globales `TB_HOME` |
| pip/uv ohne Installer | AppData | erster Start legt das Manifest an (`strict`, ohne Profil → Onboarding folgt) |
| Docker/Compose | `/data` (Volume) | `ENV TB_HOME=/data` im Image, Daten in `/data/.data` |
| Tests | Temp-Ordner | `tests/conftest.py` setzt `TB_HOME` |

Remote-Master: `remote.url` + `remote.access_code` im lokalen Manifest. Nicht erreichbar → `manifest.cache.yaml`. Fehlt auch der Cache → `RemoteUnavailable`.
