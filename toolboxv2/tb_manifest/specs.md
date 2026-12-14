# tb_manifest — Specs

## 1. Standort
- **Einzige Env: `TB_HOME`** — Wurzel für `tb-manifest.yaml` + `manifest.cache.yaml`.
- Alle bisherigen Manifest-Envs (`TB_MANIFEST_DIR` u. a.) werden entfernt.
- `TB_HOME` nicht gesetzt → AppData-Fallback (cross-plattform), Default-Manifest wird angelegt.

## 2. Lokales Manifest
```yaml
manifest_version: "1.0.0"
remote:                # optional
  url: ""              # http(s)://<host>:<port>/manifest — später auch tb_com-URL
  access_code: ""      # Abruf-Autorisierung
instances:             # tragen sich selbst ein
  - id: "main-pc"
    com_address: "192.168.0.44:<port>"
    role: leader        # leader | follower
    last_seen: "2026-12-14T16:30:00"
```

## 3. Remote-Flow
- `remote.url` gesetzt → Manifest laden (`access_code` als Header `X-Access-Code`), lokal cachen.
- Remote nicht erreichbar → Cache. Kein Cache → Fehler mit klarem Hinweis.
- `remote.url` leer → lokales Manifest ist Master.

## 4. Leader/Follower
- Start: `register_instance(id, com_address, role)`, Heartbeat aktualisiert `last_seen`.
- Stop: `unregister_instance(id)`. Fallback: `last_seen` älter als 3 Heartbeat-Intervalle = offline.
- Effekt: Leader und Follower sehen sich im selben Manifest → direkt verbunden.

## 5. Public API (`tb_manifest/__init__.py`)
| Funktion | Zweck |
|---|---|
| `get_manifest() -> Manifest` | remote > Cache > lokal |
| `register_instance(id, com_address, role)` | Eintrag + Heartbeat |
| `unregister_instance(id)` | Eintrag entfernen |
| `validate() -> (bool, list[str])` | Schema-Check |

Intern: `load_remote()`, `cache_write()`, `save_local()`.

## 6. Tests (nächster Schritt, vor dem Code)
- `TB_HOME` gesetzt → Manifest gefunden; nicht gesetzt → Fallback/Default.
- `remote.url` erreichbar → remote geliefert + Cache geschrieben; nicht erreichbar → Cache; nichts → Fehler.
- register/unregister → Einträge korrekt, Heartbeat-Timeout markiert offline.
- `validate()` → Fehlerliste bei fehlenden Pflichtfeldern.
- `TB_MANIFEST_DIR` hat keinen Effekt mehr.

## 7. Migration (komplett von `toolboxv2/utils/manifest/`)
- Übernehmen: `schema.py`, `loader.py`, `converter.py`, `service_manager.py` → anpassen (nur `TB_HOME`, Remote-Block, Instances).
- Aufrufer umstellen: `toolboxv2/__init__.py:239-244`, `_state_dir.py:122`, Tests `test_state_dir.py`, `test_a3/a4_betriebsbefunde.py`.
- Danach `toolboxv2/utils/manifest/` löschen.
