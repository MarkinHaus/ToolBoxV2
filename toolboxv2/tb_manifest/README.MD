# tb_manifest

Die **einzige Referenz auf das Daten-System** der ToolBox: wo alles liegt (`TB_HOME`), was konfiguriert ist (Manifest), wer läuft (Instanzen).

## Aufgabengebiet

- **Pfade**: einzige Env `TB_HOME`. Ohne die Env gilt: Checkout → `toolboxv2/`, Installation → Installer-Ordner, sonst AppData. Ersetzt `_state_dir.py`.
- **Manifest**: `tb-manifest.yaml` laden, validieren, atomar speichern. `external_key_mode: open|strict` legt fest, wie unbekannte Keys behandelt werden.
- **Remote**: `remote.url` + `access_code` → Manifest von remote holen. Ist remote nicht erreichbar, gilt der lokale Cache.
- **Instanzen**: Leader/Follower tragen sich mit ihrer com-Adresse ein und wieder aus.
- **Converter**: erzeugt `config.yaml`, `services.json`, `agent.json` aus dem Manifest.

Nicht hier: ServiceManager (`utils/clis/`), Heartbeat-Takt (tb_core), Remote-Server (tb_web/tb_com).

## Public API (Kurzform)

```python
from toolboxv2 import tb_manifest as tm
tm.home(); tm.env_file(); tm.data_root(); tm.resolve("./dist")
m = tm.get_manifest(); tm.save_manifest(m); ok, msgs = tm.validate()
tm.register_instance("main-pc", "192.168.0.44:9000", "leader"); tm.heartbeat("main-pc")
tm.list_instances(); tm.unregister_instance("main-pc")
```

## Status

- [x] OODA 1 Analyse — [OODA1_analyse.md](OODA1_analyse.md)
- [x] OODA 2 Specs — [specs.md](specs.md) (Review: Markin)
- [x] OODA 3 Tests — `tests/` (eingefroren, Änderungen nur mit OK)
  `python -m unittest discover -s toolboxv2/tb_manifest/tests -t .`
- [x] OODA 4 Implementierung + Migration, `utils/manifest/` und `_state_dir.py` gelöscht — [OODA4_bericht.md](OODA4_bericht.md)
- [x] OODA 5 Betriebsvalidierung (Wheel, Installer, Tauri, Docker), Altnutzer-Warnung — [OODA5_bericht.md](OODA5_bericht.md)
