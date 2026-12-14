# tb_manifest

Das Manifest ist die **einzige Referenz aufs Daten-System** (Config, Instanzen, Services).

## Aufgabengebiet

- Findet das Manifest unter `TB_HOME` (einzige Env-Variable) oder im AppData-Fallback (cross-plattform).
- **Remote-Manifest**: im lokalen Manifest stehen `url` (später auch eine tb_com-URL) + `access_code` → Manifest wird von remote geholt, lokal gecacht.
- **Leader/Follower**: jede laufende Instanz trägt sich mit com-Adresse im Manifest ein und raus, wenn sie stoppt.
  → Haupt-PC = Leader, PC2 = Follower: beide als Home-Server nutzbar, direkt miteinander verbunden.

## Public API

| Funktion | Zweck |
|---|---|
| `get_manifest()` | effektives Manifest: remote > Cache > lokal |
| `register_instance(id, com_address, role)` | Instanz eintragen + Heartbeat |
| `unregister_instance(id)` | Instanz austragen |
| `validate()` | Schema-Check |

## Status

- [x] README + Specs (Review: Markin)
- [ ] Tests
- [ ] Migration von `toolboxv2/utils/manifest/` → `tb_manifest`, anpassen, altes Paket löschen

Details: [specs.md](specs.md)
