# utils-Umzug — Phase 2: Analyse

Stand: `34b3bd8` · 2026-12-31 · Lesezeit: 3 Minuten.

## 1. Was an brodcast und proxy hing

| Weg | hing an | Folge |
|---|---|---|
| `EventManager` (Mod) | `brodcast` | fällt mit; so steht es schon in tb_com, Specs §13 |
| `WhatsAppTb` | `EventManager` | umgehängt: läuft ohne |
| `tb -fg` | `proxy` | fällt mit, einziger Zweck war der Proxy |
| `tb -bg --kill` | `proxy` | stoppt jetzt den Prozess direkt |
| Daemon-Server auf Port 6587 | Proxy war der **einzige** Client | Server fällt mit |
| `security` | an keinem davon | bleibt unberührt |

Ersatz für Aufrufe in einen anderen Prozess ist `tb_com` (`register` / `run`).

## 2. Fundament-Fehler (jeder vor dem Umbau nachgestellt)

| Nr | Fehler | Folge |
|---|---|---|
| F1 | Der Daemon wartete nicht, der Prozess lief zu Ende | Dienst `daemon` (Autostart in **allen** Profilen) endete sofort |
| F2 | `tb -bg` startete `python -bgr` statt `python -m toolboxv2 -bgr` (`__compiled__` war auskommentiert) | Hintergrundprozess kam nie hoch, gemeldet wurde „started“ |
| F3 | `tb --kill` schrieb zuerst die eigene PID in die Datei, die es dann las | beendete sich selbst (Exit 137), der andere lief weiter |
| F4 | `--kill` beendete jede PID aus der Datei, auch wenn sie inzwischen einem fremden Programm gehörte | fremdes Programm weg |
| F5 | Port 6587: Vorgabe `0.0.0.0`, localhost ohne Prüfung; ohne `TB_R_KEY` war `{"key": null}` gültig | **Sicherheitslücke**: wäre für das ganze Netz offen gewesen, sobald F1 allein behoben worden wäre |
| F6 | `TB_TRAY_URL` zeigte auf 6587, dort antwortet kein HTTP | Worker meldeten ihren Zustand ins Leere |
| F7 | `ci` suchte die Version am falschen Ort | Bericht zeigte immer „?“ |
| F8 | `ags` in `cli_registry`; `e` nach dem `except` in `run_command`; `WindowsError` in `mkdocs` | `NameError` genau dann, wenn eine Meldung nötig wäre |
| F9 | Feature-Listen und `package-data` nannten Dateien, die es nicht gibt | Pakete still unvollständig |

## 3. Was dem Umzug nach tb_core im Weg steht

| Hindernis | Betrifft | Vorschlag |
|---|---|---|
| `tb_core` darf nicht aus `utils` importieren (Regel 16) | alles, was noch `get_app`, `Style` oder `cryp` braucht | zuerst Module ohne solche Importe |
| `file_handler` braucht `security/cryp`, das in utils bleibt | `file_handler`, `session` | Ver- und Entschlüsseln übergeben statt importieren, wie bei `ci` die Registry |
| `types.py` mischt Ergebnis, Request, App-Typ und Argumente | 86 Nutzer | vor dem Umzug teilen |
| `toolbox.py` hat K1–K12 | 81 Nutzer | mit dem neuen Kern beheben, nicht im alten (OODA 1) |

**Reihenfolge, die ohne Umwege geht:** `ci` (erledigt) → `code_paths`, `cache`, `exe_bg`, `legacy_value`, `singelton_class`, `terminal` → `user_apps`, `interface_registry`, `profile`, `feature_manager` → `types` teilen → `file_handler`, `session` → `toolbox`.
