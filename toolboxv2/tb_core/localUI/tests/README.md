# Tests von localUI (OODA 3)

Ausführen: `tb --test localui`, mit Browser: `PW_CHROMIUM=<Pfad> tb --test localui --online`. Nach der Freigabe eingefroren.

| Datei | Prüft | Tests | Stufe |
|---|---|---|---|
| `test_blocks` | E8, E9: Blöcke prüfen, ausführen, speichern | 25 | fast |
| `test_catalog` | E6, E11, E15, E22: Bestand lesen, nichts ausführen, isaa ausblenden | 12 | fast |
| `test_triggers` | E13: Termine, Verpasstes, Ketten | 12 | fast |
| `test_tips` | E14, E22 | 7 | fast |
| `test_style` | E5, E17: Tokens wie tbjs, nichts aus dem Internet | 2 | fast |
| `test_menu` | E19: Suche; Menü im Pseudo-Terminal | 8 | fast + slow |
| `test_server` | §5–§7: ausführen, anlegen, Auslöser, Sicherheit, Neustart | 32 | slow |
| `test_start` | E2, E4, §7: Start, Port belegt, `waitress` fehlt | 7 | slow |
| `test_paths` | E6, E7: `TB_HOME`, Manifest, 7 Vorlagen | 7 | slow |
| `test_isaa` | E20–E22: echter Agent, Modell-Double | 7 | slow |
| `test_browser` | §2, §6, §8, E10, E12, E22 | 10 | online |

## Nachweis

| Prüfung | Ergebnis |
|---|---|
| Stand ohne Produktcode | alles rot, außer zwei Wächtern, die heute schon gelten: Paket-Mods laden, `tb -c CloudM ui` startet keine UI |
| Logiktests gegen einen Prototyp (nicht im Repo) | 60 von 60 grün |
| Gegenprobe: Fehler in den Prototyp eingebaut | 49 von 50 rot; der letzte ändert das Verhalten nicht |
| Server-, Menü-, isaa- und Browser-Tests | **nur rot gesehen.** Gegenprobe folgt in OODA 4, sobald es den Server gibt |

Beim ersten Rot-Lauf waren sechs Tests aus dem falschen Grund rot (Ausgabe der App hinter dem Ergebnis). Das ist behoben.

## Folgen für OODA 4

| Punkt | Grund |
|---|---|
| `tests/test_tray_start_local_ui.py` erwartet `tb workers start` | E2 stellt das Tray auf `tb local-ui` um; der Test muss dann mit |
| isaa hat schon das Tool `createJob` | Damit kann isaa auch ohne localUI Daueraufträge anlegen. Für Fragen aus localUI wird es gesperrt, sonst gilt die Grenze aus §4a nicht |
