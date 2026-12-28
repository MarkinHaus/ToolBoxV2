# OODA 4: Bauen (localUI)

Specs: [`specs.md`](specs.md). Start: `tb local-ui` (Browser), `tb` (Terminal).

## Was wo liegt

| Datei | Aufgabe | Specs |
|---|---|---|
| `app.py` | Routen, `serve()`, `make_wsgi()` für den Desktop-Worker | §5–§7 |
| `service.py` | Läufe, Verlauf, Auslöser, Mods und Abläufe anlegen | E13, E18 |
| `runner.py` | Kindprozess, der fremden Code lädt und ausführt | E16 |
| `catalog.py`, `blocks.py`, `triggers.py`, `tips.py`, `store.py` | Bestand, Blöcke, Termine, Tipps, Speicher | §3, §4 |
| `flow_tools.py` | fünf Tools, mit denen isaa Abläufe baut und ändert | E20 |
| `static/` | beide Ansichten, ohne fremde Bibliothek | §2 |
| `../localCLI/menu.py` | Terminal-Menü auf derselben Logik | E19 |
| `utils/system/code_paths.py` | eine Liste aller Orte für Mods und Flows | E6 |

## Umgestellt und gelöscht

| Was | Jetzt |
|---|---|
| `launch_ui`, Tray, Desktop-Worker | öffnen localUI statt SimpleCore Web |
| Menüteil von `utils/clis/local_cli.py` (312 Zeilen) | gelöscht, `tb local-cli` öffnet das neue Menü; `login()` bleibt |
| Mods und Flows unter `TB_HOME` | werden überall geladen, auch von `tb -m` und `tb -c` |
| 7 Vorlagen des ModManagers | gehen wieder; `{`, `}` im Code störten das Einsetzen |
| `mockup.html` | gelöscht |

## Tests

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests | 127 von 129 grün. Die zwei roten haben einen Fehler im Test selbst, siehe unten |
| Neu in `toolboxv2/tests/test_localui/` | 17: Browser, Menü, Sperre für Daueraufträge, alle grün |
| Gegenprobe an Server, Runner, Menü, Oberfläche | 36 Fehler eingebaut, 34 rot. Die zwei übrigen ändern nichts: Eine zweite Prüfung an anderer Stelle fängt sie auf |
| Bereiche core, mini, web, clis, manifest, tb_logger, data, exotic, container, desktop, isaa gegen den Stand davor | neu rot: 0 |

Die Gegenprobe fand fünf Lücken in den eingefrorenen Tests. Die neuen Tests schließen sie.

**Offen, Freigabe nötig:** In `test_isaa.py` heißt der erste Parameter der Hilfsfunktion `call(name, **kw)` so wie ein Parameter der Tools. `call("create_flow", name=…)` bricht deshalb mit `TypeError` ab, bevor das Tool läuft: `test_create_read_edit`, `test_mistakes_come_back_as_text_and_save_nothing`. Mit `call(tool, /, **kw)` sind alle 7 grün (in einer Kopie geprüft).

In `test_menu.py` zählt `quit()` Runden statt Zeit und meldet unter Last selten „Menue endet nicht“, obwohl das Menü endet. Vorschlag: dieselbe Fassung wie in `test_menu_more.py`.

**Angepasste ältere Tests:** `tests/test_tray_start_local_ui.py` (Befehl heißt jetzt `tb local-ui`) und `test_serve_local_ui_mountet_tray_api` (prüft die echte Tray-Schnittstelle statt eines Nachbaus).

## Gemessen

| Was | Ziel | Wert |
|---|---|---|
| Katalog über alle Mods, erstes Mal | < 2 s | 1,2 s |
| Katalog danach | < 100 ms | 30 ms |
| Umschalten, erste Karte | < 100 ms, < 1 s | eingehalten (`test_browser`) |

## Gesehen, nicht angefasst

| Fund | Folge |
|---|---|
| Der JobScheduler von isaa startet in jedem Prozess, der isaa lädt, ohne Sperre | Daueraufträge von isaa können doppelt laufen, wenn localUI und `icli` offen sind |
| FastTB-Apps laufen im Server-Prozess, nicht im Runner | Eine App, die abstürzt, nimmt localUI mit |
| `app.get_all_mods()` nennt nur Mods des Pakets | Alte Listen zeigen eigene Mods nicht; localUI liest selbst |
| `flows/__init__.py`: `if gezielt in flows_dict_` vergleicht einen Wahrheitswert mit Namen | ohne Wirkung |
| F5, F6, F9, F13, F14 aus `OODA1_analyse.md` | unverändert |

## Noch nicht geprüft (OODA 5)

Wheel in frischer venv, Windows, Tauri, ein echtes Modell.

## Leeres Feld „Jetzt dran“ (Übersicht)

Die Seite kommt von der Platte, der Server behält seinen Code im Speicher. Nach einem Update lief der alte Server weiter, `tb local-ui` öffnete ihn wortlos, und der neuen Seite fehlte `chooser` in seiner Antwort.

| Was | Jetzt |
|---|---|
| Server älter als die Dateien | Hinweis oben auf der Seite; `tb local-ui` nennt die PID (`heartbeat.outdated`) |
| Ein Teil der Übersicht lädt nicht | Grund und „Nochmal“ stehen im Feld statt einer leeren Fläche |
| Schmale Karten | umgebrochene Knöpfe bleiben rechts |

Nachgestellt mit dem Python-Stand vor `d575db2` und der neuen Seite. Tests: `tests/test_localui/test_outdated.py`.

## Block „Wert“ und Sprache

| Was | Jetzt |
|---|---|
| Wert-Block | bietet die Felder der folgenden Funktion an, auch für `BaseModel` und eigene Klassen (specs §4c) |
| Sprache | `app.language` im Manifest, `de` oder `en`, für Web und CLI (specs §4d) |

Tests: `test_shapes.py`, `test_value_block_ui.py`, `test_language.py`, `test_language_ui.py`. Gefunden beim Übersetzen: Die Gruppen im CLI-Studio
kamen aus zwei Listen; auf Englisch fehlten dadurch drei. Behoben.

## `/setup` und `/account` in zwei Sprachen

| Fund | Behoben |
|---|---|
| `/setup` im Browser war nie abzuschließen: Die Seite wartete auf `state.ok`, das der Server nicht schickt | ja |
| Nach einem Fehler führte „Schließen“ trotzdem auf „Installation abgeschlossen“, in der Desktop-App auch nach einem gescheiterten Installer | ja |
| Ein alter Entwurf überschrieb beim zweiten Einrichten, was seitdem im Manifest geändert wurde | ja |
| Angaben ohne Prüfung (Architektur, freier Speicher, Version) und Modul-Häkchen ohne Wirkung | entfernt |
| `/account` zeigte „Waiting for login“, bevor jemand geklickt hat | ja |

Nicht geprüft: die gebaute Desktop-App und `installer.ps1` unter Windows (nur Seite, Rust-Funktion und `installer.sh`).

## Block „Wert“ und Sprache

| Was | Jetzt |
|---|---|
| Wert-Block | bietet die Felder der folgenden Funktion an, auch für `BaseModel` und eigene Klassen (specs §4c) |
| Sprache | `app.language` im Manifest, `de` oder `en`, für Web und CLI (specs §4d) |

Tests: `test_shapes.py`, `test_value_block_ui.py`, `test_language.py`, `test_language_ui.py`. Gefunden beim Übersetzen: Die Gruppen im CLI-Studio
kamen aus zwei Listen; auf Englisch fehlten dadurch drei. Behoben.
