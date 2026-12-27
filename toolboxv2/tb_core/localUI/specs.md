# localUI — Specs (OODA 2, **Entwurf, wartet auf Freigabe**)

Grundlage: `OODA1_analyse.md`. Nach der Freigabe ist diese Datei die Source of Truth. Ansehen: `mockup.html` (nur Optik, wird in OODA 4 gelöscht).

## 1. Entscheidungen

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Zwei getrennte Oberflächen. **Server:** `tb workers start` → SimpleCore Web (`fast/local_ui.py`), bleibt unverändert. **Lokal:** localUI, ersetzt SimpleCore Web überall, wo ein Nutzer lokal arbeitet | Owner 1, 9 |
| E2 | Neuer Befehl `tb local-ui`: startet localUI und öffnet den Browser. Umgestellt werden auch `launch_ui` (`tb -init web`, Rückfall von `tb gui`), der Desktop-Sidecar (`tauri_integration`), das Tray und „Open web UI“ in `local-cli` | E1 |
| E3 | Ist `dist` gebaut, bietet localUI im Profi-Modus einen Link „Web-Dashboard“ (`mount_dist`). Ohne `dist` fehlt der Link; sonst ändert sich nichts | Owner 1 |
| E4 | Lokal ohne Anmeldung (`require_device_account=False`). Verknüpfen geht freiwillig unter Einstellungen über die vorhandene Seite `/account`. Beim ersten Start erscheint weiter `/setup` | Owner 5 |
| E5 | Technik: FastTB, HTML/CSS/JS ohne Build, keine neue Abhängigkeit, nichts aus dem Internet. Optik: Paper-Stil aus tbjs, hell und dunkel. Texte Deutsch | Auftrag, A1 |
| E6 | Neues liegt in `TB_HOME/mods` und `TB_HOME/flows` (`manifest.paths.mods_dir`, neu `flows_dir`). Suchreihenfolge überall gleich, auch im Terminal: Paket → `TB_HOME` → `EXTERNAL_PATH_RUNNABLE`. Behebt F10. Bei gleichem Namen gewinnt der erste, mit Warnung | Owner 7 |
| E7 | F1 wird im `ModManager` behoben. localUI nutzt dieselben 7 Vorlagen | Owner 8 |
| E8 | Kombinieren auf einem Raster: Blöcke rasten untereinander ein; „Wenn“ und „Für jedes“ umschließen andere. Jeder Eingang nimmt einen festen Wert oder das Ergebnis eines früheren Blocks | Owner 2 |
| E9 | Ein gespeicherter Ablauf **ist** ein echter Flow: eine `.py` mit `NAME`, `BLOCKS` (reine Daten) und `run()`. Startbar mit `tb -m <name>`. Kein erzeugter Code, der von den Blöcken abweichen kann | Owner 2 |
| E10 | Tastatur und Touch: Jeder Block lässt sich auch ohne Ziehen über „+“ einfügen und verschieben | A5 |
| E11 | FastTB-Apps lassen sich in beiden Ansichten in die Sammlung legen und öffnen. Quelle ist nur die Registry (`feature.yaml`) sowie Mods mit einer FastTB-`app` | Owner 3 |
| E12 | Gibt eine Funktion oder ein Flow HTML zurück, zeigt localUI es an, abgeschottet nach §6 | Owner 3 |
| E13 | Auslöser: Knopf · Zeitplan (alle n Minuten oder Uhrzeit + Wochentage) · nach anderem Ablauf (Erfolg/Fehler/immer). Läuft nur, solange localUI läuft; Verpasstes wird angezeigt, nicht nachgeholt. Kettentiefe höchstens 10 | Owner 6 |
| E14 | Tipps kommen aus festen lokalen Regeln. Höchstens einer sichtbar, eine Zeile, nie als Popup; einmal weggeklickt kommt er nicht wieder | Auftrag |
| E15 | Ansehen führt nie Code aus: Mods und Flows werden per `ast` gelesen. Geladen wird erst beim Ausführen (F2, F4) | A3 |
| E16 | Ausgeführt wird in **einem** eigenen Kindprozess (`runner`). Absturz, Hänger oder `pip install` eines Mods treffen die UI nicht | F2 |

## 2. Die zwei Ansichten

| | Einfach (Standard) | Profi |
|---|---|---|
| Startseite | „Meine Sammlung“: Karten mit Name, einem Satz, Knopf **Starten** | links Katalog, Mitte Raster, rechts Details |
| Hinzufügen | ein Suchfeld über Funktionen, Flows, Mods, Apps | dazu Filter: Mod, Art, API, Quelle, Zustand |
| Erstellen | „Neu“ → Mod aus Vorlage oder Ablauf aus Schritten (Liste) | dazu Raster, Auslöser, alle Vorlagen, Quelltext ansehen |
| Ausführen | Formular nur mit Pflichtfeldern, Rest hinter „Mehr“ | alle Parameter, Rohausgabe, Verlauf, Log |
| Nicht direkt aufrufbar (153 mit `request`) | ausgeblendet | sichtbar, mit Grund |

Der Umschalter sitzt oben rechts. Er wechselt ohne Neuladen, behält Auswahl und Eingaben und merkt sich die Wahl.

## 3. Dateien

| Datei | Inhalt |
|---|---|
| `app.py` | FastTB-App, Routen §5, `main()` für `tb local-ui` |
| `catalog.py` | Bestand per `ast` lesen: Mods, Funktionen, Flows, Apps |
| `store.py` | Sammlung, Verlauf, Auslöser, Tipps, Ansicht in `tb_data` (Namespace `localui`) |
| `runner.py` | Kindprozess: laden, ausführen, Ausgabe streamen, stoppen |
| `blocks.py` | Blockmodell prüfen, ausführen, als Flow speichern und lesen |
| `triggers.py` | Zeitplan und „nach anderem Ablauf“ |
| `tips.py` | Regeln für Tipps |
| `static/` | `index.html`, `app.css`, `app.js`, `grid.js`, `frame.js` |

Kein `pyproject.toml`: localUI ist Teil von `tb_core`, nicht ein eigener Baustein.

## 4. Blöcke

| Block | Felder |
|---|---|
| Start | Eingaben des Ablaufs: Name, Typ, Vorgabe |
| Funktion | `Mod.funktion`, Parameter (auch isaa) |
| Flow | Name, Parameter |
| Wert | Name, Wert |
| Text | Vorlage mit `{name}` |
| Wenn / Sonst | Vergleich: gleich, ungleich, größer, kleiner, enthält, leer |
| Für jedes | Liste; Ergebnis ist die Liste der Einzelergebnisse; höchstens 1000 |
| Ausgabe | Text, Tabelle oder HTML |

Kein `eval`, keine freien Ausdrücke. Schlägt ein Block fehl, stoppt der Ablauf; der Block wird markiert und zeigt die Meldung. Eigener Code gehört in einen Mod.

## 5. API (alle Routen nur Loopback, Schreiben nur per POST)

| Route | Zweck |
|---|---|
| `GET /` · `/setup` · `/account` | UI, Einrichtung, Konto |
| `GET /api/local/ping` | `{"app": "localui"}`; `tb local-ui` erkennt damit eine laufende Instanz |
| `GET /api/local/catalog` | alles, was es gibt; mit `errors` statt stillem Weglassen |
| `GET /api/local/source?kind=&name=` | Quelltext, nur für Einträge aus dem Katalog |
| `GET /api/local/state` · `POST …/state` | Sammlung, Ansicht, Tipps |
| `POST /api/local/run` · `…/stop` | starten → `run_id`; stoppen |
| `GET /api/local/events` | SSE: Ausgabe, Ergebnis, Fehler |
| `GET /api/local/runs` | Verlauf, letzte 200, ohne Werte von Geheimfeldern |
| `POST /api/local/mod` · `…/flow` | erstellen; vorhandene Namen → Fehler, nie überschreiben |
| `POST /api/local/flow/save` · `…/delete` | nur Abläufe, die localUI erstellt hat |
| `POST /api/local/trigger` | Auslöser setzen, pausieren, löschen |

## 6. Sicherheit

| Regel | Verhalten |
|---|---|
| Zugriff | Peer **und** Host Loopback (`_ensure_local`), CSRF-Prüfung von FastTB |
| Namen | Mods und Flows: `[A-Za-z_][A-Za-z0-9_]*`, höchstens 64 Zeichen, kein Python-Schlüsselwort |
| HTML-Ausgabe | iframe mit `sandbox="allow-scripts allow-forms"` ohne `allow-same-origin`, CSP ohne Netzzugriff. Grund: HTML aus dem Internet oder von einem Agenten darf nicht im Namen der UI Code starten |
| Interaktives HTML | `hx-get`, `hx-post`, `hx-target`, `hx-swap`, `hx-trigger`, `hx-vals` laufen über `frame.js`. Erlaubt sind nur Funktionen **desselben** Mods bzw. derselbe Flow |
| Geheimfelder | Parameter mit `password`, `token`, `secret`, `key` im Namen: verdeckte Eingabe, nie im Verlauf |

## 7. Verhalten

| Fall | Ergebnis |
|---|---|
| Port 8467 frei | localUI startet dort |
| localUI läuft schon | `tb local-ui` öffnet nur den Browser |
| 8467 von etwas anderem belegt (z. B. Server) | nächster freier Port, URL steht im Terminal |
| `waitress` fehlt | eine Zeile mit `pip install "toolboxv2[web]"`, Exit-Code 1 |
| Mod mit Syntax- oder Ladefehler | bleibt sichtbar, mit der Meldung |
| Flow braucht ein Terminal (`input()`, `prompt_toolkit`) | kein Start-Knopf, stattdessen der Befehl zum Kopieren |
| Stopp | erst Abbruch; nach 3 s wird der Runner neu gestartet, mitbetroffene Läufe werden als „abgebrochen“ geführt |
| Runner stürzt ab | Lauf zeigt den Fehler, Runner startet beim nächsten Lauf neu |
| Zeitgrenze | 300 s je Lauf, im Profi-Modus je Ablauf änderbar |

## 8. Grenzwerte (gemessen in OODA 5)

| Was | Ziel |
|---|---|
| Startseite nach Serverstart nutzbar | < 1 s |
| Katalog über alle Mods | < 2 s, danach aus dem Zwischenspeicher < 100 ms |
| Umschalten der Ansicht | < 100 ms |
| Kleinste Breite | 360 px, ohne seitliches Scrollen (Raster scrollt in sich) |

## 9. Änderungen außerhalb von localUI

| Datei | Änderung |
|---|---|
| `mods/CloudM/ModManager.py` | E7 |
| `utils/toolbox.py`, `flows/__init__.py` | E6, eine gemeinsame Pfadliste |
| `tb_manifest/schema.py` | Feld `paths.flows_dir` (Vorgabe `./flows`) |
| `__main__.py` | Runner `local-ui` |
| `init_onboarding.py`, `tauri_integration.py`, `fallback_tray.py`, `local_cli.py` | E2 |
| `conftest.py`, `pyproject.toml` | Testbereich `localui`; `static/` ins Wheel, `tests/` nicht |

Nicht angefasst, nur gemeldet: F5, F6, F9, F13.

## 10. Abnahme

| OODA | Nachweis |
|---|---|
| 3 | Tests je E-Punkt, erst rot, mit Gegenprobe; danach eingefroren |
| 4 | Tests grün; Baseline: neu rot 0 |
| 5 | Wheel in frischer venv, Browser hell/dunkel/360 px, Tastatur, Absturz und Neustart, Zeitplan echt gelaufen, vorhandenes `TB_HOME`. Tauri und Windows, soweit hier möglich, sonst „blockiert“ mit Grund |

## 11. Bitte ausdrücklich bestätigen

| # | Punkt | Vorschlag |
|---|---|---|
| W1 | Name des Befehls | `tb local-ui`, passend zu `tb local-cli`. Nicht `tb ui`: Die CLI erkennt Befehle an jeder Stelle, `tb -c isaa ui` würde abgefangen |
| W2 | `tb` ohne Argument | bleibt das Terminal-Menü |
| W3 | Kein freier Code-Block im Raster | eigener Code nur als Mod |
| W4 | Neues Feld `paths.flows_dir` in `tb_manifest`, einem abgeschlossenen Baustein | ja |
