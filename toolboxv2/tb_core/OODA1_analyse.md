# OODA 1: Analyse tb_core (Umzug von `toolbox.py`)

Lesezeit: 6 Minuten. Stand 2026-12-29, `master` `cdff914` (mit `tb_web`), am Kern nichts geändert. Alle Funde sind mit echtem Lauf belegt (Linux, Python 3.12). **Gate: deine Antworten auf §6.**

## 1. Auftrag

`tb_core` wird die Hauptinstanz: das globale App-Objekt, die Bausteine darin, der Lebenslauf von Mods und Flows. Umziehen sollen `utils/toolbox.py` und das Nötigste aus `utils`. localUI, localCLI und cliAdapter wohnen schon dort.

## 2. Bestand

| Datei | Zeilen | Inhalt |
|---|---|---|
| `utils/toolbox.py` | 2 734 | eine Klasse `App`, 83 Methoden |
| `utils/system/types.py` | 3 424 | `Result`, Request-Typen und `AppType`: 1 470 Zeilen, meist Doppel von `App`, dazu Testläufer, Messwerte, OpenAPI |
| `utils/system/main_tool.py`, `getting_and_closing_app.py` | 326 | `MainTool`, `get_app`, Beenden |
| `toolboxv2/__init__.py` | über 460 | lädt alles sofort |

| Aufgabe in `App` | Methoden | Zeilen |
|---|---|---|
| Mods laden und entladen | 28 | 693 |
| Funktionen aufrufen | 17 | 667 |
| Funktionen registrieren | 7 | 455 |
| Schleife, Hintergrund, Ende | 11 | 311 |
| Web | 6 | 164 |
| Rest: Start, Ausgabe, Name, Flows | 14 | 287 |

## 3. Was die Aufrufer wirklich nutzen (697 Dateien ohne Tests)

| Genutzt | Dateien |
|---|---|
| `get_app` | 165 |
| `app.tb` / `export` | 59 / 5, zusammen rund 400 Dekoratoren |
| `get_mod` / `run_any` / `a_run_any` | 50 / 24 / 23 |
| `data_dir` / `logger` / `id` / `print` | 37 / 31 / 22 / 17 |
| `run_bg_task_advanced` / `run_bg_task` | 8 / 2 |
| `config_fh` | 8 |

Wer diese Namen behält, muss keinen Mod ändern. Von den 25 Optionen des Dekorators tragen sieben fast alles: `mod_name`, `api`, `version`, `name`, `request_as_kwarg`, `api_methods`, `test`.

**Ohne gefundenen Aufrufer:** `app.run` (111 Zeilen), `init_mod`, `wait_for_bg_tasks`, `run_local`, `_copy_load` (nur intern, nie ausgelöst), `_initialize_network`. Aufrufe über `getattr` sind nicht geprüft.

## 4. Gemessen

| Was | Wert |
|---|---|
| `import toolboxv2` / App starten | 0,24 s / 0,11 s (hier, warm; deinen Rechner bitte messen) |
| `app.run_any` | 133 µs je Aufruf, die Funktion selbst 0,15 µs. Der größte Teil sind 8 INFO-Logzeilen je Aufruf |

## 5. Fehler im heutigen Kern

| # | Fund (belegt) | Folge |
|---|---|---|
| K1 | `loop_gard` startet eine Schleife im Thread und ersetzt sie sofort durch eine andere, die nicht läuft | der Thread läuft leer, jede Hintergrundaufgabe bekommt einen eigenen Thread (20 Aufgaben = 20 Threads) |
| K2 | Lief vorher irgendwo `asyncio.run`, geht die erste Aufgabe von `run_bg_task` verloren, die nächsten **starteten im Test nicht** | nur eine Logzeile bei der ersten, danach Stille |
| K3 | Wurde `run_bg_task` in der laufenden Schleife benutzt (so startet `tb`), bricht `a_exit` ab: `is_alive` gibt es an der Aufgabe nicht | Schleife und Log werden nicht sauber geschlossen |
| K4 | `remove_mod` merkt sich ein asynchrones `on_exit` nur vor, `exit()` führt es nie aus | Mod räumt nicht auf |
| K5 | `run_any` gibt bei Fehler, unbekannter Funktion und fehlendem Mod still `None` zurück (ohne `get_results`) | Aufrufer hält einen Fehler für ein leeres Ergebnis |
| K6 | Mit `debug` wirft ein Funktionsfehler eine Exception, ohne `debug` kommt ein `Result` | anderes Verhalten genau beim Fehlersuchen |
| K7 | `get_mod` für einen fehlenden Mod gibt `None` zurück, dokumentiert im Code ist `ValueError` | Absturz erst später, an falscher Stelle |
| K8 | Eine Funktion ohne Parameter schluckt jedes Argument | Tippfehler fallen nicht auf |
| K9 | `memory_cache` gibt jedem dasselbe Objekt | ändert es einer, bekommen es alle geändert |
| K10 | Synchrone Funktionen halten bei `a_run_any` die Schleife an (1 s Arbeit = 1 s Stillstand) | im Server warten alle anderen mit |
| K11 | `app.run` bleibt ab Tiefe 4 hängen und verliert Ströme | betrifft heute niemanden, siehe §3 |
| K12 | `features/core/feature.yaml` nennt `tb_manifest` und `tb_logger`, aber nicht `tb_data`, `tb_com`, `tb_core` | ein aus Feature-Paketen gebauter Kern könnte unvollständig sein (nicht nachgestellt) |

## 6. Fragen an dich

| # | Frage | Empfehlung |
|---|---|---|
| Q1 | **Schnitt:** eine große Klasse oder kleine Teile? | Teile `types`, `registry`, `loader`, `runner`, `tasks`, `app`. `App` bleibt als dünne Hülle mit denselben Namen |
| Q2 | **Alte Importe** (`toolboxv2.utils.toolbox`, `utils.system.types`)? | bleiben als Weiterleitung. Mods stellen wir nach und nach um, nicht jetzt 165 Dateien |
| Q3 | **`toolboxv2/__init__.py`** lazy machen? | ja, als erster Schritt. Alle Namen bleiben, geladen wird bei Benutzung |
| Q4 | **Fehler aus `run_any` (K5, K6, K7)?** | Rückgabe `None` bleibt, dazu immer eine laute ERROR-Zeile. `debug` ändert nur die Ausgabe. `get_mod` wirft `ValueError` |
| Q5 | **Schleife (K1–K3):** eine je App im eigenen Thread, alle Hintergrundaufgaben dort? | ja. Eine blockierende Aufgabe nutzt weiter `run_bg_task_advanced` mit eigenem Thread |
| Q6 | **Synchrone Funktionen (K10)** automatisch in Threads? | nein, das träfe Mods, die nicht dafür gebaut sind. Neue Option `thread=True` am Dekorator |
| Q7 | **Bausteine in der App:** `app.data`, `app.com`, `app.manifest`, `app.logger`? | ja, geladen bei erster Benutzung. `config_fh` bleibt bis zum CloudM-Umbau |
| Q8 | **Web in `App`?** `tb_web` hängt `ws_send` und `ws_broadcast` schon selbst an die App | Platzhalter und alte Rust-Brücke löschen. `web_context` nach `tb_web`, `run_http` bleibt vorerst in `utils`. Der Kern importiert `tb_web` nie, nur localUI darf es |
| Q9 | **Doku-System, Testläufer, Messwerte, OpenAPI** aus `App` und `AppType`? | bleiben in `utils`, die App lädt sie bei Benutzung |
| Q10 | **Code ohne Aufrufer** (§3) und `mods_dev`? | löschen, vorher Suche über `getattr` |
| Q11 | **Daemon und Proxy** (`utils/daemon`, `utils/proxy`)? | nicht umziehen, `tb_com` ersetzt sie in einem eigenen Schritt. **31.12.: Proxy ist raus, der Daemon hat keinen Port mehr** ([utils-Umzug](../../docs/devdocs/tb_way/utils_umzug/P3_entscheidungen.md)) |
| Q12 | **`print_ok`, `Style`, `Spinner`** im Kern? | nein. Der Kern schreibt über `tb_logger` und eine Ausgabe-Funktion, die `utils` einsetzt |

## 7. Vorgeschlagene Reihenfolge

| Schritt | Inhalt | Fertig, wenn |
|---|---|---|
| 1 | Verhalten festhalten: Tests gegen den **heutigen** Kern | heute gibt es nur 13 Tests für `App` |
| 2 | `__init__.py` lazy | `import toolboxv2.tb_data` lädt nichts aus `utils` |
| 3 | `types`, dann `registry` und `runner` | Importregel grün, alte Pfade leiten weiter |
| 4 | `loader`, `tasks`, `app`, `get_app` | K1–K9 behoben, alle Mods laden |
| 5 | localUI, localCLI und cliAdapter von `utils` lösen | Restliste im Wächter-Test kleiner |

K1–K3 und K4 ließen sich auch sofort im alten Code beheben. Empfehlung: **nein**, sie werden mit dem neuen Kern gelöst und vorher als Test festgehalten.

## 8. Nicht geprüft

Windows und macOS, Desktop-App (Tauri), Feature-Pakete, Python 3.13 und neuer. Ab Python 3.14 wirft `asyncio.get_event_loop()` ohne Schleife immer einen Fehler, dann trifft K2 jeden Start.
