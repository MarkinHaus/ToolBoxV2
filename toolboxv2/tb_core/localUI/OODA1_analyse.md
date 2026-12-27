# OODA 1 — Ist-Analyse tb_core/localUI

Stand: `58667b8` · Sprint 1 (Planning) und Sprint 2 (QA) abgeschlossen am 2026-12-27.

| Sprint (Auftrag) | TB-Weg | Ergebnis | Stand |
|---|---|---|---|
| 1 Planning + 2 QA | OODA 1 | diese Datei | fertig |
| 3 Spec-Finalisierung | OODA 2 | `specs.md` | **wartet auf Freigabe** |
| 4 Tests | OODA 3 | `tests/` | offen |
| 5 Implementierung | OODA 4 | Code + Bericht | offen |
| 6 Vollvalidierung | OODA 5 | Bericht | offen |

## 1. Auftrag

Eine lokale UI, nur mit FastTB, zwei Ansichten, oben ein Umschalter:

| | Einfach (Standard) | Profi |
|---|---|---|
| Ziel | auf den Punkt, nicht überwältigend | alles, was TB, Mods, Flows und Funktionen können |
| Kann | Funktion aufrufen, Mod/Flow erstellen, vorhandene hinzufügen, ausführen, ansehen | dazu: direkt nutzen, kombinieren, darauf aufbauen, eigene Seiten integrieren |
| Prinzip | Nutzer **sammelt**, was er braucht; Tipps, die nicht stören | Übersicht und Tiefe |

## 2. Bestand (gemessen mit frischem `TB_HOME`)

| Was | Wert | Folge für die UI |
|---|---|---|
| Mods | 35, davon 6 ohne registrierte Funktion | leere Mods erklären statt leer zeigen |
| Funktionen | 403 | ungefiltert zu viel für „Einfach“ → Sammlung |
| Beschreibung | 255 mit Docstring, 11 mit `helper` | 1/3 ohne Text → ehrlicher Ersatztext aus der Signatur |
| Request nötig | 153 (`request_as_kwarg`) | nicht direkt aus einem Formular aufrufbar → kennzeichnen |
| Beispiele | 2 mit `samples` | Formulare müssen aus der Signatur kommen |
| Flows | 19 Dateien, 18 mit `NAME`, 0 mit `ui()` | viele sind Terminalprogramme und brauchen einen eigenen Prozess |
| `isaa` laden | 3,6 s | nichts beim Start laden |

## 3. Was schon da ist und genutzt wird

| Baustein | Aufgabe |
|---|---|
| `utils/workers/fast_tb.py` | FastTB: Routen, `mount_static`, `mount_app`, SSE |
| `utils/workers/fast/local_ui.py` | liefert heute `/` auf 8467: Setup, Konto, Web-Dashboard |
| `fast/live_proxy._ensure_local` | Loopback-Prüfung (Peer **und** Host, gegen DNS-Rebinding) |
| `server_worker.csrf_rejection` | blockt fremde POSTs, greift in `FastTBHandler` |
| `utils/system/user_apps.py` | Apps aus `feature.yaml`, Start über `/tray/command` `start_app` |
| `App.a_run_any`, `App.run_flows`, `App.functions` | Aufruf und Registry |
| `ModManager.create_module_from_blueprint` | 7 Mod-Vorlagen, **defekt** (F1) |

## 4. Funde

| # | Fund | Beleg | Vorschlag |
|---|---|---|---|
| F1 | Alle 7 Mod-Vorlagen scheitern: `KeyError 'Name'`, weil `{Name}` im Text nicht für `.format` escaped ist. Auch `tb mods create` ist betroffen | alle 7 ausgeführt | Frage 7 |
| F2 | Mod **laden** führt fremden Code aus und kann `pip install` starten (real: `playwright`, 55 MB, ins System-Python) | Probelauf, `isaa/…/web_agent.py:38` | Ansehen liest per `ast`, geladen wird erst auf Klick |
| F3 | `save_load` meldet Ladefehler nicht an den Aufrufer (real: `WebSocketManager`) | `toolbox.py:1418` | UI prüft selbst und zeigt den Fehler |
| F4 | `flows_dict()` führt **jede** Flow-Datei aus, nur um sie aufzulisten | `flows/__init__.py` | Liste per `ast` |
| F5 | FastTB kennt `{x:path}` nicht. Das Muster trifft nur den wörtlichen Text; `/live/mgr/…` und der SPA-Fallback greifen nie | `resolve_route` → `None` | melden; localUI nutzt keine solchen Pfade |
| F6 | `_auto_mount_features` mountet nie etwas: sucht `mount` oben in der YAML, es steht unter `user_facing`; Fehler gehen in `except: continue` unter | `list_mounted()` → `[]` | melden |
| F7 | Mods außerhalb von `toolboxv2/mods` lädt `load_mod` nicht. Im Wheel liegt der Ordner in `site-packages` und geht beim Update verloren | `toolbox.py:400` | Frage 6 |
| F9 | `tb workers stop` findet den laufenden Manager nicht („Kein laufender Manager gefunden“), 5 Prozesse blieben stehen | gleiches `TB_HOME`, Start und Stopp getestet | melden |
| F10 | `EXTERNAL_PATH_RUNNABLE`: Flows laden, **Mods nicht** („is not valid“). `load_external_mods` listet sie auf, `inplace_load_instance` sucht aber nur in `start_dir/mods` | Testmod und Testflow | Frage 6 |
| F11 | `manifest.paths.mods_dir` löst auf `TB_HOME/mods` auf, wird aber nirgends gelesen. Ein `flows_dir` fehlt | `tm.resolve`, grep | Frage 6 |
| F12 | Ohne das Extra `[web]` startet keine lokale UI (`waitress` fehlt); der Nutzer sieht nur einen Traceback | `tb workers start` auf Grundinstallation | localUI meldet den Befehl zum Nachinstallieren |
| F13 | `tb workers start` ohne gebautes `dist` zeigt kein Dashboard (`login.html` → 404) | ausgeführt | melden |
| F14 | Die Remote-Anmeldung druckt Zugangs- und Refresh-Token ins Terminal: `print(payload) #TODO remove debuggig` | `local_cli.py`, `login_screen` | **melden, bitte bald beheben** |
| F8 | Im Wheel fehlen `Minu`, `ContainerManager`, `flows/isaa` u. a. | `pyproject.toml` | UI darf keinen bestimmten Mod voraussetzen |

## 5. Vom Agenten entschieden (Einspruch jederzeit)

| # | Entscheidung | Grund |
|---|---|---|
| A1 | Ordner `toolboxv2/tb_core/localUI/`, FastTB + reines HTML/CSS/JS, kein Build-Schritt, keine neue Abhängigkeit | Auftrag „FastTB only“ |
| A2 | Nur Loopback, jede Route mit `_ensure_local`; Schreiben nur per POST (CSRF-Schutz) | die UI führt Code aus |
| A3 | Ansehen lädt nie. Laden und Ausführen sind ausdrückliche Klicks | F2, F4 |
| A4 | Sammlung und Kombinationen liegen in `tb_data`, nicht im Browser | überlebt den Neustart |
| A5 | Umschalter behält Auswahl und Eingaben; beide Ansichten nutzen dieselbe API | ein Kern, zwei Sichten |

## 6. Fragen und Antworten (Sprint 2, 2 Runden)

| # | Frage | Antwort Owner → `specs.md` |
|---|---|---|
| 1 | Wo erscheint die UI? | Ersetzt die heutige lokale UI. Was fehlt, kann über FastTB aus `dist` nachgezogen werden → E1, E3 |
| 2 | Wie wird kombiniert? | Raster mit Blöcken, eher wie Thunkable, dennoch professionell und schlicht. Alle Abläufe und Automatisierungen erstellen, verwalten, erweitern → E8–E10 |
| 3 | Welche eigenen Seiten? | FastTB-Apps, in beiden Ansichten. Im Profi-Modus erstellte Mods/Flows (z. B. mit isaa und Internet) geben HTML zurück und sind im einfachen Modus nutzbar („htmx-Funktion“) → E11, E12 |
| 4 | Freigaben? | je Schritt |
| 5 | Ist lokal eine Anmeldung nötig? | Nein, Konto freiwillig → E4 |
| 6 | Auslöser | Knopf, Zeitplan, nach anderem Ablauf → E13 |
| 7 | Speicherort | `TB_HOME`; die vorhandenen Envs analysieren → F10, F11, E6 |
| 8 | Vorlagen (F1) im ModManager beheben? | Ja → E7 |
| 9 | Klarstellung des Owners | `tb workers start` ist der **Server** und startet SimpleCore Web (Erstkontakt, wie der Online-Hub für ausgewählte Mods). Das ist nicht die lokale UI → E1, E2 |

Tipps (fester Regelsatz, lokal) hat der Agent entschieden → E14.

Runden 3 und 4 (W1–W7: Stil, Terminal-Menü, isaa): `specs.md` §11.
