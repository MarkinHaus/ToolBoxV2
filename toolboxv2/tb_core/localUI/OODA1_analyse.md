# OODA 1 — Ist-Analyse tb_core/localUI

Stand: `58667b8` · Sprint 1 (Planning) fertig, Sprint 2 (QA) offen: §6 wartet auf den Owner.

| Sprint (Auftrag) | TB-Weg | Ergebnis | Stand |
|---|---|---|---|
| 1 Planning + 2 QA | OODA 1 | diese Datei | **hier** |
| 3 Spec-Finalisierung | OODA 2 | `specs.md` | offen |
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
| F8 | Im Wheel fehlen `Minu`, `ContainerManager`, `flows/isaa` u. a. | `pyproject.toml` | UI darf keinen bestimmten Mod voraussetzen |

## 5. Vom Agenten entschieden (Einspruch jederzeit)

| # | Entscheidung | Grund |
|---|---|---|
| A1 | Ordner `toolboxv2/tb_core/localUI/`, FastTB + reines HTML/CSS/JS, kein Build-Schritt, keine neue Abhängigkeit | Auftrag „FastTB only“ |
| A2 | Nur Loopback, jede Route mit `_ensure_local`; Schreiben nur per POST (CSRF-Schutz) | die UI führt Code aus |
| A3 | Ansehen lädt nie. Laden und Ausführen sind ausdrückliche Klicks | F2, F4 |
| A4 | Sammlung und Kombinationen liegen in `tb_data`, nicht im Browser | überlebt den Neustart |
| A5 | Umschalter behält Auswahl und Eingaben; beide Ansichten nutzen dieselbe API | ein Kern, zwei Sichten |

## 6. Fragen an den Owner (Sprint 2)

| # | Frage | Empfehlung | Antwort |
|---|---|---|---|
| 1 | Wo erscheint die UI? | unter `/core` im vorhandenen Server 8467, `/` bleibt | offen |
| 2 | Wie wird kombiniert? | Schrittkette, speicherbar als echter Flow | offen |
| 3 | Welche eigenen Seiten? | HTML-Ordner und FastTB-Apps | offen |
| 4 | Freigaben je Schritt oder durcharbeiten? | Stopp nach den Specs, dann bis zum Ende | offen |
| 5 | Woher kommen die Tipps? | feste lokale Regeln | offen |
| 6 | Wohin kommen neue Mods und Flows? | `TB_HOME` | offen |
| 7 | F1 im ModManager beheben? | ja, an der Quelle | offen |
