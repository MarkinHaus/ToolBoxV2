# OODA 4 – Bau: Sub-Agents auf V3, beide Engines repariert, Speicher konstant

**Stand:** Alle Anforderungen E1–E21 sind gebaut. V3 ist Standard, page läuft über den Schalter. Die Messung steht in `OODA5_bericht.md`.

## 1. Der Schalter

| Weg | Wert |
|---|---|
| Manifest | `isaa.engine.sub_agent_engine: v3` (Standard) oder `page` – seit OODA 8 |
| Umgebung, optional | `ISAA_SUB_AGENT_ENGINE=page` oder `v3` |
| Agent-Einstellung | `amd.sub_agent_engine` (Umgebung geht vor) |

## 2. Was V3 so viel Speicher gekostet hat

Nicht der Narrator (er hält einen Satz), sondern das **Lauf-Protokoll** (`observability.py`). Es merkte sich bei jedem Schritt den kompletten Prompt.

| Datei | Änderung | Wirkung |
|---|---|---|
| `observability.py` | Im RAM bleiben die letzten 3 Schritte. Alle Schritte stehen auf Disk, je Schritt nur die neuen Nachrichten | RAM hängt nicht mehr an der Schrittzahl |
| `observability.py` | Die Auswertung am Laufende lädt das Protokoll ohne die Prompts | Sprung auf 516 MB am Ende ist weg |
| `vfs_v2.py` | Änderungsliste: ältere Inhalte auf Disk, Revert geht weiter bis zum ersten Schritt | kein Wachstum durch viele Schreibvorgänge |
| `vfs_v2.py` | Der Dateibaum im Prompt wird je Ordner wiederverwendet, solange sich dort nichts ändert | war rund die Hälfte der CPU bei 50 Subs |
| `skills.py`, `ctx_cleaner.py`, `flow_agent.py`, `model_info.py`, `vault.py` | Gleiches wird nicht mehrfach berechnet | weniger CPU je Schritt und je Start |

Das gilt auch für den **Main-Agent**.

## 3. Was an den Sub-Agents repariert ist (beide Engines)

| Vorher | Jetzt |
|---|---|
| page verlor die Aufgabe nach etwa 10 Schritten | Die Aufgabe steht dauerhaft im Prompt |
| V3-Resume machte 0 LLM-Aufrufe | Resume setzt im alten Kontext fort, auch mit `wait=false` |
| `wait_for`-Zeitlimit brach den Sub ab | Nur das Warten endet, der Sub läuft weiter |
| Ein API-Fehler beendete den Sub | 3 Versuche (2 s, 10 s Pause), dann `paused` mit Grund und fortsetzbar. Bei 400/401/403/404 keine Wiederholung |
| Teilergebnisse gingen verloren | Jedes Ende liefert Text, Dateien und Grund |
| Kein Zugriff auf den Arbeitsstand | `/.sub/<id>/summary.md` und `history.jsonl`, nur lesbar, auch während der Sub läuft |
| Subs hingen am ersten Chat | Jeder Chat hat eigene Subs |
| Schreibschutz war umgehbar | Alle Schreibwege geprüft, auch `..`, `mv` und Revert |
| Sessions und Tools blieben liegen | Fertige Subs geben alles frei, fortsetzbare bleiben |

Der Main-Agent erfährt das in der Beschreibung von `spawn_sub_agent` und in **jeder** Endmeldung: Status, Grund, Ergebnis, Dateien, Kontext-Pfad, nächster Schritt.

## 4. Prüfung

| Prüfung | Ergebnis |
|---|---|
| Neue Tests, beide Engines und Speicher | 68 von 68 grün |
| Breite Auswahl gegen `master` (Agent, VFS, Protokoll, Page, Session, Skills, Dreamer) | **neu rot: 0**; 52 rote sind vorher und nachher dieselben |
| 3 Telegram-Tests waren in einem Durchgang rot | hängt an der Test-Reihenfolge („no current event loop“), auf `master` nachgestellt |
| Golden: 56 LLM-Aufrufe, 294 Stream-Ereignisse, 108 Protokoll-Schritte | 0 Abweichungen, wenn die alten Tool-Texte eingesetzt werden |
| Dateibaum mit und ohne Wiederverwendung, 60 Zufallsläufe | 0 Abweichungen |

**Einzige gewollte Änderung am Prompt:** die neuen Sub-Agent-Texte, rund 240 Tokens mehr.

**Alter Fehler mit behoben:** Beim Laden oder Fortsetzen eines Laufs zählte das Protokoll Werkzeuge und Tokens doppelt.

**Eingefrorener Test geändert:** `test_open_files_of_sub_stay_out_of_main_prompt` zählte auch Treffer aus dem Memory-Abruf früherer Testläufe mit. Er prüft jetzt den Prompt ohne diesen Block und ist auf dem alten Code weiter rot.

## 5. Gefunden, nicht geändert

| Fund | Stelle |
|---|---|
| `DEFAULT_MAX_HISTORY_LENGTH` wird als Text gelesen → `commit_run_slow failed` in jedem Lauf | `flow_agent.py` |
| Cloud-Embedding schlägt fehl: `smart_embed()` kennt `api_base` nicht | `extras/adapter.py` |
| `compress_partial` gibt mal 2, mal 3 Werte zurück, 8 rote Tests | `execution_engine.py` |
| Kompaktierung kürzt Nachrichten, entfernt aber keine. Sehr lange Läufe rechnen deshalb je Schritt immer mehr | `execution_engine.py` |
| `hook_vfs` ersetzt den Änderungs-Hörer des Memory-Index | `observability.py` |
| Laufen zwei Haupt-Chats gleichzeitig, teilen sie sich `_current_session` | `execution_engine.py` |

**Nicht geprüft:** die komplette isaa-Suite und echte LLM-Anbieter. Der Test-Container hat kein Netz zu ihnen.
