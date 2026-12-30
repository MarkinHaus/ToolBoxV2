# tray — Phase 3: Entscheidungen

Stand: 2026-12-30 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md). Jede Antwort wird zu einer E-Nummer und geht in Phase 4 nach `specs.md`.
**Abgeschlossen.** Q1–Q4 hat der Owner beantwortet (E8–E12). Q5–Q12 stehen mit der Empfehlung in [`specs.md`](specs.md) und sind mit deren Freigabe entschieden. Nur Q5 ist durch E13 überholt.

## 1. Entschieden

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Das Tray wohnt in `tb_core/tray/` | Owner, 29.12. |
| E2 | Vorgehen in 9 Phasen, Specs entstehen gemeinsam | Owner, 29.12. |
| E3 | Es läuft auf allen Desktops: Windows, macOS, Linux | Owner, 30.12. |
| E4 | Windows wird mit Wine getestet | Owner, 30.12. |
| E5 | Auf Servern gibt es dieselbe Bedienung als Tray-CLI, über den cliAdapter in localCLI angebunden | Owner, 30.12. |
| E6 | **Nur „Beenden“, kein „Alles stoppen“.** „Beenden“ stoppt alle TB-Prozesse und schließt dann das Tray | Owner, 30.12. |
| E7 | ~~Anpassung des Tauri-Trays kommt später; der Entwurf sieht sie vor~~ → ersetzt durch E13, E15 | Owner, 29.12. |
| E8 | „CLI-Oberfläche in der App“ = **localUI im Tauri-Fenster**. Das Terminal bleibt ein eigenes Fenster | Q1, 30.12. |
| E9 | „Beenden“ stoppt auch laufende Aufträge und die Tauri-App. **Läuft ein Auftrag, fragt es vorher nach.** Eine offene CLI bleibt offen | Q2, 30.12. |
| E10 | Linux: **eigenes D-Bus-Modul**, keine Systempakete. Die Probe ist bestanden (P2 §5) | Q3, 30.12. |
| E11 | Start nach dem Systemstart **über die Dienste**; bei der Installation ist das vorausgewählt. Außerdem starten CLI und localUI das Tray | Q4, 30.12. |
| E12 | **Ein Schalter im Manifest** für das ganze Tray, Vorgabe an. Start ist idempotent: Es gibt immer nur eines | Q4, 30.12. |
| E13 | **Das Tray der Tauri-App wird entfernt.** Es gibt nur noch das hier gebaute. Ersetzt E7 | Owner, Freigabe 30.12. |
| E14 | Icon ist das **Favicon** | Owner, Freigabe 30.12. |
| E15 | Das Tray **redet mit der Tauri-App** und kann sie **starten**, wenn sie installiert ist | Owner, Freigabe 30.12. |
| E16 | Das Tray ist ein **eigener Prozess**, das Icon läuft auf macOS und Windows im **Hauptthread** | Owner, 30.12. |
| E17 | **Kaum RAM und CPU.** Umsetzung: dünne Hülle, jede Aktion ein kurzer eigener Prozess (specs §6). Grenze 35 MB; unter 5 MB bräuchte ein eigenes natives Programm je System, zu viel Aufwand | Owner, 30.12. |

## 2. Vorschlag für den Schnitt

| Datei in `tb_core/tray/` | Inhalt | Wer nutzt es |
|---|---|---|
| `processes.py` | alle TB-Prozesse finden (P1 §4), prüfen, starten, stoppen | alle |
| `menu.py` | das Menü als Daten: Einträge, Zustand, Aktion. Kein pystray darin | Icon, später Tauri |
| `icon.py` | Icon je Betriebssystem, zeichnet `menu.py` | Desktop |
| `api.py` | `/tray/*`, aus `localUI/tray_api.py` | Tauri, Worker |
| `../cliAdapter/tools/tray.py` | `tb tray` als Befehl und Seite | Server, localCLI, localUI |

```
ToolBox · 3 Prozesse laufen
──────────────
ToolBox öffnen            → App, sonst Browser
Terminal öffnen           → tb in eigenem Fenster
Prozesse ▸                ● workers ▸ Neu starten · Stoppen · Log
                          ○ mcp     ▸ Starten
Aufträge (1 läuft) ▸      ● build all ▸ Stoppen
──────────────
Beenden                   → stoppt alle Prozesse, schließt das Tray
```

## 3. Fragen (Stand vor den Antworten)

| # | Frage | Empfehlung |
|---|---|---|
| Q1 | **Was heißt „CLI-Oberfläche in der App“?** (a) localUI im Tauri-Fenster, Terminal bleibt eigenes Fenster · (b) echtes Terminal im Tauri-Fenster | **a** jetzt, b als eigener Auftrag mit Tauri. b gibt einer Webseite eine Shell |
| Q2 | **Was stoppt „Beenden“ mit?** Immer: Dienste, Worker, Daemon, localUI. Dazu (a) auch laufende Aufträge und Tauri-App · (b) beides läuft weiter | **a**, aber mit Rückfrage, wenn ein Auftrag läuft. Eine offene CLI bleibt immer offen |
| Q3 | **Linux:** (a) pystray mit GTK-Bindings aus dem System · (b) eigenes kleines Modul über D-Bus, ohne Systempakete | **b**, wenn die Probe vor Phase 4 gelingt, sonst a. Ohne Tray-Leiste: Hinweis auf `tb tray` |
| Q4 | **Wann startet es?** (a) wie heute mit der CLI · (b) mit der Anmeldung am Rechner · (c) beides | **a**, b als Schalter, Vorgabe aus |
| Q5 | **Tauri-App läuft schon:** zweites Icon? | Nein. Das Python-Tray startet nicht und beendet sich, sobald die App ihr Tray zeigt |
| Q6 | **`tb tray` ohne Unterbefehl:** heute startet es das Icon | Desktop: startet das Icon. Server: öffnet die Seite. Dazu `status`, `start`, `stop`, `restart`, `quit`, je mit `--json` bei `status` |
| Q7 | **`tb tray quit` auf dem Server** beendet auch `workers`, also die Webseite | Admin und abgetippte Bestätigung, wie bei Löschbefehlen. `--yes` für Skripte |
| Q8 | **Fremde PIDs (F13):** wo beheben? | Im ServiceManager: Startzeit neben der PID speichern, wie `jobs.py`. Hilft auch `tb services stop` |
| Q9 | **`fallback_tray.py` und `tray_api.py`** | löschen, Aufrufer umstellen. In bestehenden Tests ändert sich der Importpfad; die erfundene Antwort (F2) wird korrigiert |
| Q10 | **Einhängen von Apps** steht heute in `tray_api.py` | bleibt bei localUI, eigene Datei. Es gehört nicht zum Tray |
| Q11 | **Abhängigkeit** (F5): `pystray` und `Pillow` | nur Windows und macOS, im Feature `desktop`. Server bleiben schlank |
| Q12 | **macOS testen:** GitHub Actions mit macOS-Runner oder dein Gerät? | Runner für Start, Menü und Ende. Ansehen einmal von Hand |

## 4. Fertig ist v1, wenn

1. Windows (Wine), macOS und Linux zeigen Icon und Menü. Ein Dienst lässt sich starten und stoppen, und der Zustand stimmt nach spätestens 3 s.
2. „Beenden“ mit laufendem Daemon, `workers`, localUI und Auftrag lässt keinen TB-Prozess zurück und trifft keinen fremden.
3. `tb tray` kann über SSH dasselbe, als Befehl und als Seite in localCLI.
4. Es gibt nie zwei Icons.
5. Tauri kann `menu.py` später übernehmen, ohne dass sich Python ändert.
6. Alle Texte gibt es deutsch und englisch, und die Restliste der Importregel ist um `utils.extras.fallback_tray` kürzer.
