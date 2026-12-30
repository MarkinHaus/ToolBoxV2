# tray — Phase 8 (Umstellen): Bericht

Stand: 2026-12-30 · nach [`specs.md`](specs.md) §8 · Lesezeit: 5 Minuten

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · **▶ 8 Umstellen** · 9 Validieren

**Ergebnis:** Es gibt nur noch ein Tray. Die Tauri-App hat keines mehr und hört auf unseres. Geprüft mit der **echt gebauten App** unter Linux. Offen: echtes Windows, macOS, KDE, GNOME.

**Korrektur zu P7 §5:** Dort steht, Rust lasse sich hier nicht bauen. Das war ungeprüft und falsch. Die App ist gebaut und getestet.

## 1. Was jetzt anders ist

| Teil | Vorher | Jetzt |
|---|---|---|
| Altes Tray (`fallback_tray.py`, `tray_icon.png`) | zweites Icon möglich | gelöscht |
| Icon der Tauri-App | eigenes | entfernt. Das Tray zeigt die App, startet sie, schaltet HUD und Fenster um und beendet sie |
| Hauptfenster der App schließen | App bleibt im eigenen Icon | Mit Icon läuft sie weiter, ohne Icon endet sie |
| Einstellungen in localUI | kein Schalter | „Icon zeigen“ und „Nach der Anmeldung am Rechner starten“ |
| Installer (`.sh`, `.ps1`, Fenster, Browser) | keine Frage | „Nach der Anmeldung starten“, vorausgewählt. Nicht auf Servern, über SSH oder ohne Desktop |
| `localUI/tray_api.py` | Tray und Mounts in einer Datei | `tray/api.py` und `localUI/mounts.py` |

## 2. Gefundene Fehler, alle behoben

| Fehler | Folge | Beleg |
|---|---|---|
| Die App hielt die Verbindung zum Tray nie (Zeitgrenze 0 heißt „sofort abbrechen“) | Befehle kamen nie an | alte App 2 Tests rot, neue 2 grün |
| Windows lässt `tray.json` nicht umbenennen, während jemand liest | Icon erscheint manchmal nie | Wine, 5 Leser: alt 49 von 489 gescheitert, neu 0 von 388 |
| App schnell neu gestartet: das späte Ende der alten Verbindung löschte die neue | „App läuft nicht“, obwohl sie läuft | Test |
| Änderung, während das Menü gebaut wird, ging verloren | Icon zeigte Altes | Test |
| Schon beim ersten Menü ausgeschaltet | Icon blieb trotzdem | Test |
| `installer.sh --yes` ohne Konfigurationsdatei (schon vorher da) | brach mit „unbound variable“ ab | Test |

Der Windows-Fehler und die beiden zum Menü steckten schon im Tray aus Phase 6.

## 3. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| `tb --test desktop` | **76 grün, 0 rot**. Vorher 93, denn die Tests des alten Trays sind weg. Im Lauf davor fiel unter Last ein Zeittest durch (4-Sekunden-Grenze, bekannt aus P7), allein fünfmal grün |
| Echte App unter Linux: anmelden, HUD, schließen und zurückholen, starten, beenden | 2 grün |
| Wine und echte Xfce-Leiste | grün |
| Rust-Tests · Jest für den geänderten Teil von tbjs | 50 grün · 15 grün |
| Installer-Regeln, auch in PowerShell unter Linux | 6 grün |
| Gegenproben zu den neuen Tests | 23 Fehler eingebaut, 23 erkannt; dazu einer in Rust, erkannt |
| Nachbarn (localUI, localCLI, Kern, CLI, Web) | 1138 grün, 20 rot, 5 Ladefehler. 19 rote standen schon in der Liste aus P7. Der übrige und die Ladefehler kommen aus Bereichen, die neu dabei sind, und sind ohne Phase 8 genauso rot. Drei Teilprüfungen waren meine und sind behoben |
| Leerlauf unter Linux | 19,1 MB, 0,025 % CPU |

## 4. Tests, die ich geändert oder gelöscht habe

Die 56 eingefrorenen Tray-Tests sind unverändert. Alles hier prüfte nur den gelöschten Code oder die geänderte Absprache.

| Test | Was | War freigegeben |
|---|---|---|
| `gui_tray/test_fallback_tray.py`, `localCLI/tests/test_tray.py`, `test_cli_more::NoticeTest`, Menüprüfungen in `test_rust_tray_source.py` | gelöscht | ja |
| `tests/test_tray_start_local_ui.py`, `test_start_tray_setzt_tb_tray_url` | gelöscht | **nein** |
| 4 Prüfungen in `test_tray_daemon_integration.py` | gelöscht | **nein** |
| `test_setup_page.py`: Der Installer bekommt jetzt auch `autostart` | Erwartung ergänzt | **nein** |
| Importpfade in 6 Dateien, Testtabelle in `conftest.py` | angepasst | Folge des Umzugs |

## 5. Offen

| Punkt | Wann |
|---|---|
| Echtes Windows und macOS: Icon, App, `installer.ps1`, Verbrauch | Phase 9 |
| KDE, GNOME, echte Anmeldung am Rechner | Phase 9 |
| Eine schon installierte alte App behält ihr eigenes Icon, bis sie aktualisiert ist | mit dem nächsten App-Release |

## 6. Gefunden, nicht angefasst

| Fund | Folge |
|---|---|
| App mit `--minimized` öffnet trotzdem das Hauptfenster | stört beim Autostart der App. Unser Autostart startet nur das Tray |
| Dienst `daemon` beendet sich nach zwei Sekunden selbst (F18) | wie bisher |
