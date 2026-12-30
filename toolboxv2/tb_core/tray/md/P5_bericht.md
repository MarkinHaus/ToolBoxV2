# tray — Phase 5 (Tests): Bericht

Stand: 2026-12-30 · geprüft gegen [`specs.md`](specs.md) · Lesezeit: 3 Minuten

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · **▶ 5 Tests** · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren

**Ergebnis:** 56 Tests in `tb_core/tray/tests/`. Heute sind sie rot, gegen einen Entwurf außerhalb des Repos grün. Kein Produktcode im Repo.

## 1. Prüfungen

| | Ergebnis |
|---|---|
| Rot ohne das Tray | 52 von 56. Die vier grünen bewachen, was schon gilt: fremder Rechner, fremder Name und Webseite werden abgewiesen, `tray` steht in der Hilfe |
| Erfüllbar | 54 grün gegen den Entwurf, dreimal in Folge; dazu die 2 Tests mit echter Leiste und Windows in Wine |
| Gegenprobe | 48 eingebaute Fehler, **47 machen einen Test rot**. Beim ersten Lauf blieben 7 unentdeckt, danach habe ich 6 Tests geschärft. Der achtundvierzigste steht in §3 |
| Laufzeit | rund 90 s mit 4 Workern, die Stufe `online` weitere 100 s |
| Verbrauch des Entwurfs | **18,7 MB, 0,025 % CPU** im Leerlauf (Linux). Grenze im Test: 35 MB, 0,3 % |

## 2. Was der Entwurf gezeigt hat

| Fund | Folge |
|---|---|
| **F18:** `tb -bgr`, also der Dienst `daemon`, beendet sich heute nach etwa zwei Sekunden selbst. `tb services start daemon` meldet trotzdem Erfolg. Er lebt nur mit `-m bg` | **nicht Teil dieses Auftrags.** Vorschlag: eine Zeile im ServiceManager, siehe Frage im Chat |
| Eine Webseite kann Anfragen an `127.0.0.1` schicken. Der Pfad der App in der Adresse hätte ihr erlaubt, ein Programm zu bestimmen, das das Tray später startet | Kopfzeilen statt Adresse (specs §7) |
| Einen Befehl für das Log eines Dienstes gibt es nicht | `tb tray proc log <name>` (specs §5) |
| Unter Last lebt ein kaputter Dienst länger als die halbe Sekunde, die der ServiceManager wartet | das Tray schaut 3 s nach und nennt den Grund |
| Unter Wine kann ein fremdes Programm die Menütexte nicht lesen | der Test bedient das Menü mit den Pfeiltasten. Die Texte prüft er nur auf echtem Windows |

## 3. Lücken

| Lücke | Warum | Wann |
|---|---|---|
| Echte Tauri-App | lässt sich hier nicht bauen (`webkit2gtk` fehlt). Ein Programm mit derselben Verbindung vertritt sie | Phase 9, von Hand |
| macOS | kein Gerät und kein Runner in dieser Umgebung | Phase 9 |
| Echtes Windows, KDE, GNOME | geprüft sind Wine und Xfce | Phase 9 |
| Verbrauch auf Windows und macOS | noch nicht gemessen | Phase 7 |
| Eigene Prüfung in `/tray/status` und `/tray/notify` | schon die Anmeldung von localUI lehnt fremde Rechner ab. Fällt nur die zweite Prüfung weg, merkt es kein Test | bleibt |
| „ToolBox öffnen“ und Start nach dem Einschalten des Rechners | geprüft ist der Autostart-Eintrag und `tb --sm`, nicht eine echte Anmeldung | Phase 9 |

## 4. Bestehende Tests, die sich mit dem Umstellen ändern

| Datei | Änderung in Phase 8 |
|---|---|
| `tests/gui_tray/test_rust_tray_source.py` | fünf Prüfungen des Rust-Menüs entfallen (E13) |
| `tests/gui_tray/test_fallback_tray.py`, `localCLI/tests/test_tray.py`, `test_cli_more.py::NoticeTest` | prüfen das Innere des alten Trays; ersetzt durch `tray/tests` |
| übrige Dateien mit `tray_api` | nur der Importpfad |

Der erste und der zweite Punkt ändern eingefrorene Tests anderer Bausteine. Mit „Tests freigeben“ gibst du auch das frei.
