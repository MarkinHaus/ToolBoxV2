# tray — Phase 7 (Validieren): Bericht

Stand: 2026-12-30 · geprüft gegen [`specs.md`](specs.md) · Lesezeit: 4 Minuten

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · 5 Tests · 6 Bauen · **▶ 7 Validieren** · 8 Umstellen · 9 Validieren

**Ergebnis:** Unter Linux erfüllt das Tray die Abnahme, unter Windows in Wine, soweit das geht. Das Prüfen hat **vier Fehler** gefunden, alle behoben. macOS, echtes Windows und die echte App sind offen.

## 1. Gefundene Fehler

| Fehler | Folge | Behoben |
|---|---|---|
| In der verpackten App galt das Icon als localUI | „Beenden“ hätte das Tray selbst abgeschossen | Test |
| Verpackt gibt es kein `python -m` | Dienst neu starten, „Terminal öffnen“ und Autostart wären gescheitert | es läuft das installierte `tb`. Test für den Neustart; Terminal und Autostart **ohne** Test |
| Wer nachsieht, ob das Icon läuft, hält kurz die Sperre | ein Icon, das genau dann startet, gab auf | Test |
| Start unter hoher Last dauerte in Wine länger als 45 s | „nicht gestartet“, obwohl das Icon kam | Grenze 80 s. Stirbt das Icon, endet das Warten sofort |

Die ersten zwei steckten auch hinter meiner Handprobe aus Phase 6: Dort hieß der Prozess `python` statt `tb-worker`, darum fiel nichts auf.

## 2. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests | alle 56 grün, unverändert |
| Neue Tests `test_ways.py` | 5 grün: Beenden über localUI, verpackte App, gelöschter Datenordner, Sperre, voller Rechner |
| `tb --test desktop` | **93 grün, 0 rot** |
| Gegenproben am echten Code | 54 eingebaute Fehler, 53 erkannt. Der übrige ist der bekannte aus P5 §3 |
| Nachbarn (localUI mit Browser, localCLI, Kern, CLI) | 969 grün, 21 rot. Einzeln wiederholt: **dieselben 17** rot wie vor dem Tray, 4 nur unter Last |
| Verbrauch im Leerlauf (Linux) | 19,1 MB, 0,025 % CPU |
| Alter Daemon-Test | umgestellt: `TB_TRAY_URL` steht vor `tray.ensure()` |

Unter doppelter Last (zwei Testläufe zugleich) fiel ein Tray-Test einmal durch: Das Menü brauchte länger als 4 s. Allein sind es rund 2,5 s, fünfmal in Folge grün.

## 3. Abnahme

| Nr. | Linux | Windows (Wine) | macOS |
|---|---|---|---|
| A1 Icon, Menü, Stoppen | ✅ auch echte Xfce-Leiste | ✅ | offen |
| A2 Beenden räumt ab | ✅ | ✅ soweit möglich | offen |
| A3 fremde Nummer überlebt | ✅ | offen | offen |
| A4 nur eines | ✅ | ✅ | offen |
| A5–A9 Schalter, kein Icon, Auftrag, JSON, Seite | ✅ | offen | offen |
| A10 Autostart | ✅ | ✅ | offen |
| A11 App | ✅ mit Schein-App | offen | offen |
| A12, A13, A15, A17 | ✅ | offen | offen |
| A14 Texte in zwei Sprachen | ✅ | gilt überall | gilt überall |
| A16 Hauptthread, eigener Prozess | entfällt (D-Bus) | ✅ | offen |

## 4. Offen

| Punkt | Wann |
|---|---|
| Verpackte App: das Icon braucht rund **55 MB** statt höchstens 35, weil der Sidecar ganz `toolboxv2` lädt | Phase 8 |
| Echtes Windows und macOS, dort auch der Verbrauch. Wine liefert keine brauchbaren Zahlen | Phase 9 |
| Echte Tauri-App, KDE, GNOME, echte Anmeldung am Rechner | Phase 9 |
| Altes Tray und Tray der App sind noch da: zwei Icons möglich | Phase 8 |
| `daemon` beendet sich nach zwei Sekunden selbst (F18) | kein Auftrag |

## 5. Phase 8 fasst an

Die Liste steht in specs §8: altes Tray löschen, Rust-Tray entfernen, `tray_api.py` aufteilen, Installer-Auswahl, Schalter in den Einstellungen. Rust kann ich hier **nicht bauen** (`webkit2gtk` fehlt), also nur lesen und ändern. Gebaut werden muss es bei dir oder im CI.
