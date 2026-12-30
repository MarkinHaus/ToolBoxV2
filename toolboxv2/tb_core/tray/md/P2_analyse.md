# tray — Phase 2: Analyse

Stand: `ee87732` · 2026-12-30 · Grundlage: [`P1_bestand.md`](P1_bestand.md). Lesezeit: 4 Minuten.
✔ = hier ausgeführt · ◆ = im Code gelesen · ❓ = nicht geprüft

## 1. Kernaussage

Die Teile sind da, aber das Tray **zeigt nur an, und das teils falsch**. Es kann keinen Prozess steuern. Es fehlt eine Stelle, die alle TB-Prozesse kennt und sicher beendet. Darauf bauen Tray, `tb tray` und später Tauri auf.

## 2. Befunde: Anzeige

| # | Befund | Beleg |
|---|---|---|
| F1 | **„Instances“ zeigt Unsinn:** `○ workers (pid=?)` und `● summary (pid=?)` statt der Prozesse. Das Menü liest die Antwort von `/tray/state` eine Ebene zu hoch | ✔ mit echter Tray-API |
| F2 | Die Tests dazu sind grün, weil sie eine Antwort erfinden, die der Server so nie liefert | ◆ `test_fallback_tray.py:64`, `TestTrayStateParsing` |
| F3 | **Unter Windows veraltet das Menü:** pystray baut es beim Start und nach einem Klick, nicht beim Öffnen. Der Kommentar im Code behauptet das Gegenteil | ◆ `_win32.py`, ✔ in Wine: beim Öffnen kein Neubau |
| F4 | „Services“ zeigt jede PID-Datei als Dienst, auch die offene CLI | ✔ |

## 3. Befunde: Start

| # | Befund | Beleg |
|---|---|---|
| F5 | **`pystray` steht in keiner Abhängigkeit** (`pyproject.toml`, Features, Installer). Nach normaler Installation gibt es kein Python-Tray | ◆ keine Fundstelle |
| F6 | **Linux ohne GTK-Bindings: Icon ohne Menü** und ohne Meldungen | ✔ X11: `HAS_MENU False` |
| F7 | Der Daemon sucht ein laufendes Tray unter dem Paketordner, der ServiceManager schreibt es nach `TB_HOME/.info`. Liegt `TB_HOME` woanders, gibt es zwei Trays | ✔ beide Pfade |
| F8 | Das Tray im Daemon fragt Port 6587. Dort antwortet kein HTTP, jede Abfrage wartet 1,5 s | ✔ |
| F9 | Beim Start prüft nichts, ob die Tauri-App schon ihr Tray zeigt: zwei Icons möglich | ◆ `wanted()` |
| F10 | macOS verlangt das Tray im Hauptthread. Daemon und `tb -init web` starten es in einem Nebenthread | ◆ pystray-Doku, ❓ kein Mac |
| F16 | **Nach dem Systemstart startet nichts von selbst:** `tb --sm` wird nur über ein Handmenü eingetragen, kein Installer tut es | ◆ `__main__.py:273–365` |
| F17 | Unter Linux entsteht dabei ein *System*-Dienst. Er hat keinen Desktop, ein Tray kann dort nicht erscheinen | ◆ |

## 4. Befunde: Stoppen

| # | Befund | Beleg |
|---|---|---|
| F11 | **`tb services stop` meldet „All services stopped“, die localUI läuft weiter** | ✔ echter Prozess |
| F12 | Daemon über `tb -bg` bleibt ebenfalls am Leben | ✔ mit Stellvertreter-Prozess |
| F13 | **Ein fremder Prozess wird beendet**, wenn seine Nummer noch in einer alten PID-Datei steht. Der ServiceManager prüft nur, ob die PID lebt | ✔ fremdes `sleep` beendet |
| F14 | Gestoppt wird nacheinander, je Dienst bis zu 8 s | ◆ `stop_service` |
| F15 | „Quit Application“ beendet nur das Tray. Alle Dienste laufen weiter | ◆ |

F13 wiegt mit „Beenden stoppt alles“ schwerer als heute und muss vorher gelöst sein.

## 5. Machbarkeit auf den Desktops

| System | Ergebnis |
|---|---|
| **Windows** | ✔ Wine 9, Python 3.12 (Windows), pystray 0.19.5: Icon sichtbar, Menü per Rechtsklick-Nachricht, Mausklick auf einen Eintrag beendet einen echten Prozess, Tray endet sauber. Das war ein Probe-Skript, noch nicht das TB-Tray |
| **Linux** | pystray: Icon unter X11, Menü fehlt (F6). **Eigenes Modul über D-Bus** ✔ im echten `xfce4-panel`: Icon, Untermenü, neuer Text, Klick beendet einen echten Prozess. Einzige Abhängigkeit `dbus-fast` (2,6 MB, reines pip-Paket). ❓ KDE; GNOME zeigt Trays nur mit Erweiterung |
| **macOS** | ❓ hier nicht prüfbar. Braucht einen Mac oder einen macOS-Runner bei GitHub Actions |
| **Server, SSH** | kein Icon möglich, dort gilt `tb tray` im Terminal |

**Für alle Systeme gilt:** Das Menü muss bei jeder Änderung neu geschickt werden, denn beim Öffnen fragt nicht jedes System nach (F3; `xfce4-panel` holte beim Öffnen keinen neuen Text).

**Grenzen von Wine:** Es ersetzt kein echtes Windows. Taskleiste, Autostart, Meldungen und `pythonw` prüfen wir in Phase 9 einmal von Hand. Zwei Eigenheiten für das Testskript: saubere Umgebung (`env -i`), und stdin darf nicht `/dev/null` sein.

## 6. „CLI-Oberfläche in der App“

| Weg | Heute | Aufwand |
|---|---|---|
| localUI im Tauri-Fenster | ✔ vorhanden, `open_url` | klein |
| Terminal im Tauri-Fenster | nichts da: kein `xterm.js`. Das Durchreichen eines Terminals gibt es in `localCLI/foreground.py`, aber nur für ein Terminal | groß. Dazu ein Sicherheitsthema, weil eine Webseite dann eine Shell hat |
| Terminal außerhalb der App | ✔ vorhanden | keiner |

## 7. Funde außerhalb des Auftrags (nur gemeldet)

| Fund | Wohin |
|---|---|
| Autostart steht an zwei Stellen (Manifest, `services.json`) | bekannt als B11 |
| `/tray/status` und `/tray/notify` haben in der Route keine Prüfung auf diesen Rechner, anders als `/tray/command` (◆, von außen nicht getestet) | Phase 4 |
