# OODA 4: Bauen (localCLI und cliAdapter)

Specs: [`specs.md`](specs.md), [`../cliAdapter/specs.md`](../cliAdapter/specs.md). Start: `tb`, auf einem anderen Gerät `tb @gerät`.

## Was wo liegt

| Datei | Aufgabe |
|---|---|
| `menu.py` | Startbild, Suche, F2 bis F8 |
| `pages.py` | der Bildschirm: Stapel von Seiten, Formulare, Tasten; kennt kein Werkzeug beim Namen |
| `jobs.py`, `job_runner.py` | Aufträge als eigene Prozesse, laufen ohne CLI weiter |
| `devices.py` | gespeicherte Geräte, Aufruf über `ssh` |
| `login.py`, `setup.py`, `status.py` | Anmeldung, drei Fragen beim ersten Start, `tb status` |
| `../cliAdapter/` | Vertrag für Werkzeuge, dazu `manifest`, `data`, `logs`; Anleitung in `README.md` |
| `utils/system/profile.py` | Profile und Kontostand (früher `utils/clis/first_run.py`) |

## Ersetzt und gelöscht

`CATEGORIES`, `tb default`, `tb event`, `utils/clis/first_run.py`, `utils/clis/local_cli.py`, `utils/clis/user_dashboard.py`.
Gruppen und Hilfetexte liest `tb help` aus den Befehlen selbst.

## Tests

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests | grün, nach den freigegebenen Korrekturen unten; mit echtem `sshd` und Browser |
| Neu: `tests/test_localui/test_cli_more.py` | 4, grün |
| Gegenprobe an Bildschirm, Menü, Anmeldung | 17 Fehler eingebaut, 14 rot. Übrig: Aufträge mit Eingabe (dafür gibt es jetzt einen Test), Schritte während des Ladens (nur unter Last sichtbar), Geheimnis im Auftrag (`jobs.start` lehnt es ein zweites Mal ab) |
| core, clis, mini, manifest, tb_logger, data, desktop, web gegen den Stand davor | neu rot: 1, war ein Testfehler (letzte Zeile unten), jetzt grün |
| Wheel | enthält alle neuen Dateien, keine alten |

**Freigegeben und korrigiert: Fehler in den Tests, nicht im Code.** localUI/localCLI/cliAdapter: `--fast` 143, `--slow` 102, `--online` 121 grün. Gegenprobe: mit eingebautem Fehler werden die Tests für Anheften, isaa aus, Manifest-Schalter und Tray rot.

| Test | Fehler | Korrektur |
|---|---|---|
| `test_screen::test_pin_is_shared_with_localui`, `test_isaa_off_means_nowhere` | schreiben in den Speicher `main`, localUI nutzt `main-<gerät>` | `default_app_id()` |
| `test_screen::test_the_manifest_copy_of_the_switch_decides_nothing` | vergleicht ein Trefferobjekt mit `True` | `bool(…)` |
| `test_calls::test_same_output_and_exit_code`, Fall `data status` | Dateigröße ändert sich zwischen zwei Aufrufen, auch beim alten Befehl | Zeile `size` nicht vergleichen |
| `test_localui/test_shell::test_every_command_of_the_cli_is_there` | nimmt `data` aus, weil es kein normaler Befehl war | Ausnahme streichen |
| `tests/gui_tray/test_fallback_tray::test_workers_network_blockiert_den_tray_thread_nicht` | verlangt den unsichtbaren Prozess, den B10 als Fehler nennt | verlangt jetzt das sichtbare Terminal mit genau diesem Befehl |

## Nachtrag: Farben, `clear`, Log-Bereich, unbekannter Befehl, F2 → F4

| Punkt | Ursache | Stand |
|---|---|---|
| Unbekannter Befehl | Enter startete den ähnlichsten Treffer: `quit` → `gui init` (lädt und installiert), `foo` → `flow`, `tb foo` → `notebooks` übernahm das Terminal | behoben |
| Fehler in einer Seite oder `sys.exit()` im Vordergrund | nicht abgefangen, prompt_toolkit zeigte einen Traceback und wartete | behoben |
| Logs quer im Bild | Threads (z. B. nach `tb -l`) schrieben direkt auf das Terminal | Log-Bereich und F9 |
| F2-Fehler fehlten in F4 | F2 schrieb nichts in den Logger, F4 liest nur ihn | behoben. Ein gewolltes Stoppen steht als `── Gestoppt ──` im Log des Dienstes und zählt nicht |
| Ablauf im Terminal nicht zu verlassen | Die CLI wartete ohne Grenze. `icli`, `icli2`, `chain`, `cli`, `notebooks`, `toolbox_admin` beenden sich mit Strg+C nicht | 3× Strg+C, an allen sechs geprüft. Tests: `test_cli_foreground.py` |
| Unter Windows leerer Bildschirm beim Start eines Ablaufs | `toolboxv2/__init__.py` startet dort jeden Prozess mit `CREATE_NO_WINDOW`: Der Ablauf bekam eine unsichtbare Konsole, keine Taste kam an. Ebenso F5 (SSH) und Fenster mit `CREATE_NEW_CONSOLE` (Tray) | `utils/system/terminal.py: TerminalPopen`. Mit Windows-Python unter Wine nachgestellt und geprüft, nicht auf echtem Windows |

Tests: `tests/test_localui/test_cli_output.py`. Gegenprobe: 8 Fehler eingebaut, alle rot. `test_menu::test_collection_is_shared_with_the_browser`
wackelt unter Last, vor dem Nachtrag gleich oft wie danach. Unter Windows wird nur aufgefangen, was Python selbst druckt; ungeprüft.

## Gefunden

| Fund | Stand |
|---|---|
| `tb venv` und `tb browser` stürzten ab, ihre Dateien liegen woanders | behoben |
| `tb run`: `tb_lang_cli.py` gibt es nicht mehr | offen; die Hilfe sagt „Fehlt in dieser Installation“ |
| `--delete-data*` war schon vorher kaputt | offen |
| Anmeldecodes für Geräte haben keine Grenze für Versuche | **CRITICAL SECURITY FAILURE**, offen, liegt in CloudM |
| Geheime Argumente einer Funktion stehen in der Prozessliste desselben Rechners | offen, wie in localUI |

## Nicht geprüft

Windows, macOS und ein echtes Tray: Dafür gibt es hier keinen Rechner.

## F5 schlägt Server aus der SSH-Konfiguration vor

`c0` aus `~/.ssh/config` steht in F5 unter den Geräten, Enter übernimmt; `tb @c0` geht sofort. Gespeichert wird nur der Name.

| Fund | Behoben |
|---|---|
| Die CLI übergab immer `-p 22` und überschrieb damit einen anderen Port aus der SSH-Konfiguration | ja |

Geprüft gegen einen echten `sshd` mit eigenem Port. Nicht geprüft: Windows.

## F6 verlässt eine Anwendung, ohne sie zu beenden

Sie läuft in einem eigenen Terminal (`foreground.py: Session`), Linux und macOS mit `pty`, Windows mit ConPTY über `pywinpty`.
Verhalten: specs.md §2. Tests: `tests/test_localui/test_cli_background.py`, echte Abläufe im echten Terminal.

| Windows | Stand |
|---|---|
| Ganze CLI mit Windows-Python 3.12 unter Wine: starten, F6 hinaus und hinein, Alt+6, Eingaben, zweite Anwendung, Beenden mit Rückfrage | geht |
| 3× Strg+C | nur ab der Tastenauswertung geprüft: Die Wine-Konsole endet bei Strg+C selbst, auch mit einem Miniprogramm |
| Microsofts `conpty.dll` aus `pywinpty`, neue Fenstergröße, das Aussehen, Windows Terminal | **nicht geprüft**, Wine kann das nicht. Dort lief Wines eigenes ConPTY |

## F7 öffnet localUI eines Geräts im eigenen Browser

Ein SSH-Tunnel, eine eigene localUI dort, ein Einmal-Schlüssel. Verhalten: specs.md §4, Schutz: localUI/specs.md §6a.
Tests: `tests/test_localui/test_cli_tunnel.py`, mit echtem `sshd`, zweiter ToolBox und Chromium.

| Fund | Behoben |
|---|---|
| Windows: Ein `Include /pfad` in der SSH-Konfiguration ließ F5 mit „Non-relative patterns are unsupported“ ausfallen | ja |

Danach haben zwei Prüf-Agenten (Sicherheit, Fehler) den Stand unabhängig geprüft. Was sie fanden und was jetzt behoben ist:

| Fund | Test |
|---|---|
| **Kritisch:** Ein gekapertes Gerät konnte seine Seite nach `localhost` umleiten und die localUI des PCs bedienen | `DoorTest`, `BrowserTest` |
| Ein anderes Konto auf dem PC konnte über `::1` den Schlüssel abfangen | `DoorTest`, hier übersprungen (kein IPv6 im Testrechner) |
| 3× Strg+C trennte die Verbindung, statt die Anwendung auf dem Gerät zu beenden | `SessionTest` |
| Hängender Tunnel blieb für immer; danach kam stets der vorige Schlüssel | `RepairTest` |
| `LocalForward` oder `RequestTTY` in der SSH-Konfiguration verhinderte F7 | `RepairTest` |
| Zwei CLIs zum selben Gerät warfen sich gegenseitig aus dem Browser | `GateTest` |
| Mehrere Tabs bei schnellem F7; lange Meldung abgeschnitten; Meldung weg nach F6; falscher Grund „Schlüssel“ | `SessionTest` |
| Ein bösartiges Gerät konnte die CLI mit offenen Verbindungen lahmlegen; F7 lud eine `webbrowser.py` aus dem aktuellen Ordner | `DoorTest` |
| Text des Browsers im Bild; Zeitpläne liefen in der Tunnel-Instanz | durchgesehen, ohne eigenen Test |

| Windows (Windows-Python 3.12 unter Wine) | Stand |
|---|---|
| Ganze CLI: F5, Zustand über echtes `ssh.exe` (OpenSSH 9.8, MSYS2), F7, Browser-Aufruf, Eintritt mit Schlüssel | geht |
| F7 und Alt+7 in der Sitzung, Tunnel über `ssh.exe`, Ende ohne Reste | geht, mit einem kleinen Programm anstelle der CLI des Geräts |
| CLI des Geräts in der Sitzung | **nicht geprüft**: MSYS2-`ssh.exe` startet in Wines ConPTY nicht („Win32 error 6“) |
| Microsofts `ssh.exe`, Microsofts `conpty.dll`, Windows Terminal | **nicht geprüft** |
