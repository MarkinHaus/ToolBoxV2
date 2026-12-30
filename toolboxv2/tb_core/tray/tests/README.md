# Tests des Trays (Phase 5)

Ausführen: `tb --test desktop` · mit Windows (Wine) und echter Leiste: `tb --test desktop --online`. Nach der Freigabe eingefroren.

| Datei | Prüft | Stufe |
|---|---|---|
| `test_ensure` | wann das Icon startet, nur eines, Schalter im Manifest, kein Icon mit Grund: A4, A5, A6 | slow |
| `test_menu` | das Menü, wie es eine Leiste sieht und anklickt, Favicon, Meldungen, Verbrauch: A1, A7, A15, A17 | slow |
| `test_quit` | was „Beenden“ beendet und was nie: A2, A3, A7, A13 | slow |
| `test_cli` | `tb tray`, Autostart, Seite im echten Terminal: A8, A9, A10 | slow |
| `test_app` | Tray und Tauri-App, wer `/tray/*` benutzen darf: A11, A12 | slow |
| `test_ways` | Beenden über localUI, verpackte App, gelöschter Datenordner, Wettlauf um die Sperre (Phase 7); neu gestartete App, Änderung während des Menübaus, Schalter in localUI (Phase 8); was beim Stoppen weiterläuft, offenes Menü, Linksklick, Zeile im Autostart (Phase 9) | slow |
| `test_real_app` | die gebaute Tauri-App unter Xvfb: Anmelden, HUD, Schließen und Zurückholen, Starten, Beenden: A11 | online |
| `test_panel` | `xfce4-panel` mit echtem Mauszeiger: A1, A2 | online |
| `test_windows` | Windows oder Wine, mit Maus und Tasten: A1, A2, A4, A10, A16 | online |
| `test_live` | echtes Windows und macOS: ein Tag mit dem Icon, Schalter, Start nach der Anmeldung, installiertes `tb`, die App: A1, A2, A4, A7, A10, A11, A16, A17 | online |
| `_install_run.py` | kein pytest, für Wegwerf-Rechner: echter Installer, dann Update, dann Deinstallieren | nur im Workflow |

A14 prüft der vorhandene Wächter `tests/test_localui/test_language.py`.

## Doubles

| Double | Warum |
|---|---|
| Tray-Leiste (`_env.Bar`) | ein Programm auf einem eigenen, echten D-Bus. Sie liest und klickt über dasselbe Protokoll wie KDE und Xfce. Die echte Leiste: `test_panel` |
| Tauri-App (`test_app.APP`) | braucht einen Bau von 2 GB. Ein Programm, das dieselbe Verbindung öffnet. Die echte App: `test_real_app` |
| Browser, Terminalprogramm | schreiben nur auf, womit sie gestartet wurden |

`tb`, Dienste, Aufträge, Daemon, localUI und Terminal sind echt.

## Braucht

| Für | |
|---|---|
| alle | `dbus-daemon` und `dbus-fast` (Linux) |
| `test_panel` | `Xvfb xfce4-panel openbox xdotool` |
| `test_real_app` | `Xvfb openbox xdotool` und `TB_APP=<target>/debug/simple-core` aus `cargo build` in `simple-core/src-tauri` (braucht `libwebkit2gtk-4.1-dev libssl-dev librsvg2-dev`, einen Ordner `toolboxv2/dist` und `binaries/uv-<triple>`) |
| `test_windows` in Wine | `wine Xvfb`, dazu `WINEPREFIX`, `TB_WINE_PYTHON` (eine `python.exe`, z. B. aus dem NuGet-Paket `python`), `TB_WINE_SITE` |
| `test_live` | `TB_LIVE=1` und einen echten Desktop. Es bedient die Leiste des Rechners; der Workflow `tray.yml` macht das auf Runnern. Bilder nach `TB_LIVE_PICTURES` |

Den Ordner für `TB_WINE_SITE` füllt `uv pip install --python-platform x86_64-pc-windows-msvc --only-binary :all: --target <Ordner>` mit den Abhängigkeiten von `toolboxv2[tray]`.
Fehlt etwas, wird der Test mit Grund übersprungen.
