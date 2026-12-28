# Tests von localCLI und cliAdapter (OODA 3)

Ausführen: `tb --test localui` (Bereich enthält localUI, localCLI und cliAdapter), mit echtem SSH: `tb --test localui --online`
(braucht `openssh-client` und `openssh-server`). Nach der Freigabe eingefroren.

| Datei | Prüft | Stufe |
|---|---|---|
| `cliAdapter/tests/test_contract` | Vertrag, Finden, Laden, defekte Dateien: D1–D3, D11 | fast + slow |
| `cliAdapter/tests/test_guard` | Rechte, Bestätigung, Geheimnisse: D8, D9 | fast |
| `cliAdapter/tests/test_manifest_tool` | D5, B15 an einer echten Datei | fast |
| `cliAdapter/tests/test_data_tool` | D6 an einem echten Speicher | fast |
| `cliAdapter/tests/test_logs_tool` | D7 an echten Log-Dateien, 100 MB | fast + slow |
| `test_jobs` | Aufträge als echte Prozesse: A4–A6, B14 | slow |
| `test_devices` | Geräte speichern, `ssh`-Aufruf: A9 | fast |
| `test_ssh` | `tb @gerät` gegen einen echten `sshd`: A8 | online |
| `test_calls` | `tb status`, `tb help`, alte Namen, Werkzeuge: A1, A7, D1, D2, D4, B6, B7, B16 | slow |
| `test_screen` | Startbild und Suche im echten Terminal: A2, A15, A16, A21 | slow |
| `test_run` | Starten, Rechte, Gedanken im echten Terminal: A3, A4, A6, A10, A14 | slow |
| `test_pages` | F2, F5, F8 und native Seiten im echten Terminal: A9, A13, A19, A20, D7, D10, B8–B13 | slow |
| `test_login` | Anmeldung ohne Token-Ausgabe, Pfeiltasten: A11, B17 | slow |
| `test_tray` | wann das Tray startet, Menü, Meldung: A12, B10 | fast + slow |

A18 prüfen die vorhandenen Tests, sobald ihr Importpfad umgestellt ist (Liste unten).

## Schnittstellen, die die Tests festlegen

| Modul | Funktionen |
|---|---|
| `cliAdapter` | `names()`, `load(name)`, `as_text(page)`, `Tool`, `Row`, `Page`, `Action`, `Goto`, `Command`, `ToolError` |
| `cliAdapter.guard` | `run(tool, path, key, row_id, values, *, admin, confirm)`, `terminal_only(argv)`, `is_secret(name)` |
| `localCLI.jobs` | `start(argv, shown=None, env=None)`, `all()`, `output(id)`, `stop(id)`; Zustände `running`, `ok`, `error`, `stopped`, `lost` |
| `localCLI.devices` | `all()`, `save(name, target, port, tb, old=None)`, `remove(name)`, `command(device, argv, tty, ask=True)` |
| `utils.extras.fallback_tray` | `wanted(profile, running, autostart)`, `job_notices(jobs, known)`, `terminal_command(argv)` |
| `ServiceManager` | neu `last_output(name)` |
| `tb data import` | neu `--key-env` |

## Doubles, nur an der Prozessgrenze

Das Browser-Programm bei der Anmeldung, die Bibliothek `pystray` (hier gibt es keinen Desktop) und das Log eines anderen
Prozesses als angehängte Zeile. `tb`, Terminal, Speicher, Aufträge und `sshd` sind echt.

## Nachweis

174 Tests in 14 Dateien. Stand Sprint 4:

| Was | Ergebnis |
|---|---|
| Rot im Checkout | 151 Tests (fast + slow): 7 grün, weil sie schon heute stimmendes Verhalten festhalten. Der Rest rot, weil der Code fehlt oder der Fehler aus der Spec auftritt |
| Grün gegen einen Prototyp außerhalb des Repos | 99 Tests: alle 62 von `cliAdapter`, `test_jobs`, `test_devices`, `test_tray` ohne `NoTrayTest`, 6 von 10 aus `test_ssh` (echter `sshd`), 3 von 4 aus `StatusTest`, der Test zu B16 |
| Gegenprobe | 37 gezielte Fehler im Prototyp. 33 fielen sofort auf, 4 erst nach Verschärfung der Tests |
| **Nur rot gesehen** | Startbild, Seiten F2/F5/F8, Anmeldung, Menü über SSH, der Rest von `test_calls`, `NoTrayTest`. Dafür gibt es noch keinen Code; Gegenprobe in Sprint 5 |
| Hier nicht prüfbar | Windows, macOS, ein echtes Tray |

## Geänderte alte Tests

| Datei | Änderung | Wann |
|---|---|---|
| `localUI/tests/test_menu.py` | Ein Lauf sperrt das Menü nicht mehr; `tb` ohne Terminal zeigt den Zustand | jetzt |
| `tests/test_localui/test_menu_more.py` | zwei Beschriftungen („eigener Dienst“, „anheften“) | jetzt |
| `test_account_link_flow`, `test_first_run_onboarding`, `test_tray_daemon_integration`, `test_state_dir`, `test_onboarding_auth` | nur der Importpfad `utils.clis.first_run` → `utils.system.profile` | mit dem Umzug in Sprint 5 |
| `test_clis/test_cli_service_manager.py` | drei Zeilen: `db` ist kein Dienst mehr (B12). Zwei andere Tests der Datei sind schon heute rot | Sprint 5 |
