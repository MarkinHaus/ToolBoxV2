# tb_com, Phase 7: Warum die Tests unter Windows 35 Minuten brauchten

Lesezeit: 4 Minuten. Grundlage: isaas Bericht vom 28.12.2026 (Windows, Python 3.12, uv) und eigene Messungen mit Windows-Python 3.12 unter Wine. Wine ist langsamer als echtes Windows: Verhältnisse zählen, Sekunden nicht.

## 1. Wohin die Zeit ging

| Block | Ursache | Beleg | Korrektur |
|---|---|---|---|
| 9–12 min bis zum ersten Test, in **jedem** Bereich | wahrscheinlich der Schreibschutz (`tests/schreibschutz.py`): Controller **und** 8 Worker lasen alle echten Datenordner, vorher und nachher. 18 Durchgänge, 4 Zugriffe je Datei | `manifest`: hier 9 s, bei dir 30 min. Es wächst also mit deinen Daten, nicht mit den Tests. **Auf deinem Rechner nicht gemessen** | nur der Controller, 2 Durchgänge; unter Windows kein Zugriff je Datei. Über 5 s steht die Dauer in der Ausgabe |
| ~7 s je Test | Prozessstarts: 300 Stück, davon 95 % der Zeit Importe | 801 von 1053 s Testzeit waren Warten auf Starts | Prozesse dienen nacheinander mehreren Tests (§3) |
| rote Tests bis zum Zeitlimit | echter Fehler F-Hub1 (§2) | mit altem Hub rot, mit neuem grün | behoben |
| Endspurt | ganze Dateien je Worker, `test_link.py` als letzte | – | `com` verteilt einzelne Tests (`SPREAD` in `conftest.py`) |
| jeder `tb …`-Aufruf | lud den MCP-Server mit | `tb com status` 1,2 → 0,7 s (Linux) | wird erst bei `tb mcp` geladen |

Nicht die Ursache: der uv-Starter (0,03 s je Start) und „jedes Kind lädt ganz toolboxv2“ (die Kinder laden nur `tb_*`).

| `com` | vorher | nachher |
|---|---|---|
| Windows-Python unter Wine, 4 Worker | 294 s, Testzeit 1053 s | 139 s, Testzeit 502 s |
| Linux, 4 Kerne | 60 s, Testzeit 195 s | 47 s, Testzeit 132 s |

## 2. Echte Fehler, die dabei herauskamen

| Fund | Folge | Korrektur | Test |
|---|---|---|---|
| **F-Hub1**: `errno.EHOSTUNREACH` ist unter Windows-Python 10065, ZMQ meldet 110 | der Vermittler starb, sobald ein Partner verschwand | `zmq.EHOSTUNREACH` | `HubLivesTest` (3) |
| Abbruch beim Aufräumen | Sperre und Port blieben belegt, das TB_HOME war blockiert | jeder Schritt läuft, auch wenn ein anderer scheitert | `test_failed_hub_gives_everything_back` |
| nach einem Link-Ende las der Vermittler weiter (`not a socket`) | derselbe Tod, auch unter Linux möglich | prüft den Socket | `test_hub_outlives_a_node_…` |
| erster neuer Versuch erst nach 2 s, verloren nach `dead_s / 2` | kurzer Ausfall wurde `NodeLost` | Beginn bei 0,2 s, dann verdoppeln | `test_short_break_is_no_error` |
| `share` spielte ein Paket doppelt ein | überflüssige Konfliktkopie, nichts verloren | bekannte Stände werden übersprungen | `test_same_key_changed_on_both_sides` |

`test_process_dies` (F-Timing) ist mit dem neuen Hub unter Wine 4 von 4 mal grün, Grenze unverändert.

## 3. Was sich an den Tests geändert hat

**Kein Test entfällt, keine Grenze ist gelockert, 3 sind neu (147).** 54 eingebaute Fehler werden weiterhin alle rot.

Ein Prozess wird nur wiederverwendet, wenn er sauber ist: kein Thread übrig, kein Logger, kein umgebogener Code. Sonst beendet er sich. Jeder Test hat weiter eigenes TB_HOME, eigene Umgebung und ein neues `com`. Wo der neue Prozess selbst geprüft wird (Speicher, Isolation), steht `fresh=True`.

| Test | Änderung |
|---|---|
| PID-Vergleiche, hartes Beenden | nimmt die PID, die der Prozess selbst meldet (uv-Starter) |
| `test_one_gib_…` | Speicher unter Windows über `psutil`; gleiche Grenzen |
| Dateien lesen | immer UTF-8 |
| `test_stream_breaks_with_node_…` | hält nach 15 Teilen an, statt auf den richtigen Moment zu hoffen |
| `test_level_prozess_…` | wartet auch auf den zweiten Prozess |
| `test_tb_start_creates_no_backslash_entries` (`manifest`) | war auch unter Linux rot: `tb manifest` startet keine App mehr und legt `.info/pids` zu Recht nicht an. Der Test startet jetzt zusätzlich `tb -v` und damit wieder die App |

## 4. Offen

| Punkt | Wer |
|---|---|
| echte Zeiten auf deinem Rechner | isaa, T1 |
| Umlauf p50 1,7–2,15 ms statt 1 ms (§15): Rohwert von ZMQ dort messen, dann entscheiden | isaa, dann du |
| 1 GiB, 10 000 Nachrichten, Umlauf: unter Wine nicht aussagekräftig (rohes ZMQ 25-mal langsamer als Linux) | isaa, T1 |
| 6 Tests des echten `tb com`-Eingangs liefen nur unter Linux | isaa, T1 |
| Sandbox, Windows ↔ Sandbox | isaa, sobald Docker läuft |
