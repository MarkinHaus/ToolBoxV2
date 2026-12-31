# OODA 5 – Betrieb

**Läuft in Wheel, Installer und Container. Ein Fehler gefunden und behoben (§2).** Stand: zusammengeführt mit master `f3bfd54`, ohne Konflikte. Umgebung: Linux, 4 Kerne, kein Zugang zu Modell-Anbietern und zur Registry.

## 1. Echt ausgeführt

Aufbau: `tb local-ui` und der Agent (`FlowAgent` der Installation) in getrennten Prozessen, OBS in Chromium. Das Sprachmodell ist ein Ersatz-Server über HTTP. „Live“ = Schritte, die während des Laufs auf der Seite standen, abgefragt alle 0,3 s; am Ende waren in jeder Zeile mit Live-Schritten alle da.

| Installiert als | Schritte | live | Prompt beim Aufklappen | `MessageTooLarge` |
|---|---|---|---|---|
| alt zum Vergleich (`38c0538`) | 26 | **0** | – | 0 (sendet gar nicht) |
| Wheel mit Feature-Zips, venv | 46 | 45 | ja | 0 |
| Wheel, lange Prompts | 41 | 37 | ja | 0 |
| `installer.sh --mode uv` mit `TB_WHEEL`, so ruft ihn die Desktop-App auf | 26 | 23 | ja | 0 |
| Container `python:3.11-slim`, Benutzer 1000 | 26 | 22 | ja | 0 |

Desktop-App: `cargo build` mit dem neuen Wheel im Paket geht (2 min 12 s), der Prozess läuft unter Xvfb. **Das Fenster habe ich nicht gesehen**, das Bild blieb leer.

## 2. Gefunden und behoben

isaa wird getrennt vom Kern ausgeliefert. Ein **neues isaa auf altem Kern** trennte die OBS-Verbindung (`FastTB` hat dort kein `ws_join_channel`). Jetzt bleibt die Seite verbunden wie bisher, und im Log steht, dass die ToolBox älter ist als isaa. Test `test_obs_old_core.py`: ohne Fix rot, mit Fix grün.

## 3. Bestandsnutzer

| Fall | Ergebnis |
|---|---|
| `TB_HOME` der alten Version, dann neue Version | geht, nichts umzustellen |
| Web neu, Agent alt | geht, auch live |
| Web alt, Agent neu | wie bisher: keine Live-Schritte |
| Nachricht mit 3,5 MB, neu → neu | kommt an |
| neu → alt | große fehlt **ohne Meldung**, kleine kommen an |
| alt → neu | große fehlt mit der alten Fehlermeldung, kleine kommen an |

**Beim Aktualisieren alle ToolBox-Prozesse neu starten**, den Kern vor isaa oder zusammen mit isaa.

## 4. Tests, Vergleich mit master `f3bfd54`

@@TESTS@@

## 5. Neben der Aufgabe gefunden, nicht angefasst (`OFFEN.md` §4)

| | |
|---|---|
| `Dockerfile.toolbox` baut nicht | `toolboxv2/favicon.ico` fehlt im Repo, auch auf master |
| `tb local-ui` ohne Schreibrecht in `site-packages` | bricht beim Start ab, will dort `docs/` anlegen. Im Container-Lauf oben das Recht gegeben |
| OBS zeigt jeden Werkzeugaufruf doppelt | in der alten Version genauso aufgezeichnet |

## 6. Nicht geprüft

| Punkt | Grund |
|---|---|
| Lauf mit echtem Modell | kein Schlüssel hier |
| `Dockerfile.toolbox` im Ganzen | siehe §5; mit Platzhalter dann `deb.debian.org` gesperrt |
| Installer: `native`, `docker`, `source` | nicht ausgeführt; die Registry ist gesperrt. Bei `uv` habe ich die Netzprobe auf pypi.org umgelenkt |
| Windows, macOS | keine Rechner |
| Verwerfen nach 60 s, Warten bis 30 s | gebaut, ohne Test |
