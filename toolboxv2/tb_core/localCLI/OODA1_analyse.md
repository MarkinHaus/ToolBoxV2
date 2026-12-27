# OODA 1 — Ist-Analyse tb_core/localCLI

Stand: 2026-12-27, gemessen auf `e089329` mit frischem `TB_HOME`.

| Sprint | TB-Weg | Ergebnis | Stand |
|---|---|---|---|
| 1 Planung + 2 QA | OODA 1 | diese Datei | fertig, Antworten in `specs.md` |
| 3 Spec | OODA 2 | `specs.md` | **wartet auf Freigabe** |
| 4 Tests | OODA 3 | `tests/` | offen |
| 5 Implementierung | OODA 4 | Code + Bericht | offen |
| 6 Vollvalidierung | OODA 5 | Bericht | offen |

## 1. Auftrag

Eine übersichtliche CLI statt mehrerer verstreuter. Vor allem für die Profile Server und Entwickler: einen Server oder ein
Gerät ohne Bildschirm steuern, genauso wie den eigenen Rechner. Wichtigste Infos und Befehle sofort sehen und ausführen.
Nichts blockiert. Auf dem Desktop arbeitet sie mit dem Tray zusammen. Das MCP-Tool gehört nicht dazu.

## 2. Bestand

| Teil | Zustand | Vorschlag |
|---|---|---|
| `CATEGORIES` + `run_interactive_help` (`__main__.py`) | von Hand gepflegt; 12 von 42 Befehlen fehlen: `!`, `default`, `depsy`, `event`, `flow`, `help`, `llm-gateway`, `local-cli`, `local-ui`, `mods`, `tray`, `version` | löschen |
| Zweite Liste bei „Unknown command“ (`__main__.py`) | von Hand gepflegt, weicht von der ersten ab | löschen, gleiche Quelle wie das Menü |
| `status_helper`, `_run_server_overview`, `_run_business_overview` | drei Übersichten hintereinander, die sich widersprechen | eine Übersicht |
| `utils/clis/first_run.py` | Logik für das Profil **und** Fragen im Terminal; Deutsch und Englisch gemischt. Die Logik nutzen auch localUI, Tauri und die Geräte-Anmeldung | Logik behalten, Fragen in die neue CLI |
| `utils/clis/local_cli.py` | heißt wie die CLI, ist aber nur noch die Anmeldung | in `localCLI/` als `login.py`, alte Datei löschen |
| `tb_core/localCLI/menu.py` | Suche, Starten, Dienste; ein Lauf sperrt das Menü bis zum Ende | Grundlage der neuen CLI |
| `utils/clis/user_dashboard.py` (1917 Zeilen) | nur noch über `tb default` erreichbar, kein Profil führt dorthin | löschen (Frage 4) |
| `localUI/commands.py`, `cli_probe.py` | liest alle 167 Aufrufe aus der CLI selbst: 2,5 s beim ersten Mal, danach 2 ms; Argument-Liste ohne Shell | wiederverwenden |
| `ServiceManager` | Status aller 12 Dienste in unter 10 ms | wiederverwenden |

## 3. Brüche (alle ausgeführt oder im Code belegt)

| Nr. | Was passiert | Folge |
|---|---|---|
| B1 | Profil Server: `tb` druckt die Dienste und endet | kein Menü, keine Aktion, gerade dort, wo man es braucht |
| B2 | `tb event` steht in `RUNNER_KEYS`, hat aber keinen Runner | `KeyError` |
| B3 | `tb status` endet mit Exit-Code 1, sobald der Worker-Manager nicht läuft | Skripte und Fernabfragen sehen einen Fehler |
| B4 | `tb status` meldet „No services found“ und darunter 12 Dienste | widersprüchlich |
| B5 | Zustand „Down“ bei 0 von 12, „Healthy“ nur bei 12 von 12. Dazu zählen `gui`, `tray`, `icli` | ein gesunder Server kann nie „Healthy“ sein |
| B6 | `tb db` ohne Terminal: `EOFError` mit Traceback; `tb help` ohne Terminal: keine Ausgabe | über eine Fernverbindung ohne Terminal unbrauchbar |
| B7 | Vor fast jedem Befehl steht der Startblock (Name, ID, PID …) | Ausgabe schwer lesbar und nicht maschinell nutzbar |
| B8 | Startet ein Dienst nicht, heißt es nur „Process exited immediately“; seine Ausgabe wird verworfen | Ursache nicht auffindbar |
| B9 | `start_service` druckt Konfiguration und Befehl als Debug-Ausgabe | zerstört das Vollbild-Menü, kann Werte aus Argumenten zeigen |
| B10 | Tray „Workers Network“ startet `tb workers live` ohne Terminal | es erscheint nichts |
| S1 | **Sicherheit:** `local_cli.py` druckt nach der Browser-Anmeldung die ganze Antwort samt Zugriffs-Token ins Terminal (`print(payload) #TODO`) | Token landet im Verlauf und in Mitschnitten |
| S2 | **Sicherheit:** „Just a Guest“ meldet in Wahrheit als lokalen Admin an | Name führt in die Irre |

## 4. Vorschlag

### Ein Bildschirm: `tb`

```
ToolBox 0.1.29 · web1 · Server                      Dienste 2/2 · Fehler 24 h: 3
────────────────────────────────────────────────────────────────────────────────
> work_

❯ workers status        Zustand der Worker
  workers start         Worker starten
  services restart      Dienst neu starten

Aufträge
  ● build               läuft   0:42   Paket 3 von 7
  ✓ logs show           fertig  1,2 s
────────────────────────────────────────────────────────────────────────────────
Enter starten · F2 Dienste · F3 Aufträge · F4 Fehler · F5 Gerät · Esc Ende
```

| Punkt | Verhalten |
|---|---|
| Oben | Gerät, Profil, Dienste, Fehler. „2/2“ zählt nur Dienste, die laufen sollen (Autostart) oder laufen |
| Ohne Suchtext | Gesammeltes und zuletzt Genutztes; beim ersten Mal ein Vorschlag je Profil |
| Quelle | Befehle, Flows und Funktionen aus der ToolBox selbst, keine Liste von Hand |
| Ohne Terminal | `tb status` und `tb status --json`: kurz, sauber, Exit-Code 0, wenn die Abfrage gelang |

### Nicht blockierend

Jeder Befehl läuft als eigener Prozess im Hintergrund. Seine Ausgabe steht in einer Datei unter `TB_HOME`. Deshalb läuft er
weiter, wenn die CLI zugeht oder die Verbindung abreißt, und jede weitere CLI sieht ihn. Befehle, die ein Terminal
brauchen (`docksh`, `workers live`, `icli`), bekommen es ganz und geben es danach zurück.

### Entferntes Gerät

`tb @web1` öffnet dieselbe CLI auf dem Gerät, `tb @web1 status` führt einen Befehl dort aus. Empfehlung: über das `ssh` des
Systems. Schlüssel, Rechte und Verschlüsselung kommen von dort, es öffnet sich kein neuer Port und es gibt keinen zweiten
Anmeldeweg. Geräte legt man einmal mit Name und Adresse an; Schlüssel oder Passwörter speichert die ToolBox nicht.

### Tray auf dem Desktop

Die CLI startet das Tray, wenn ein Desktop da ist und noch keines läuft; über SSH und auf Servern nie. Das Tray bekommt
„Terminal öffnen“ und „Aufträge“, und es meldet, wenn ein langer Auftrag fertig ist.

## 5. Sicherheit

| Punkt | Regel |
|---|---|
| Befehle lokal | immer Argument-Liste, nie `shell=True` |
| Befehle per SSH | SSH übergibt immer an eine Shell auf der Gegenseite. Jedes Argument wird deshalb maskiert (`shlex.join`). Ist die Gegenseite Windows, passt diese Maskierung nicht: dort nur die CLI öffnen, keine Einzelbefehle |
| Gerätename | darf nicht mit `-` beginnen, sonst liest `ssh` ihn als Option |
| Host-Schlüssel | Prüfung von SSH bleibt an, wird nie abgeschaltet |
| `user`, `--delete-*` | nur mit Admin-Anmeldung und abgetippter Bestätigung |
| Grenze dieses Schutzes | **`CRITICAL SECURITY FAILURE`, falls man ihn als Zugriffsschutz versteht:** Wer als derselbe Betriebssystem-Nutzer angemeldet ist, kann die Daten der ToolBox direkt ändern. Die Prüfung schützt vor Versehen. Der echte Schutz ist die Anmeldung am System und der SSH-Schlüssel |

## 6. Fragen an den Owner (alle nach Empfehlung beantwortet)

1. Wie soll die CLI ein entferntes Gerät erreichen? Empfehlung: SSH.
2. Was passiert mit laufenden Aufträgen, wenn die CLI zugeht? Empfehlung: weiterlaufen.
3. Was ist nach dem Öffnen am wichtigsten? Empfehlung: Suche mit Aufträgen, Zustand in der Kopfzeile.
4. Darf `user_dashboard.py` samt `tb default` weg? Empfehlung: ja.

## 7. Noch nicht geprüft

Windows und macOS, ein echtes Tray (hier gibt es keinen Desktop) und eine echte SSH-Verbindung. SSH prüfe ich in Sprint 4 und 6
gegen einen echten `sshd` in dieser Umgebung.
