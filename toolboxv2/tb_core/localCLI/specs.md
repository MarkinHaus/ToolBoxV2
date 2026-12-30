# Specs — localCLI (OODA 2.1)

Stand: 2026-12-27 · **freigegeben** (Specs). Ergänzungen aus Sprint 4: B11-Taste `m`, B15 bis B17, A19 bis A21. Grundlage: [`OODA1_analyse.md`](OODA1_analyse.md), die Vorlage des
Owners (OODA 2.1 und Mockup). Das Mockup [`mockup.html`](mockup.html) zeigt echte Befehle, Abläufe, Funktionen, Dienste,
Manifest-Werte, Daten und Logs aus einem frischen `TB_HOME`.

Zu dieser Spec gehört [`cliAdapter/specs.md`](../cliAdapter/specs.md): die Stelle, an der weitere CLI-Werkzeuge angebunden werden.

Entscheidungen des Owners: Fernzugriff über SSH · Aufträge laufen weiter · Startbild mit Suche und Aufträgen ·
`user_dashboard.py` samt `tb default` wird gelöscht · keine zwei Lenkräder: localCLI und localUI teilen Katalog, Sammlung und Prüfungen ·
Manifest, Daten und Logger sind von Anfang an nativ dabei, weitere Werkzeuge folgen über den Adapter.

## 1. Aufrufe

| Aufruf | Verhalten |
|---|---|
| `tb` | öffnet die CLI, in jedem Profil. Ohne Terminal: dasselbe wie `tb status` |
| `tb local-cli` | bleibt als zweiter Name |
| `tb status` | kurze Übersicht: Version, Gerät, Profil, Dienste, Fehler 24 h, laufende Aufträge. Exit-Code 0, wenn die Abfrage gelang, auch wenn Dienste stehen |
| `tb status --json` | dieselben Daten als eine JSON-Zeile, sonst nichts auf der Ausgabe |
| `tb help` | alle Befehle nach Gruppen, aus der CLI selbst gelesen. Geht auch ohne Terminal |
| `tb <unbekannt>` | nennt die ähnlichsten Befehle, Exit-Code 1 |
| `tb @web1` | öffnet die CLI auf dem Gerät; geht auch mit einem Namen aus der SSH-Konfiguration, der nicht eingetragen ist |
| `tb @web1 <befehl …>` | führt einen Befehl dort aus, mit dessen Ausgabe und Exit-Code |
| `tb @` | listet die Geräte und die Server, die `ssh` außerdem kennt |
| `tb manifest`, `tb data`, `tb logs` | ohne Unterbefehl im Terminal: native Seite des Werkzeugs. Mit Unterbefehl wie bisher |
| `tb default`, `tb event` | entfallen |

## 2. Bildschirm

```
ToolBox 0.1.29 · web1 · Server                      Dienste 2/2 · Fehler 24 h: 3
> work_

❯ ★ workers status      Befehl     ToolBoxV2 Worker Manager
    workers start       Befehl     ToolBoxV2 Worker Manager

Aufträge
  ● build all           läuft 0:42   Paket 3 von 7
  ✓ logs status         fertig 1,2 s

Enter starten · Tab Details · + anheften · F2 Dienste · F3 Aufträge · F4 Fehler · F5 Geräte · F6 Terminal · F7 Browser · F8 Werkzeuge
```

| Punkt | Verhalten |
|---|---|
| Kopfzeile | Version, Gerät, Profil, Admin ja/nein, Dienste, Fehler. Über SSH farbig hinterlegt, damit man das Gerät nicht verwechselt |
| Dienste `2/2` | es zählen nur Dienste mit Autostart und solche, die laufen |
| Suche | über Befehle, Werkzeuge, Abläufe, Funktionen, Mods und Apps; Angeheftetes zuerst, dann zuletzt Genutztes |
| Wahlbefehle | Kennt ein Befehl feste Aktionen, ist jede ein eigener Treffer: `workers status`, `workers live`, `logs server up`. In der CLI ist `workers` heute ein einziger Eintrag |
| Ohne Suchtext | Angeheftetes, dann zuletzt Genutztes. Ist beides leer: `status`, `services status`, `workers status`, `logs` und `manifest`, soweit es sie gibt |
| Kein Treffer | nennt die ähnlichsten. Enter startet davon **nie** etwas von selbst (`quit` startete sonst `gui init`), sondern meldet „gibt es nicht“. Mit den Pfeiltasten gewählt, startet auch ein ähnlicher |
| `tb` davor | `tb logs` findet dasselbe wie `logs` |
| `clear` | auch `cls` oder Strg+L auf jeder Seite: leert Log-Bereich, Meldungen, Suche und die fertigen Aufträge auf der Startseite. Gelöscht wird nichts, F3 und die Log-Dateien behalten alles |
| Log | Was der Prozess druckt oder loggt, steht nie quer im Bild, sondern in einem festen Bereich über den Tasten: die letzten drei Einträge mit Uhrzeit, Warnungen gelb, Fehler rot. Unter 24 Zeilen Höhe ist es einer. Ohne Einträge gibt es den Bereich nicht. Fortschrittsbalken zählen nur mit ihrem Endstand, ein Traceback gehört zu seiner Meldung |
| F9 | alle Einträge dieser Sitzung (höchstens 500), Enter zeigt den vollen Text, `c` leert, `l` öffnet die Log-Dateien |
| Farben | nur die 16 Farben des Terminals, damit helles und dunkles Thema stimmen. `NO_COLOR` schaltet sie ab, in Pipes sind `tb help` und `tb status` farblos |
| Fehler in der CLI | ein Fehler in Seite, Taste oder Vordergrund-Befehl wird gemeldet und geloggt; das Menü läuft weiter |
| `!` am Anfang | der Rest ist ein Gedanke und landet mit Enter im Vault, in derselben Tagesnotiz wie bei localUI. Ohne Vault-Ordner steht dort, wie man ihn wählt |
| `+` | heftet an oder löst. Dieselbe Sammlung wie in localUI |
| Aufträge | die letzten fünf mit letzter Ausgabezeile; aktualisieren sich von selbst |
| F2 Dienste | Enter startet oder stoppt, `a` Autostart, `n` eigener Dienst (Name, Befehl, Autostart), `m` übernimmt die Autostart-Liste des Manifests (nur sichtbar, wenn sie abweicht, B11). Bei Fehlstart steht der Grund darunter |
| F3 Aufträge | alle; Enter zeigt die laufende Ausgabe, `x` oder Entf stoppt |
| F4 Fehler | letzte 24 Stunden, gleiche zusammengefasst, auch Fehlstart und Absturz eines Dienstes aus F2 (überwacht, solange die CLI offen ist), Enter zeigt den vollen Text und führt weiter ins Log |
| F5 Geräte | §4 |
| F6 Terminal | der markierte Befehl bekommt das ganze Terminal, danach kommt das Menü zurück |
| F6 oder Alt+6 in der Anwendung | zurück ins Menü, **die Anwendung läuft weiter**. Oben steht „● … läuft · F6“. Dieselbe Taste führt wieder hinein, das Bild wird neu gezeichnet; bei einfachen Programmen stehen die letzten Zeilen da. Umschalt+F6 kommt als F6 bei der Anwendung an. Ist sie inzwischen fertig, steht das oben, F6 zeigt ihr Ende |
| Zweite Anwendung | Immer nur eine. „… läuft noch und muss zuerst geschlossen werden“: schließen und neue starten, zurück zur laufenden, oder Esc |
| CLI beenden, während eine läuft | „… läuft noch. Sicher beenden?“: zurück zur Anwendung (erste Wahl) oder Anwendung schließen und CLI beenden. Wird das Fenster geschlossen, endet sie mit |
| Grenzen | Sie lebt so lange wie die CLI. Unter Windows braucht es `pywinpty` (Abhängigkeit nur dort); fehlt es, bleibt nur 3× Strg+C, und die CLI sagt das |
| Zurück aus dem Terminal | Oben steht sofort, was läuft und wie man zurückkommt. Ein Strg+C bekommt der Befehl selbst. **Drei innerhalb von 2 s beenden ihn immer**, auch wenn er hängt oder Strg+C abfängt; danach steht das Menü wieder da. Beendet wird nur seine eigene Sitzung, gestartete Dienste laufen weiter. Unter Windows zählt die Taste nur, solange das Fenster vorn ist |
| F7 oder Alt+7, Browser | öffnet localUI. In F5 und in der CLI eines Geräts die des Geräts: §4, „Browser eines Geräts“. Umschalt+F7 kommt dort als F7 an |
| F8 Werkzeuge | alle Werkzeuge mit ihrer Stufe (automatisch, angebunden, nativ); Enter öffnet die native Seite oder die Befehle des Werkzeugs |
| Ersatztasten | Alt+2 bis Alt+9, weil manche Terminals und SSH-Programme F-Tasten abfangen |
| Buchstaben | auf dem Startbild suchen sie. Auf allen anderen Seiten sind sie Tasten, dort öffnet `/` die Suche |
| Eingaben | Pflichtfelder werden gefragt, Tab zeigt alle Felder. Geheime Werte bleiben verdeckt |
| isaa aus | dann nennt die CLI es nirgends, auch nicht in Suche, Diensten und Werkzeugen. Aus ist es, wenn der Feature-Loader es abschaltet **oder** die Einstellung in localUI aus ist. Das Manifest entscheidet nichts (B15) |
| Schmales Terminal | ab 80 × 24 voll bedienbar. Darunter entfällt zuerst die Beschreibung, nie eine Taste |
| Tempo | erstes Bild in höchstens 2 s (heute 3,7 s), Tastendruck unter 100 ms, auch während Aufträge laufen |

### Sprache

`app.language` im Manifest gilt für alle Seiten, Meldungen und Befehle von localCLI und cliAdapter. Der erste Start fragt auf Deutsch und
nimmt `en` als Antwort; danach geht es auf Englisch weiter. Regeln: [`lang/README.md`](../lang/README.md).

## 3. Aufträge

| Punkt | Regel |
|---|---|
| Start | Enter startet im Hintergrund. Das Menü bleibt sofort bedienbar, mehrere Aufträge gleichzeitig sind möglich |
| Prozess | ein kleiner eigener Prozess führt den Auftrag aus, schreibt Ausgabe und Exit-Code und hängt an keiner CLI |
| Ablage | `TB_HOME/.info/jobs/<id>/`, je Auftrag ein Ordner, nur für den Nutzer lesbar. Befehlszeile mit verdeckten geheimen Werten |
| Umfang | die letzten 50 fertigen; je Auftrag höchstens 5 MB Ausgabe, danach mit Hinweis gekürzt |
| Verbindung weg | der Auftrag läuft weiter und steht in der nächsten CLI. Ausnahme: ein Server, dessen `logind` alle Prozesse beim Abmelden beendet (`KillUserProcesses=yes`, nicht der Normalfall) |
| Stoppen | nur der eigene Prozessbaum. Vorher wird geprüft, dass die Prozessnummer noch zu diesem Auftrag gehört |
| Prozess verschwunden | Zustand „abgebrochen“, nie „läuft“ |
| Befehl will eine Eingabe | er bekommt im Hintergrund keine und endet. Die CLI bietet F6 an und merkt sich das für diesen Befehl |
| Ausgabe enthält ein Geheimnis | `data export`, `manifest show`, `session generate-secret`, `user rotate-minio` und Ähnliches laufen nur im Terminal, nie als Auftrag. Regel in `cliAdapter/specs.md` §4 |
| Fehlgeschlagen | schreibt einen Fehler-Eintrag in den Logger und erscheint damit in F4 |

## 4. Geräte

| Punkt | Regel |
|---|---|
| Anlegen | F5: Name, `nutzer@adresse`, Port, Pfad zu `tb` (Standard `tb`). Mehr wird nicht gespeichert, nie ein Schlüssel oder Passwort |
| Vorschläge | Darunter stehen Server, die `ssh` schon kennt: Namen aus `~/.ssh/config` und `/etc/ssh/ssh_config` samt `Include`, dann unverschlüsselte aus `known_hosts`. Enter übernimmt, `e` übernimmt mit Änderungen. Vorher wird nicht verbunden. Gespeichert wird nur der Name (`c0`); Nutzer, Adresse, Port und Schlüssel kommen bei jedem Aufruf aus der SSH-Konfiguration. Muster (`*`), `User git` und schon Eingetragenes fehlen |
| Port 22 | wird nicht übergeben, damit der Port aus der SSH-Konfiguration gilt |
| Prüfung | Name: Kleinbuchstaben, Ziffern, `-`, `_`. Keine Angabe darf mit `-` beginnen; Leer- und Steuerzeichen sind verboten |
| Bearbeiten | `n` neu, `e` ändern, `d` löschen (nur den Eintrag, nichts auf dem Gerät) |
| Verbinden | Enter öffnet die CLI des Geräts. Esc auf dessen Startbild beendet sie, dann ist die eigene CLI wieder da (`l` entfiel: Auf dem Startbild suchen Buchstaben). F6 geht zurück ins eigene Menü, die Verbindung bleibt; auch sie zählt als die eine Anwendung aus §2. `tb @name` aus der Shell hat kein Menü dahinter, dort geht F6 ans Gerät |
| Terminal | `tb @name befehl` bekommt eines, wenn man selbst in einem sitzt. In Skripten bleibt die Ausgabe unverändert |
| Zustand | F5 fragt alle Geräte gleichzeitig mit `tb status --json`, höchstens 10 s, ohne die Liste zu blockieren. Dabei fragt SSH nie nach einem Passwort |
| Verbindung | das `ssh` des Systems als Argument-Liste. Host-Schlüssel-Prüfung bleibt an |
| Befehl | jedes Argument einzeln maskiert. Gegenseite Windows: nur `tb @name`, Einzelbefehle werden abgelehnt |
| Fehler | in Klartext: kein `ssh` installiert, nicht erreichbar, Schlüssel abgelehnt, `tb` dort nicht gefunden, ToolBox dort zu alt |

### Browser eines Geräts (F7, Alt+7)

localUI des Geräts erscheint im Browser dieses Rechners, durch einen SSH-Tunnel. Die eigene localUI läuft weiter.

| Wo gedrückt | Ergebnis |
|---|---|
| CLI des Geräts, geöffnet mit F5 oder `tb @c0` | der Browser öffnet sich, die CLI bleibt offen. Die letzte Zeile sagt kurz, was geschieht |
| F5, Gerät markiert | dasselbe, ohne dessen CLI zu öffnen |
| CLI auf einem Rechner ohne Desktop, auf den man mit `ssh c0` kam | zeigt den fertigen Befehl für den eigenen PC; er nennt dort den Link. **CRITICAL SECURITY FAILURE**, falls man dem Gerät nicht traut: Hier fehlt der Schutz vor dem Gerät (unten), weil nur `ssh` dazwischen ist |

| Punkt | Regel |
|---|---|
| Wer löst aus | Nur die eigene CLI liest die Taste. Was das Gerät schickt, kann hier nie einen Browser öffnen |
| Verbindung | **ein** zusätzliches `ssh`: Es trägt den Tunnel und startet dort `tb local-ui --tunnel` (localUI/specs.md §6a). Nur `127.0.0.1` auf beiden Seiten. Host-Schlüssel-Prüfung bleibt an |
| Anmeldung bei SSH | Schlüssel, der nichts fragt. Mit Passwort: Meldung |
| Adresse | `http://<gerät>.localhost:<port>`, ab Port 8468. Namen, die nicht in eine Adresse passen (`nas_1`), bekommen einen Zusatz, damit keine zwei Geräte sich Cookies teilen |
| Schutz vor dem Gerät | localUI hier traut jedem Port von `localhost`. Deshalb nimmt die CLI die Verbindung des Browsers selbst an (`127.0.0.1` und `::1`) und lässt nur den eigenen Namen des Geräts durch, alles andere bekommt 421. Ein gekapertes Gerät kann seine Seite so nicht nach `localhost` umleiten. Dahinter liegt keine Adresse, der hier jemand traut: ein Socket in einem Ordner mit Rechten 0700, unter Windows `127.x.y.z` |
| Noch einmal F7 | derselbe Tunnel, neuer Schlüssel. Antwortet er nicht mehr, entsteht ein neuer. Während es noch öffnet, zählt F7 nicht |
| 3× Strg+C | gehört der CLI des Geräts: Es beendet dort die hängende Anwendung. **6×** innerhalb von 2 s beendet die Verbindung |
| Konto | §6a: gleiches Konto oder dort freigegeben |
| Offen | oben steht `⇄ c0` |
| Ende | mit der CLI, auch wenn sie abstürzt: Dann schließt sich die Verbindung, und localUI dort endet. Strg+C beendet den Tunnel nicht. Wird das Gerät in F5 geändert oder gelöscht, endet er auch |
| Fehler | in Klartext: kein Schlüssel, ToolBox dort zu alt, anderes Konto, `AllowTcpForwarding` aus, kein Desktop hier |
| Grenzen | Das Gerät braucht diese Version. Windows ohne `pywinpty`: F7 nur in F5. Safari kennt `*.localhost` erst in neuen Versionen (nicht geprüft). Wird die CLI hart beendet, bleibt ein leerer Ordner `tb-f7-…` im Temp-Verzeichnis |

## 5. Tray (nur Desktop)

| Punkt | Regel |
|---|---|
| Start | die CLI startet das Tray, wenn ein Desktop da ist, `pystray` installiert ist, noch keines läuft und der Autostart des Trays nicht abgeschaltet wurde. Nie über SSH, nie im Profil Server |
| Neu im Menü | „Terminal öffnen“, „Aufträge“ mit Zustand |
| Meldung | wenn ein Auftrag nach mehr als 10 s endet |
| „Workers Network“ | öffnet ein sichtbares Terminal (B10) |
| Grenze | gilt für das Tray der ToolBox, nicht für das der Tauri-App |

## 6. Rechte

`user …` und alle Löschbefehle verlangen eine Admin-Anmeldung (Level -1) und die abgetippte Befehlszeile, im Hintergrund wie
mit F6. Es gilt dieselbe Prüfung wie in localUI; sie liegt künftig im Adapter und gilt auch für Aktionen der Werkzeuge. Direkt eingegebene Befehle (`tb user …`) ändern sich nicht.

**`CRITICAL SECURITY FAILURE`, falls man das als Zugriffsschutz versteht:** Derselbe Betriebssystem-Nutzer kann die Daten der
ToolBox auch direkt ändern. Der echte Schutz ist die Anmeldung am System und der SSH-Schlüssel.

## 7. Dateien

| Datei | Inhalt |
|---|---|
| `localCLI/menu.py` | Bildschirm, Startseite, F2 bis F5 |
| `localCLI/pages.py` | zeigt die Seite irgendeines Werkzeugs; kennt keines beim Namen |
| `localCLI/foreground.py` | reicht das Terminal an einen Befehl durch und holt es zurück |
| `localCLI/output.py` | fängt stdout und stderr des Prozesses für den Log-Bereich auf |
| `cliAdapter/` | Vertrag, Prüfungen und die Werkzeuge `manifest`, `data`, `logs` |
| `localCLI/jobs.py` | Aufträge: starten, lesen, stoppen, aufräumen |
| `localCLI/devices.py` | Geräte und SSH |
| `localCLI/tunnels.py` | F7: Tunnel zu den Geräten, der fertige Befehl für den eigenen PC |
| `localCLI/ssh_names.py` | Vorschläge aus der SSH-Konfiguration |
| `localCLI/status.py` | die eine Übersicht, für `tb status`, Kopfzeile und Geräte |
| `localCLI/login.py` | Anmeldung aus `local_cli.py`. Druckt keine Antwort und keinen Token mehr (S1). „Gast“ heißt dann „Lokaler Admin dieses Rechners“ (S2) |
| `localCLI/setup.py` | die drei Fragen beim ersten Start, einheitlich deutsch |
| `utils/system/profile.py` | Logik aus `first_run.py`: Profil lesen und setzen, Konto-Zustand |
| `utils/clis/service_manager.py` | keine Debug-Ausgabe (B9); Ausgabe eines Dienstes in eine Datei, bei Fehlstart stehen die letzten Zeilen in der Meldung (B8) |

**Gelöscht:** `utils/clis/first_run.py`, `utils/clis/local_cli.py`, `utils/clis/user_dashboard.py`, in `__main__.py`
`CATEGORIES`, `run_interactive_help`, `status_helper`, beide `_run_*_overview`, die zweite Befehlsliste.

**Der Startblock** (Name, ID, PID …) erscheint nur noch mit `--debug` (B7). `tb db` ohne Terminal endet mit einer Meldung
statt eines Tracebacks (B6).

## 8. Funde aus dem echten System, die der Umbau berücksichtigt

| Nr. | Fund | Umgang |
|---|---|---|
| B11 | Autostart steht an zwei Stellen: `autostart.services` im Manifest (Profil Server: `daemon`, `workers`, `db`) und die Dienst-Konfiguration. `tb --sm` und der Daemon lesen nur die zweite, die leer ist. Auf einem frischen Server startet also nichts | F2 zeigt die Abweichung und bietet mit `m` an, die Liste des Manifests zu übernehmen. Von selbst startet nichts neu |
| B12 | `db` ist als Dienst eingetragen, ist aber ein Frage-Antwort-Programm. „started“ wird gemeldet, kurz darauf ist er weg | fällt aus der Dienst-Liste und aus dem Server-Profil; die Daten zeigt `tb data` |
| B13 | „Gestartet“ wird schon nach 0,5 s gemeldet | F2 prüft alle 2 s weiter und nennt einen Dienst, der sich beendet hat, mit seinen letzten Zeilen |
| B14 | Der Absturz eines Befehls steht in keinem Log | §3, „Fehlgeschlagen“ |
| B15 | „Feature an/aus“ steht an zwei Stellen. Gemessen: Es entscheidet nur der Feature-Loader (`features/<name>/feature.yaml` im Paket, dazu `TB_ENABLED_FEATURES`). `tb manifest set features.isaa.enabled …` meldet Erfolg und bewirkt nichts; das Manifest nennt isaa ohne Eintrag „aus“, obwohl es läuft. Der Zustand gilt für die ganze Installation, nicht je `TB_HOME` | **Eine Quelle: der Feature-Loader.** localCLI, localUI und die Seite „Features“ lesen nur ihn. Geschaltet wird nur über `manifest enable` / `disable`, das beide Stellen schreibt. Ein abweichender Manifest-Eintrag wird als wirkungslos angezeigt |
| B16 | Heißt eine Mod-Funktion wie ein Befehl, startet `tb -c Probe login` den Befehl `tb login`. Die Fehlermeldung wiederholt dabei das eingegebene Passwort | Nach `-c` wird kein Befehl mehr gesucht. Geheime Eingaben werden zusätzlich in der Ausgabe eines Auftrags verdeckt |
| B17 | Auf Linux und macOS beendet eine Pfeiltaste das Auswahlmenü (`cli_input.read_key`), statt den nächsten Punkt zu wählen. Betrifft Anmeldung, `-init config`, `registry` und `p2p` | wird in `cli_input` behoben, also für alle |

## 9. Was mit dem alten Dashboard wegfällt

| Alt | Ersatz |
|---|---|
| Module, Funktionen, Abläufe, Suche, Dienste, Anmelden, Status | neue CLI |
| Manifest ansehen, prüfen, anwenden | `tb manifest …` |
| Umgebungsvariablen | `tb -init config` |
| Module neu laden, Zwischenspeicher leeren, Speicherbedarf | entfällt ersatzlos: wirkte nur auf den Prozess des Dashboards selbst |

## 10. Abnahme

| Nr. | Prüfung |
|---|---|
| A1 | Jeder Befehl aus `RUNNER_KEYS` hat einen Runner und ist in der CLI zu finden; im Code steht keine zweite Liste |
| A2 | Profil Server: `tb` öffnet die CLI im echten Terminal, erstes Bild in höchstens 2 s |
| A3 | Während ein Auftrag läuft und viel ausgibt, reagiert die Suche unter 100 ms |
| A4 | CLI hart beendet: Der Auftrag läuft zu Ende, eine neue CLI zeigt Ausgabe und Exit-Code |
| A5 | Stoppen beendet Kindprozesse mit; eine fremde Prozessnummer wird nie beendet |
| A6 | Geheime Werte stehen in keiner Datei und nicht in der Anzeige |
| A7 | `tb status --json` ist eine gültige JSON-Zeile mit Exit-Code 0 |
| A8 | `tb @gerät` und `tb @gerät status` gegen einen echten `sshd`; Argumente mit `;`, `$()`, Leer- und Anführungszeichen kommen unverändert an |
| A9 | Gerätename oder Adresse mit `-` am Anfang werden abgelehnt |
| A10 | `user` und Löschbefehle ohne Admin oder ohne Bestätigung werden abgelehnt, auch mit F6 |
| A11 | Anmeldung gibt keinen Token aus |
| A12 | Über SSH und im Profil Server startet kein Tray; Menü und Meldung des Trays sind ohne Desktop am Modell geprüft |
| A13 | Fehlstart eines Dienstes nennt den Grund |
| A14 | `! Gedanke` landet in derselben Datei wie aus localUI; ohne Vault-Ordner geht nichts verloren |
| A15 | Alle Funktionen sind auch ohne F-Tasten erreichbar; bei 80 × 24 ist jede Taste sichtbar |
| A16 | isaa aus: der Name erscheint auf keiner Seite |
| A17 | Abnahme des Adapters: D1 bis D11 in `cliAdapter/specs.md` |
| A18 | localUI, Tauri-Einrichtung und Geräte-Anmeldung arbeiten nach dem Umzug von `first_run.py` wie vorher |
| A19 | F2: `m`, `n`, `a` und Start/Stopp wirken im echten Terminal auf die Dienst-Konfiguration |
| A20 | F5: `n`, `e` und `d` legen an, ändern und löschen; eine abgelehnte Eingabe bleibt zum Verbessern stehen |
| A21 | Feature-Schalter: Anzeige und Wirkung stimmen überein, auch wenn das Manifest etwas anderes sagt (B15) |
| A22 | F7: Browser des Geräts über echtes `ssh`, aus dessen CLI und aus F5; F6 hinaus und hinein; Ende ohne Reste auf beiden Seiten; jede Fehlermeldung (`tests/test_localui/test_cli_tunnel.py`) |

## 11. Eingriffe in bestehende Tests

Bestehende Tests ändern sich nur hier: der Importpfad in fünf Dateien, die `first_run` nutzen, und
`localUI/tests/test_menu.py` sowie `test_menu_more.py`, wo ein Lauf bisher das Menü sperrte und das Ergebnis danach stand.
**Neu, in Sprint 4 gefunden:** `test_clis/test_cli_service_manager.py` erwartet an drei Stellen `db` als Dienst. Das widerspricht B12; die drei Zeilen ändern sich mit.

## 12. Nicht dabei

MCP-Tool · Tray der Tauri-App · Fernzugriff ohne SSH · Aufträge der CLI im CLI-Studio von localUI · weitere Werkzeuge aus `utils/clis` (Plan in `cliAdapter/specs.md` §8).
