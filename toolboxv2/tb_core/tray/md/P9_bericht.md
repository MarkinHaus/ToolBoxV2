# tray — Phase 9 (Validieren): Bericht

Stand: 2026-12-30 · nach [`specs.md`](specs.md) §9 · Lesezeit: 5 Minuten

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · **▶ 9 Validieren**

**Ergebnis:** Windows, macOS und Linux sind geprüft und grün. Phase 9 ist fertig, es fehlt nur deine Freigabe.

## 1. Wo geprüft

| System | Womit | Ergebnis |
|---|---|---|
| Windows (Server 2025, echt) | Icon, Menü, Klicks, Beenden, Start nach der Anmeldung | grün |
| | echte Tauri-App: HUD, Fenster, Schließen, Starten, Beenden | grün |
| | echter Installer: installieren, aktualisieren, deinstallieren | grün, nichts bleibt übrig |
| macOS (echt) | dasselbe | grün |
| KDE Plasma 5 | echte Leiste: Klick links und rechts, Beenden | grün, von Hand |
| GNOME 46 | mit Erweiterung: Menü und Stoppen. Ohne: `tb tray start` nennt den Grund | grün, von Hand |
| Xfce | echte Anmeldesitzung startet Icon und Dienst; Leiste mit Maus | grün |
| Wine | Icon mit Maus und Tasten | grün |

Windows und macOS prüft ab jetzt `.github/workflows/tray.yml` bei jeder Änderung am Tray, außer auf `master`.

## 2. Gefundene Fehler, alle behoben

| Fehler | Folge | Gefunden durch |
|---|---|---|
| localUI stoppen beendete **alles, was localUI je gestartet hatte** | Icon, Dienste und der Browser mit allen Tabs gingen mit zu | Code gelesen, dann Test |
| Icon meldete sich an, bevor das Menü gefüllt war | GNOME öffnete das Menü nie | echtes GNOME |
| Linksklick wurde verschluckt | unter KDE ging nur der Rechtsklick | echtes KDE |
| Windows: `tb tray menu` hielt den eigenen Starter für ein offenes Terminal | Das Menü wurde endlos neu gebaut | echtes Windows |
| Ein offenes Menü bekam neue Nummern | Ein Klick konnte den falschen Eintrag treffen | Code gelesen |
| Windows: Zeile im Autostart zu lang, mit Konsolenfenster | Start nach der Anmeldung unzuverlässig | Code gelesen |
| Linux: Sonderzeichen im Pfad des Autostarts | Start nach der Anmeldung ging nicht | Test |
| macOS: Icon wurde außerhalb des Hauptthreads geändert, dazu ein Python-Symbol im Dock | Absturz möglich | Code gelesen |
| Nach einem Klick dauerte es bis zu 2 s, bis das Menü stimmte (Linux) | wirkte träge | wackliger Test |
| `tb.exe` wurde nicht als `tb` erkannt | localUI fehlte in der Liste | Code gelesen |
| Update und Deinstallieren kannten das Icon nicht | altes Icon lief weiter, Eintrag blieb | Code gelesen |
| Datenordner wurde beim Löschen gleich wieder angelegt | Icon blieb nach dem Deinstallieren | großer Testlauf |
| `tb tray stop` war fertig, kurz bevor das Icon weg war | Direkt danach lebte es noch | großer Testlauf |
| Punkte in Auftragsnamen wurden ersetzt | „notes txt“ statt „notes.txt“ | Code gelesen |
| Seite und `tb tray status` zeigten fertige Aufträge, aber nicht alle Dienste | Dienste waren nicht zu finden, „starten“ ging bei Aufträgen nie | dein Bild |
| Hilfsprozesse von Python galten als Terminal, wenn der Ordner der Installation `toolboxv2` heißt | mehrmals „tb --multiprocessing-fork“ in der Liste | dein Bild |
| Auf beendete Prozesse wurde weiter gewartet; unter Windows 5 s je Dienst auf eine Bitte, die nicht ankommt | „Beenden“ dauerte mit localUI 14 s, jetzt 3 s (Linux). Meine frühere Erklärung, localUI schließe nicht von selbst, war falsch | gemessen |
| `tb tray quit` ohne Mensch am Terminal (Windows) | Absturz statt Hinweis auf `--yes` | echtes Windows |

**Im Installer, schon vorher da und behoben**, weil Start nach der Anmeldung und Deinstallieren sonst nicht gehen:

| Fehler | Folge |
|---|---|
| `installer.ps1`: `TbLanguage` ohne Vorgabe | Eine normale Installation ohne Konfigurationsdatei brach am Ende ab |
| `installer.ps1`: beim Deinstallieren war der Pfad zu `uv` leer | brach mittendrin ab |
| beide: Update ohne Wheel und Deinstallieren sahen in den falschen `uv`-Ordner | fanden die ToolBox nicht |

## 3. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| `tb --test desktop` | 95 von 95 grün, auf dem letzten Stand des Codes |
| Meldungen | Linux: kommen über D-Bus an · Windows Server 2025: Windows meldet zurück, dass die Meldung erscheint. macOS 26: laut Systemprotokoll als Banner zur Anzeige gegeben, das Zeichnen selbst ist nicht gesehen. macOS führt sie unter „Skripteditor“. Mit `app.notifications: off` kommt auf keinem der drei eine |
| Speicher im Leerlauf | Linux 18,0 MB · Windows 19,5 MB · macOS 34 bis 56 MB, je nach Lauf. Grenze: 150 MB (von dir gelockert, vorher 35 MB) |
| Speicher über die Zeit | Wächst nicht: gleich nach 16 Menüwechseln auf Windows (16,5 MB) und macOS (34,0 MB), unter Linux nach 30 (19 bis 21 MB, von Hand) |
| CPU im Leerlauf | Linux 0,025 % · Windows 0,052 bis 0,104 % · macOS 0,022 bis 0,058 %, je nach Lauf. Grenze: 0,3 % |
| Echte App unter Linux | 2 von 2 grün |
| Gegenproben zu den neuen Tests | Jede wurde rot, bis auf eine: Sie ist gleichwertig, eine zweite Bedingung fängt den Fall ab. Ohne Gegenprobe: der Test zum Wachsen des Speichers, er läuft nur auf Windows und macOS |
| Nachbarn, zusammen mit dem aktuellen `master` | Ein Test war nur bei uns rot (`test_cmd_init_creates_manifest`, beim Aufräumen seines Ordners), in Wiederholungen immer grün. Alle anderen roten sind es auf `master` auch. Gemessen vor dem letzten Abgleich mit `master` |

Die eingefrorenen Tray-Tests sind unverändert. Zwei davon laufen nicht überall:

| Test | Wo nicht | Warum |
|---|---|---|
| `test_without_a_desktop` | Windows, macOS | dort gibt es immer einen Desktop |
| `test_another_tb_home_goes_on` | Windows | der Test selbst benutzt `SIGKILL` |

Zwei Fehler auf macOS lagen an den Tests, nicht am Tray, und sind dort berichtigt:

| Test | Fehler |
|---|---|
| `test_a_day` | Suchte „Prozesse“ und traf die graue Kopfzeile „ToolBox · 0 Prozesse laufen“ |
| `test_the_start_after_the_login` | Schrieb in den echten Benutzerordner statt in seinen eigenen |

## 4. Offen

| Punkt | Stand |
|---|---|
| `tb services start daemon` | Der Daemon beendet sich ohne Terminal sofort, auf `master` genauso. Darum hier nur gemeldet |
| `POST /tray/notify`, `TrayClient.notify()` | Niemand zeigt das an: Das Icon liest es nicht, die App übergeht es. Es ruft auch niemand auf |
| `mcp`, `p2p`, `llm-gateway` | Enden als Dienst sofort: `mcp` und `p2p` brauchen jemanden am anderen Ende, `llm-gateway` einen Unterbefehl. Das Tray meldet, was sie zuletzt geschrieben haben |
