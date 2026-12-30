# Specs — tray (Phase 4)

Stand: 2026-12-30 · **freigegeben** mit den Änderungen E13–E17 · Lesezeit: 7 Minuten.
Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md), [`P3_entscheidungen.md`](P3_entscheidungen.md) (E1–E17). Diese Datei ist die **Source of Truth**.

## 1. Zielsatz

> **Es gibt genau ein Tray für alles, auch für die Tauri-App. Ein Tray je Nutzer, auf Windows, macOS und Linux. Es zeigt alle TB-Prozesse, startet und stoppt sie, öffnet App oder Terminal, und „Beenden“ räumt alles ab. Ohne Desktop kann `tb tray` dasselbe.**

## 2. Menü

```
ToolBox · 3 Prozesse laufen
──────────────
ToolBox öffnen
App ▸                     App-Modus · HUD-Modus · App schließen
Terminal öffnen
Prozesse ▸                ● workers ▸  Neu starten · Stoppen · Log
                          ○ mcp     ▸  Starten
Aufträge (1 läuft) ▸      ● build all ▸  Stoppen
──────────────
Beenden
```

| Eintrag | Verhalten |
|---|---|
| ToolBox öffnen | Tauri-App installiert: öffnet sie, darin localUI. Sonst localUI im Browser; läuft sie nicht, wird sie gestartet |
| App | nur wenn die Tauri-App installiert ist. Steht sie: „App starten“. Läuft sie: App-Modus, HUD-Modus, App schließen (§7) |
| Terminal öffnen | `tb` in einem eigenen Terminalfenster |
| Icon | das Favicon der ToolBox (`localUI/static/favicon.ico`), dieselbe Datei wie im Browser, keine Kopie |
| Prozesse | die laufenden und die mit Autostart, höchstens 15. „Log“ öffnet das Protokoll im Terminal |
| Aufträge | die letzten fünf, wie in localCLI. Endet einer nach mehr als 10 s, kommt eine Meldung |
| Meldungen | zeigt das System selbst an, auf jedem Desktop: Auftrag zu Ende, Klick fehlgeschlagen. `app.notifications` im Manifest (`on`/`off`, vorgegeben `on`) schaltet sie aus, ohne Neustart; dann stehen sie nur in `.info/tray.log`. Meldungen der Web-Oberfläche (`tbjs`) betrifft das nicht |
| Beenden | §4. Läuft ein Auftrag, wird der Eintrag zum Untermenü mit **einer** Zeile: „1 Auftrag läuft: trotzdem beenden“. Das geht auf jedem System ohne eigenes Fenster |
| Aktuell | Das Tray prüft alle 2 s und schickt das Menü nur dann neu, wenn sich etwas geändert hat. Nach einem Klick sofort |
| Öffnen | mit links und mit rechts. Das Menü steht, bevor die Leiste das Icon kennt: GNOME liest ein leeres nie wieder |
| Offenes Menü | Ändert sich dabei etwas, trifft ein Klick trotzdem den Eintrag, der dasteht, oder nichts |
| Sprache | `app.language`, jeder Text mit `T(…)` und englischer Zeile |

„Workers Network“ entfällt als eigener Eintrag. `workers live` steht dafür im Untermenü von `workers`.

## 3. Start: immer nur eines

| Auslöser | Verhalten |
|---|---|
| CLI (`tb`), localUI, Daemon, `tb -init web`, Tauri-App (über ihren Sidecar) | rufen `tray.ensure()` auf. Es startet das Tray als eigenen Prozess oder tut nichts |
| Anmeldung am Rechner | Autostart-Eintrag des Nutzers ruft `tb --sm` auf, das startet den Dienst `tray` und alle anderen mit Autostart |
| `tb tray start` | wie oben, meldet aber den Grund, wenn es nicht geht |

| Regel | Umsetzung |
|---|---|
| Nur eines je Nutzer und `TB_HOME` | Dateisperre `.info/tray.lock`. Sie fällt beim Absturz von selbst weg. Ein zweiter Start endet mit Exit-Code 0 |
| Manifest | neuer Abschnitt `tray: {enabled: true}`. Bei `false` startet nirgends ein Icon, ein laufendes schließt sich in höchstens 10 s. `tb tray status` und das Stoppen gehen weiter |
| Kein Icon | über SSH, im Profil Server, ohne Desktop, ohne Tray-Leiste. `tb tray start` nennt den Grund |
| Datenordner gelöscht | das Icon schließt sich von selbst |
| Eigener Prozess, Icon im **Hauptthread** | auf jedem System, nie mehr als Thread im Daemon. macOS verlangt es, Windows braucht Fenster und Nachrichtenschleife im selben Thread |

**Autostart-Eintrag, je Nutzer und ohne Admin-Rechte:** Windows `HKCU\…\Run`, macOS `~/Library/LaunchAgents`, Linux `~/.config/autostart/*.desktop`.
Windows: Der Eintrag startet `.info/login.py` ohne Konsolenfenster, denn die Zeile darf nur 260 Zeichen lang sein und kennt kein `TB_HOME`.
Der Installer schlägt ihn auf Desktops vor, **vorausgewählt an**. Danach schaltet `tb tray autostart on|off`. Bestandsnutzer bekommen nichts ungefragt.
**Update** beendet ein laufendes Icon und startet danach das neue. **Deinstallieren** nimmt den Eintrag weg und beendet alles.

## 4. „Beenden“

| Schritt | Was |
|---|---|
| 1 | Aufträge, `workers`, Daemon und Tauri-App gleichzeitig um das Ende bitten |
| 2 | übrige Dienste und localUI |
| 3 | nach 10 s je Schritt hart beenden, samt den Kindprozessen, die dazugehören. Was schon zu Ende ist, hält niemanden auf; das Ganze dauert sonst rund 3 s |
| 4 | noch einmal suchen. Ist nichts übrig, schließt sich das Tray. Sonst bleibt es offen und nennt, was noch läuft |

| Punkt | Regel |
|---|---|
| Bleibt offen | eine CLI oder ein Befehl in einem Terminal des Nutzers. Beides wird angezeigt |
| **Nur, was dazugehört** | Was ein Prozess bloß gestartet hat, läuft weiter: Dienste, Aufträge, App, Icon, Terminal und der Browser des Nutzers. Gilt auch, wenn nur localUI gestoppt wird |
| `tb.exe`, `python.exe` eines venv | starten unter Windows nur das echte Python. Sie zählen als derselbe Prozess |
| Autostart | bleibt eingeschaltet. Bei der nächsten Anmeldung ist alles wieder da |
| Andere `TB_HOME`, Docker | werden nie angefasst |
| **Nie ein fremder Prozess** | Vor jedem Stopp: Ist der Prozess **jünger** als seine PID-Datei (Toleranz 2 s), wurde die Nummer neu vergeben. Dann wird die Datei gelöscht und nichts beendet. Das Format der PID-Dateien bleibt gleich |
| Klick kommt über localUI | localUI wird selbst beendet. Darum räumt ein eigener, losgelöster Prozess auf |
| Wo | im `ServiceManager`, damit `tb services stop` und F2 es auch bekommen |

## 5. `tb tray` für Server und Terminal

Werkzeug `cliAdapter/tools/tray.py`, Stufe 3. Damit steht es in `tb help`, in localCLI (Suche und F8) und in localUI.

| Aufruf | Verhalten |
|---|---|
| `tb tray` | Desktop: startet das Icon. Sonst öffnet es im Terminal die Seite, ohne Terminal wie `status` |
| `tb tray status [--json]` | **alle Dienste** des ServiceManagers, auch die stehenden, dazu alles andere, was läuft: Name, Art, Zustand, PID, seit wann. Ob das Icon läuft und warum nicht. Fertige Aufträge stehen nur in F3. `--json` gibt die Liste, aus der das Menü entsteht |
| `tb tray start` · `stop` | nur das Icon. `stop` stoppt keine Prozesse |
| `tb tray proc start\|stop\|restart\|log <name>` | ein Prozess, auch jeder Dienst aus der Liste. `log` zeigt, was ein Dienst schreibt; einen solchen Befehl gab es nicht |
| `tb tray quit [--yes]` | wie „Beenden“. Fragt nach, wenn ein Auftrag läuft oder das Profil Server ist; ohne Terminal nur mit `--yes` |
| `tb tray menu --json` · `do <id>` | das Menü aus §2 und ein Klick darauf. So arbeitet auch das Icon selbst (§6) |
| `tb tray autostart on\|off` | Dienst `tray` und Eintrag aus §3 |

| Taste auf der Seite | Aktion |
|---|---|
| `s` | starten oder stoppen |
| `r` | neu starten |
| `l` | Log |
| `q` | alles beenden. Admin und abgetipptes `beenden`; die CLI selbst bleibt offen |

Exit-Codes: 0 erledigt, 1 ging nicht (Grund auf stderr), 2 falscher Aufruf. F2 „Dienste“ bleibt unverändert.

## 6. Aufbau

| Datei in `tb_core/tray/` | Inhalt |
|---|---|
| `__init__.py` | `ensure()`, `status()` |
| `processes.py` | `find() -> [Proc]`, `start`, `stop`, `restart`, `quit_all()`. Quellen: P1 §4 |
| `menu.py` | `build(state) -> [Entry]`, `run(action)`. Reine Daten, keine Icon-Bibliothek |
| `icon.py` | die dünne Hülle: Sperre, Schleife im Hauptthread, Auswahl des Systems |
| `icon_pystray.py` | Windows, macOS |
| `icon_dbus.py` | Linux: StatusNotifierItem und dbusmenu mit `dbus-fast` |
| `autostart.py` | Eintrag je System |
| `terminal.py` | `tb …` in einem eigenen Terminalfenster |
| `desktop_app.py` | wo `tb gui install` die App ablegt; `utils/clis/tauri_cli.py` fragt hier nach |
| `api.py` | `/tray/*` |
| `tests/` | |

```python
@dataclass(frozen=True)
class Proc:
    id: str                 # "service:workers", "job:<id>", "localui", "daemon:main", "app", "cli:<name>"
    label: str
    kind: str               # service | job | localui | daemon | app | cli
    state: str              # running | stopped | error
    pid: int | None = None
    since: float | None = None
    can_stop: bool = True   # False: cli

@dataclass(frozen=True)
class Entry:
    id: str                 # action: "open", "app:mode_hud", "terminal", "proc:service:workers:stop", "quit", "quit:force"
    label: str              # "" = separator
    state: str = ""
    enabled: bool = True
    children: tuple["Entry", ...] = ()
```

**Verbrauch (E17).** Das Icon läuft den ganzen Tag, darum ist sein Prozess nur eine Hülle:

| Punkt | Regel |
|---|---|
| Was im Prozess geladen ist | nur Icon-Bibliothek, `psutil` und die Hülle. Nicht `toolboxv2` selbst: das kostet allein 44 MB |
| Menü bauen, Klick ausführen | je ein kurzer eigener Prozess (`tb tray menu --json`, `tb tray do <id>`), der danach weg ist |
| Prüfung alle 2 s | nur Änderungszeit der Zustandsdateien und ob die bekannten Nummern leben. Keine Suche über alle Prozesse |
| Ohne Änderung | kein Kindprozess, kein Netz, kein Schreiben |
| Grenze Speicher | so wenig wie möglich, höchstens **150 MB**, und es wächst nicht mit der Zeit. Vorher galten 35 MB, die Grenze hast du am Ende von Phase 9 gelockert. Unter Linux prüft der Test weiter 35 MB |
| Grenze CPU im Leerlauf | höchstens **0,3 %** eines Kerns. Entwurf gemessen: 0,025 % |
| Windows, macOS | gleiche Bauart. In Wine lässt sich Speicher nicht messen, darum in Phase 9 auf echten Geräten gemessen ([`P9_bericht.md`](P9_bericht.md)) |
| Verpackte App | die ausgelieferte App enthält keinen Sidecar `tb-worker` mehr, sie startet das installierte `tb`. Dann gilt dieselbe Grenze. Nur ein alter, mit `tb gui build-worker` gepackter Worker lädt ganz `toolboxv2` (rund 55 MB) |

Fehler: `ProcessError` (geht nicht, mit Grund) und `NoDesktop` (kein Icon möglich, mit Grund). Beide stehen im Log, nichts wird verschluckt.

**Abhängigkeiten:** neues Extra `tray`: `Pillow`, dazu `pystray` (Windows, macOS) oder `dbus-fast` (Linux). Der Installer nimmt es auf Desktops mit. Fehlt es, nennt `tb tray start` den Befehl zum Nachinstallieren. Server bleiben schlank.

## 7. Tray und Tauri-App

Das Rust-Tray wird entfernt (E13). Die App hat dann kein eigenes Icon und kein eigenes Menü mehr.

| Richtung | Weg |
|---|---|
| App meldet sich an | `GET /tray/events` an der localUI mit den Kopfzeilen `X-ToolBox-App: <Version>` und `X-ToolBox-Exe: <Pfad>`. dazu `X-ToolBox-Pid`. Kopfzeilen statt Adresse, damit keine Webseite einen Programmpfad unterschieben kann. Solange die Verbindung steht, gilt die App als „läuft“ |
| Tray an App | Ereignis `{"type": "app", "do": "show" \| "mode_app" \| "mode_hud" \| "quit"}`, dazu wie heute `open_url` |
| App starten | gestartet wird der Pfad, unter dem sich die App zuletzt gemeldet hat, sonst der von `tb gui install`. So wird auch eine App gefunden, die über ihren eigenen Installer kam |
| App startet zuerst | Ihr Sidecar ruft `tray.ensure()` auf. Verpackt gibt es kein `python -m`, darum startet er sich selbst mit `tb-worker --tray`. Klicks, Terminal und Autostart laufen über das installierte `tb` (`<TB_HOME>/bin`, sonst `PATH`). Fehlt es, nennt das Tray den Grund |
| App ohne ToolBox | Vor der Installation gibt es kein Tray, nur das Fenster des Installers |
| Hauptfenster geschlossen | Die App läuft weiter, das Tray holt sie zurück. Gibt es kein Icon, beendet sie sich mit dem Fenster, sonst liefe sie unsichtbar weiter |

| Route | Zweck |
|---|---|
| `GET /tray/menu` | das Menü aus §2 als JSON |
| `POST /tray/command` `{"command": "menu", "args": {"id": …}}` | führt einen Eintrag aus |
| `/tray/state` | wie heute, dazu `app: {installed, running, version}` und `icon`: gibt es ein Icon, oder kommt noch eines |
| `POST /api/local/tray` | Schalter der Einstellungen: `{"enabled": …}` und `{"notifications": …}` (Manifest), `{"autostart": …}` |

Alle schreibenden Routen gelten nur für diesen Rechner, neu auch `/tray/status` und `/tray/notify`, ebenso die Anmeldung der App. Eine Webseite im Browser dieses Rechners wird abgewiesen.
Antwortet die App auf „App schließen“ 10 s lang nicht, gilt §4 Schritt 3.

## 8. Umstellen (Phase 8)

| Stelle | Änderung |
|---|---|
| `utils/extras/fallback_tray.py`, `tray_icon.png` | **gelöscht** |
| `localUI/tray_api.py` | Tray-Teil nach `tray/api.py`, Einhängen von Apps nach `localUI/mounts.py`; Datei **gelöscht** |
| `localUI/desktop.py` | `start_worker`, `stop_worker` nutzen `processes.py`; neu `--tray` und `tray.ensure()` |
| `src-tauri/src/lib.rs` | `setup_system_tray` und `update_tray_status` entfallen. `subscribe_tray_events` bleibt, meldet sich als `tauri` an und versteht `app`. Feature `tray-icon` in `Cargo.toml` entfällt |
| `tbjs` `SystemTray` | entfällt, ruft nur `update_tray_status` auf |
| `localCLI/menu.py`, `__main__.py`, `init_onboarding.py`, `daemon_util.py` | `tray.ensure()`; der Tray-Thread im Daemon entfällt |
| `__main__.py` | alter Runner `tray` entfällt, das Werkzeug ersetzt ihn |
| `tb_manifest/schema.py` | Abschnitt `tray` |
| `installer.sh`, `installer.ps1`, Fenster-Installer, Einrichtung im Browser | Auswahl „Nach der Anmeldung starten“, vorausgewählt, nur auf Desktops und nie im Profil Server. Eine genaue Modulliste ohne Tray in der Konfigurationsdatei bleibt, wie sie ist |
| localUI, Einstellungen | Schalter für `tray.enabled`, `app.notifications` und Autostart |
| `localCLI/specs.md` §5 | verweist hierher |
| Importregel | `utils.extras.fallback_tray` fällt aus `CORE_DEBT`, nichts kommt dazu |
| Bestehende Tests | Importpfad; die erfundene Antwort (F2) wird durch die echte ersetzt. In `gui_tray/test_rust_tray_source.py` entfallen die fünf Prüfungen des Rust-Menüs, das Verhalten beim Schließen bleibt geprüft. `test_cli_more.py::NoticeTest` greift in den alten Thread und wird durch die echte Meldung ersetzt (`tray/tests/test_menu.py`) |
| Alte App-Version | hat noch ihr eigenes Icon, bis sie sich aktualisiert. So lange sind zwei möglich |

## 9. Abnahme

| Nr. | Prüfung | Wo |
|---|---|---|
| A1 | Icon und Menü erscheinen, Klick auf „Stoppen“ beendet einen echten Dienst, das Menü zeigt es in höchstens 4 s | Linux: `xfce4-panel` unter Xvfb, KDE und GNOME von Hand · Windows, macOS: Runner (`test_live`), Windows auch Wine |
| A2 | „Beenden“ mit Daemon, `workers`, localUI und Auftrag: danach lebt kein TB-Prozess dieses `TB_HOME`, die offene CLI lebt | alle |
| A3 | Fremder Prozess mit wiederverwendeter Nummer überlebt „Beenden“ **und** `tb services stop` | alle |
| A4 | 10 gleichzeitige `ensure()` ergeben genau ein Tray; nach `kill -9` startet wieder eines | alle |
| A5 | `tray.enabled: false`: CLI, localUI und `tb --sm` starten kein Icon, ein laufendes schließt sich | alle |
| A6 | SSH, Profil Server, kein Desktop: kein Icon, `tb tray status` nennt den Grund | Linux |
| A7 | Laufender Auftrag: „Beenden“ allein stoppt nichts, erst die Bestätigung | alle |
| A8 | `tb tray status --json` ist eine gültige JSON-Zeile; `quit` ohne Terminal und ohne `--yes` ändert nichts | alle |
| A9 | Seite in localCLI: `s`, `r`, `l`, `q` wirken im echten Terminal; `q` ohne Admin wird abgelehnt | Linux |
| A10 | Autostart an und aus: Eintrag entsteht und verschwindet, fremde Einträge bleiben | alle |
| A11 | App meldet sich an: „App“ zeigt die Modi, ein Klick kommt als Ereignis bei ihr an, „Beenden“ schließt sie. Nicht laufend: „App starten“ startet sie. Danach gibt es weiter genau ein Icon | Linux: Schein-App, dazu die echte App (`test_real_app`); Windows, macOS: Runner |
| A12 | `/tray/status`, `/tray/notify`, `/tray/command` lehnen andere Rechner ab | Linux |
| A13 | Ein Prozess, der sich nicht beenden lässt, wird genannt, und das Tray bleibt offen | Linux |
| A14 | Jeder Text deutsch und englisch | Wächter |
| A15 | Das Icon ist das Favicon | Linux |
| A16 | Das Icon-Fenster gehört dem Hauptthread; der Prozess ist weder CLI noch Daemon | Wine, Windows; macOS: ohne Hauptthread kein Icon |
| A18 | Eine Meldung erscheint wirklich auf dem Bildschirm; ausgeschaltet erscheint keine | Linux: D-Bus; Windows, macOS: Runner |
| A17 | Leerlauf: höchstens 150 MB (Linux 35 MB) ohne Wachstum, höchstens 0,3 % CPU, kein Kindprozess | alle |

Jede Prüfung bekommt eine Gegenprobe. Bereich `tb --test desktop`; Wine und Panel laufen als Stufe `online` und werden mit Grund übersprungen, wenn die Programme fehlen. Windows und macOS prüft `.github/workflows/tray.yml` bei jeder Änderung am Tray, dort auch Installieren, Aktualisieren und Deinstallieren mit dem echten Installer.

## 10. Nicht dabei

Terminal im App-Fenster · Autostart als Systemdienst auf Servern · Zusammenlegen der zwei Autostart-Listen (B11) · Prozesse auf anderen Rechnern (dafür `tb @gerät tray`).
