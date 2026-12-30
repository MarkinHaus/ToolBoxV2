# Specs — tray (Phase 4)

Stand: 2026-12-30 · **Entwurf, wartet auf Freigabe** · Lesezeit: 6 Minuten.
Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md), [`P3_entscheidungen.md`](P3_entscheidungen.md) (E1–E12). Diese Datei ist die **Source of Truth**. **[V]** = mein Vorschlag, gilt erst mit deiner Freigabe.

## 1. Zielsatz

> **Ein Tray je Nutzer, auf Windows, macOS und Linux. Es zeigt alle TB-Prozesse, startet und stoppt sie, öffnet App oder Terminal, und „Beenden“ räumt alles ab. Ohne Desktop kann `tb tray` dasselbe.**

## 2. Menü

```
ToolBox · 3 Prozesse laufen
──────────────
ToolBox öffnen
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
| Terminal öffnen | `tb` in einem eigenen Terminalfenster |
| Prozesse | die laufenden und die mit Autostart, höchstens 15. „Log“ öffnet das Protokoll im Terminal |
| Aufträge | die letzten fünf, wie in localCLI. Endet einer nach mehr als 10 s, kommt eine Meldung |
| Beenden | §4. Läuft ein Auftrag, wird der Eintrag zum Untermenü mit **einer** Zeile: „1 Auftrag läuft: trotzdem beenden“ **[V]**. Das geht auf jedem System ohne eigenes Fenster |
| Aktuell | Das Tray prüft alle 3 s und schickt das Menü neu, wenn sich etwas geändert hat |
| Sprache | `app.language`, jeder Text mit `T(…)` und englischer Zeile |

„Workers Network“ entfällt als eigener Eintrag. `workers live` steht dafür im Untermenü von `workers` **[V]**.

## 3. Start: immer nur eines

| Auslöser | Verhalten |
|---|---|
| CLI (`tb`), localUI, Daemon, `tb -init web` | rufen `tray.ensure()` auf. Es startet das Tray als eigenen Prozess oder tut nichts |
| Anmeldung am Rechner | Autostart-Eintrag des Nutzers ruft `tb --sm` auf, das startet den Dienst `tray` und alle anderen mit Autostart |
| `tb tray start` | wie oben, meldet aber den Grund, wenn es nicht geht |

| Regel | Umsetzung |
|---|---|
| Nur eines je Nutzer und `TB_HOME` | Dateisperre `.info/tray.lock`. Sie fällt beim Absturz von selbst weg. Ein zweiter Start endet mit Exit-Code 0 |
| Manifest | neuer Abschnitt `tray: {enabled: true}`. Bei `false` startet nirgends ein Icon, ein laufendes schließt sich in höchstens 10 s. `tb tray status` und das Stoppen gehen weiter |
| Kein Icon | über SSH, im Profil Server, ohne Desktop, ohne Tray-Leiste. `tb tray start` nennt den Grund |
| Tauri-App läuft | kein Python-Icon. Startet die App später, schließt sich das Python-Tray in höchstens 10 s, ohne Prozesse zu stoppen **[V]** |
| Eigener Prozess | nie mehr als Thread im Daemon: macOS verlangt den Hauptthread, und das Tray soll keinen Dienst mitreißen |

**Autostart-Eintrag, je Nutzer und ohne Admin-Rechte [V]:** Windows `HKCU\…\Run`, macOS `~/Library/LaunchAgents`, Linux `~/.config/autostart/*.desktop`.
Der Installer schlägt ihn auf Desktops vor, **vorausgewählt an**. Danach schaltet `tb tray autostart on|off`. Bestandsnutzer bekommen nichts ungefragt.

## 4. „Beenden“

| Schritt | Was |
|---|---|
| 1 | Aufträge, `workers`, Daemon und Tauri-App gleichzeitig um das Ende bitten |
| 2 | übrige Dienste und localUI |
| 3 | nach 10 s je Schritt hart beenden, samt Kindprozessen |
| 4 | noch einmal suchen. Ist nichts übrig, schließt sich das Tray. Sonst bleibt es offen und nennt, was noch läuft |

| Punkt | Regel |
|---|---|
| Bleibt offen | eine CLI oder ein Befehl in einem Terminal des Nutzers. Beides wird angezeigt |
| Autostart | bleibt eingeschaltet. Bei der nächsten Anmeldung ist alles wieder da |
| Andere `TB_HOME`, Docker | werden nie angefasst |
| **Nie ein fremder Prozess** | Vor jedem Stopp: Ist der Prozess **jünger** als seine PID-Datei (Toleranz 2 s), wurde die Nummer neu vergeben. Dann wird die Datei gelöscht und nichts beendet. Das Format der PID-Dateien bleibt gleich |
| Wo | im `ServiceManager`, damit `tb services stop` und F2 es auch bekommen |

## 5. `tb tray` für Server und Terminal

Werkzeug `cliAdapter/tools/tray.py`, Stufe 3. Damit steht es in `tb help`, in localCLI (Suche und F8) und in localUI.

| Aufruf | Verhalten |
|---|---|
| `tb tray` | Desktop: startet das Icon. Sonst öffnet es im Terminal die Seite, ohne Terminal wie `status` |
| `tb tray status [--json]` | alle TB-Prozesse: Name, Art, Zustand, PID, seit wann; dazu ob das Icon läuft und warum nicht |
| `tb tray start` · `stop` | nur das Icon. `stop` stoppt keine Prozesse |
| `tb tray proc start\|stop\|restart <name>` | ein Prozess |
| `tb tray quit [--yes]` | wie „Beenden“. Fragt nach, wenn ein Auftrag läuft oder das Profil Server ist; ohne Terminal nur mit `--yes` |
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
| `icon.py` | Schleife, Sperre, Auswahl des Systems |
| `icon_pystray.py` | Windows, macOS |
| `icon_dbus.py` | Linux: StatusNotifierItem und dbusmenu mit `dbus-fast` |
| `autostart.py` | Eintrag je System |
| `api.py` | `/tray/*` |
| `icon.png`, `tests/` | |

```python
@dataclass(frozen=True)
class Proc:
    id: str                 # "service:workers", "job:<id>", "localui", "daemon:main", "tauri", "cli:<name>"
    label: str
    kind: str               # service | job | localui | daemon | tauri | cli
    state: str              # running | stopped | error
    pid: int | None = None
    since: float | None = None
    can_stop: bool = True   # False: cli

@dataclass(frozen=True)
class Entry:
    id: str                 # action: "open", "terminal", "proc:service:workers:stop", "quit", "quit:force"
    label: str              # "" = separator
    state: str = ""
    enabled: bool = True
    children: tuple["Entry", ...] = ()
```

Fehler: `ProcessError` (geht nicht, mit Grund) und `NoDesktop` (kein Icon möglich, mit Grund). Beide stehen im Log, nichts wird verschluckt.

**Abhängigkeiten [V]:** neues Extra `tray`: `Pillow`, dazu `pystray` (Windows, macOS) oder `dbus-fast` (Linux). Der Installer nimmt es auf Desktops mit. Fehlt es, nennt `tb tray start` den Befehl zum Nachinstallieren. Server bleiben schlank.

## 7. Schnittstelle für Tauri (vorbereitet, Umbau später)

| Route | Zweck |
|---|---|
| `GET /tray/menu` | das Menü aus §2 als JSON |
| `POST /tray/command` `{"command": "menu", "args": {"id": …}}` | führt einen Eintrag aus |
| `/tray/state`, `/tray/events` | bleiben, Rust liest sie heute |

Alle schreibenden Routen gelten nur noch für diesen Rechner, neu auch `/tray/status` und `/tray/notify`. In v1 ändert sich an der Rust-Seite nichts. Bis dahin beendet „Quit“ in der App weiter nur die App.

## 8. Umstellen (Phase 8)

| Stelle | Änderung |
|---|---|
| `utils/extras/fallback_tray.py`, `tray_icon.png` | **gelöscht** |
| `localUI/tray_api.py` | Tray-Teil nach `tray/api.py`, Einhängen von Apps nach `localUI/mounts.py`; Datei **gelöscht** |
| `localUI/desktop.py` | `start_worker`, `stop_worker` nutzen `processes.py` |
| `localCLI/menu.py`, `__main__.py`, `init_onboarding.py`, `daemon_util.py` | `tray.ensure()`; der Tray-Thread im Daemon entfällt |
| `__main__.py` | alter Runner `tray` entfällt, das Werkzeug ersetzt ihn |
| `tb_manifest/schema.py` | Abschnitt `tray` |
| `installer.sh`, `installer.ps1`, Fenster-Installer | Auswahl „Tray beim Anmelden starten“, vorausgewählt |
| localUI, Einstellungen | Schalter für `tray.enabled` und Autostart |
| `localCLI/specs.md` §5 | verweist hierher |
| Importregel | `utils.extras.fallback_tray` fällt aus `CORE_DEBT`, nichts kommt dazu |
| Bestehende Tests | nur Importpfad; die erfundene Antwort (F2) wird durch die echte ersetzt |

## 9. Abnahme

| Nr. | Prüfung | Wo |
|---|---|---|
| A1 | Icon und Menü erscheinen, Klick auf „Stoppen“ beendet einen echten Dienst, das Menü zeigt es in höchstens 4 s | Windows: Wine · Linux: `xfce4-panel` unter Xvfb · macOS: Runner |
| A2 | „Beenden“ mit Daemon, `workers`, localUI und Auftrag: danach lebt kein TB-Prozess dieses `TB_HOME`, die offene CLI lebt | Linux, Wine soweit möglich |
| A3 | Fremder Prozess mit wiederverwendeter Nummer überlebt „Beenden“ **und** `tb services stop` | alle |
| A4 | 10 gleichzeitige `ensure()` ergeben genau ein Tray; nach `kill -9` startet wieder eines | alle |
| A5 | `tray.enabled: false`: CLI, localUI und `tb --sm` starten kein Icon, ein laufendes schließt sich | alle |
| A6 | SSH, Profil Server, kein Desktop: kein Icon, `tb tray status` nennt den Grund | Linux |
| A7 | Laufender Auftrag: „Beenden“ allein stoppt nichts, erst die Bestätigung | alle |
| A8 | `tb tray status --json` ist eine gültige JSON-Zeile; `quit` ohne Terminal und ohne `--yes` ändert nichts | alle |
| A9 | Seite in localCLI: `s`, `r`, `l`, `q` wirken im echten Terminal; `q` ohne Admin wird abgelehnt | Linux |
| A10 | Autostart an und aus: Eintrag entsteht und verschwindet, fremde Einträge bleiben | alle |
| A11 | Tauri-App läuft: kein zweites Icon | von Hand, Phase 9 |
| A12 | `/tray/status`, `/tray/notify`, `/tray/command` lehnen andere Rechner ab | Linux |
| A13 | Ein Prozess, der sich nicht beenden lässt, wird genannt, und das Tray bleibt offen | Linux |
| A14 | Jeder Text deutsch und englisch | Wächter |

Jede Prüfung bekommt eine Gegenprobe. Eigener Bereich `tb --test tray`; Wine, Panel und macOS laufen als Stufe `online` und werden mit Grund übersprungen, wenn die Programme fehlen.

## 10. Nicht dabei

Umbau des Rust-Menüs · Terminal im App-Fenster · Autostart als Systemdienst auf Servern · Zusammenlegen der zwei Autostart-Listen (B11) · Prozesse auf anderen Rechnern (dafür `tb @gerät tray`).
