# localUI — Specs (OODA 2, **vom Owner freigegeben am 2026-12-27**)

Grundlage: `OODA1_analyse.md`. Diese Datei ist die Source of Truth. §12 (Formate) kam in OODA 3 dazu.

## 1. Entscheidungen

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Zwei getrennte Oberflächen. **Server:** `tb workers start` → SimpleCore Web (`fast/local_ui.py`), bleibt unverändert. **Lokal:** localUI, ersetzt SimpleCore Web überall, wo ein Nutzer lokal arbeitet | Owner 1, 9 |
| E2 | Neuer Befehl `tb local-ui`: startet localUI und öffnet den Browser. Umgestellt werden auch `launch_ui` (`tb -init web`, Rückfall von `tb gui`), der Desktop-Sidecar (`tauri_integration`), das Tray und „Open web UI“ in `local-cli` | E1 |
| E3 | Ist `dist` gebaut, bietet localUI im Profi-Modus einen Link „Web-Dashboard“ (`mount_dist`). Ohne `dist` fehlt der Link; sonst ändert sich nichts | Owner 1 |
| E4 | Lokal ohne Anmeldung (`require_device_account=False`). Verknüpfen geht freiwillig unter Einstellungen über die vorhandene Seite `/account`. Beim ersten Start erscheint weiter `/setup` | Owner 5 |
| E5 | Technik: FastTB, HTML/CSS/JS ohne Build, keine neue Abhängigkeit, nichts aus dem Internet. Texte Deutsch. Optik: E17 | Auftrag, A1 |
| E6 | Neues liegt in `TB_HOME/mods` und `TB_HOME/flows` (`manifest.paths.mods_dir`, neu `flows_dir`). Suchreihenfolge überall gleich, auch im Terminal: Paket → `TB_HOME` → `EXTERNAL_PATH_RUNNABLE`. Behebt F10. Bei gleichem Namen gewinnt der erste, mit Warnung | Owner 7 |
| E7 | F1 wird im `ModManager` behoben. localUI nutzt dieselben 7 Vorlagen | Owner 8 |
| E8 | Kombinieren auf einem Raster: Blöcke rasten untereinander ein; „Wenn“ und „Für jedes“ umschließen andere. Jeder Eingang nimmt einen festen Wert oder das Ergebnis eines früheren Blocks | Owner 2 |
| E9 | Ein gespeicherter Ablauf **ist** ein echter Flow: eine `.py` mit `NAME`, `BLOCKS` (reine Daten) und `run()`. Startbar mit `tb -m <name>`. Kein erzeugter Code, der von den Blöcken abweichen kann | Owner 2 |
| E10 | Tastatur und Touch: Jeder Block lässt sich auch ohne Ziehen über „+“ einfügen und verschieben | A5 |
| E11 | FastTB-Apps lassen sich in beiden Ansichten in die Sammlung legen und öffnen. Quelle ist nur die Registry (`feature.yaml`) sowie Mods mit einer FastTB-`app` | Owner 3 |
| E12 | Gibt eine Funktion oder ein Flow HTML zurück (oder Daten mit `_repr_html_`, wie in Jupyter), zeigt localUI es an, abgeschottet nach §6 | Owner 3 |
| E13 | Auslöser: Knopf · Zeitplan (alle n Minuten oder Uhrzeit + Wochentage) · nach anderem Ablauf (Erfolg/Fehler/immer). Läuft nur, solange localUI läuft; Verpasstes wird angezeigt, nicht nachgeholt. Kettentiefe höchstens 10 | Owner 6 |
| E14 | Tipps kommen aus festen lokalen Regeln. Höchstens einer sichtbar, eine Zeile, nie als Popup; einmal weggeklickt kommt er nicht wieder | Auftrag |
| E15 | Ansehen führt nie Code aus: Mods und Flows werden per `ast` gelesen. Geladen wird erst beim Ausführen (F2, F4) | A3 |
| E16 | Ausgeführt wird in **einem** eigenen Kindprozess (`runner`). Absturz, Hänger oder `pip install` eines Mods treffen die UI nicht | F2 |
| E17 | Stil: tbjs „Glass“ aus `tb_web/tbjs/src/styles/tbjs-main.css`, mit denselben Token-Namen und -Werten, dunkel (Vorgabe) und hell „Water Machine“. Ein Test vergleicht die Tokens mit der Quelle, außer den Abweichungen in §2a | Owner, Runde 3 |
| E18 | Eigener Code kommt in einen Mod **oder einen Flow**. Im Profi-Modus legt „Neu“ beides an und öffnet den Quelltext zum Bearbeiten. Nur Dateien unter `TB_HOME`; Syntaxfehler werden gemeldet, nicht gespeichert | Owner W3 |
| E19 | Das Terminal-Menü (`tb` ohne Argument) wird neu gebaut und zieht nach `tb_core/localCLI/` um, siehe §2b. Es nutzt Katalog, Sammlung und Runner von localUI: Was du im Browser sammelst, steht auch im Terminal | Owner W2 |
| E20 | isaa bekommt Tools, um Abläufe anzulegen und zu ändern (§4a). Sie nutzen dasselbe Blockmodell und dieselbe Prüfung wie das Raster | Owner, Runde 4 |
| E21 | Im einfachen Modus spricht man isaa direkt im Suchfeld an (§4b). Abschaltbar unter Einstellungen, die nur der Profi-Modus zeigt | Owner, Runde 4 |
| E22 | Ist isaa aus, erscheint es nirgends mehr: beide Ansichten, Platzhalter, Katalog, Tipps, Verlauf, Terminal-Menü. Einzige Ausnahme ist der Schalter selbst | Owner, Freigabe |

## 2. Die zwei Ansichten

| | Einfach (Standard) | Profi |
|---|---|---|
| Startseite | „Meine Sammlung“: Karten mit Name, einem Satz, Knopf **Starten** | links Katalog, Mitte Raster, rechts Details |
| Hinzufügen | ein Suchfeld über Funktionen, Flows, Mods, Apps | dazu Filter: Mod, Art, API, Quelle, Zustand |
| Erstellen | „Neu“ → Mod aus Vorlage oder Ablauf aus Schritten (Liste) | dazu Raster, Auslöser, alle Vorlagen, Quelltext ansehen |
| Ausführen | Formular nur mit Pflichtfeldern, Rest hinter „Mehr“ | alle Parameter, Rohausgabe, Verlauf, Log |
| isaa | im Suchfeld fragen, Antwort darunter (E21) | dazu Einstellungen: isaa an/aus, Agent wählen (nur wenn an), Web-Dashboard, Konto |
| Nicht direkt aufrufbar (153 mit `request`) | ausgeblendet | sichtbar, mit Grund |

Der Umschalter sitzt oben rechts. Er wechselt ohne Neuladen, behält Auswahl und Eingaben und merkt sich die Wahl.

## 2a. Stil (E17)

| Punkt | Regel |
|---|---|
| Flächen | `--glass-bg`, 1 px `--glass-border`, `--radius-lg`, `--highlight-inset` + `--shadow-micro`; kein Leuchten, keine Verläufe |
| Schrift | IBM Plex Sans; Mono nur für Namen, IDs, Werte, Code |
| Akzent | `--primary`, nur für die Hauptaktion, Auswahl und Verweise |
| Abweichung 1 | keine Schriften und Symbole von Google laden (E5); IBM Plex, falls installiert, sonst Systemschrift |
| Abweichung 2 | `--text-label` und `--text-muted` sind für Lesetext zu blass. localUI nutzt für jeden lesbaren Text mindestens 4,5 : 1 Kontrast. Deshalb ist `--primary` auf Knöpfen etwas dunkler (52 % statt 55 %; hell 48 %) |
| Abweichung 3 | Schriftgröße 15–16 px statt 18 px, weil der Profi-Modus dicht ist |

## 2b. Terminal-Menü (E19)

```
ToolBox · lokal                                      Dienste 1/3 aktiv

> nachr_

  Sammlung
❯ Nachrichten-Überblick   Flow       Sucht Neues zu einem Thema
  Version prüfen          Funktion   Zeigt die ToolBox-Version
  Mehr Treffer (12)
  nachrichten.suchen      Funktion   nachrichten

Enter starten · Tab Details · + sammeln · F2 Dienste · F3 Browser · Esc Ende
```

| Punkt | Verhalten |
|---|---|
| Start | keine Anmeldung, keine Infotafel; oben die Sammlung |
| Tippen | sucht sofort über Sammlung, Flows, Funktionen, Mods, Apps und Befehle |
| Enter | fragt nur Pflichtwerte ab, führt aus, zeigt das Ergebnis, zurück ins Menü. Terminal-Flows (z. B. `icli`) starten direkt |
| Bleibt erhalten | Apps, Dienste (Start/Stopp, Autostart, eigener Befehl), Web-UI, Passkey, An-/Abmelden bei Remote |
| Technik | `prompt_toolkit` (ist schon Abhängigkeit); ohne Terminal: kurze Hilfe statt Menü, Exit-Code 0 |
| Alt | Menüteil von `utils/clis/local_cli.py` wird gelöscht; `login()` bleibt dort, `LogInSystem` nutzt es. `tb local-cli` bleibt als Name |

## 3. Dateien

| Datei | Inhalt |
|---|---|
| `app.py` | FastTB-App, Routen §5, `main()` für `tb local-ui` |
| `catalog.py` | Bestand per `ast` lesen: Mods, Funktionen, Flows, Apps |
| `store.py` | Sammlung, Verlauf, Auslöser, Tipps, Ansicht in `tb_data` (Namespace `localui`) |
| `runner.py` | Kindprozess: laden, ausführen, Ausgabe streamen, stoppen |
| `blocks.py` | Blockmodell prüfen, ausführen, als Flow speichern und lesen |
| `triggers.py` | Zeitplan und „nach anderem Ablauf“ |
| `flow_tools.py` | isaa-Tools §4a |
| `tips.py` | Regeln für Tipps |
| `service.py` | Läufe, Verlauf, Auslöser, Dateien: die Logik hinter den Routen, auch für das Terminal-Menü |
| `tunnel.py` | F7 von einem anderen Gerät (§6a) |
| `static/` | `index.html`, `app.css`, `core.js` (API, Läufe, Formulare), `app.js` (Ansichten), `grid.js` (Raster), `frame.js` (im iframe) |

| `../localCLI/menu.py` | Terminal-Menü §2b |

Kein `pyproject.toml`: localUI ist Teil von `tb_core`, nicht ein eigener Baustein.

## 4. Blöcke

| Block | Felder |
|---|---|
| Start | Eingaben des Ablaufs: Name, Typ, Vorgabe |
| Funktion | `Mod.funktion`, Parameter (auch isaa) |
| Flow | Name, Parameter |
| Wert | Name, Wert; die Felder kommen von den folgenden Funktionen (§4c) |
| Web-Anfrage (`request`) | Methode, Pfad, Query, Formular, Inhalt, Header, alles freiwillig. Quelle für das Feld `request` einer Funktion |
| Text | Vorlage mit `{name}` |
| Wenn / Sonst | Vergleich: gleich, ungleich, größer, kleiner, enthält, leer |
| Für jedes | Liste; Ergebnis ist die Liste der Einzelergebnisse; höchstens 1000 |
| Ausgabe | Text, Tabelle oder HTML |

**Web-Anfragen:** Braucht eine Funktion eine Anfrage und bekommt keine, erhält sie eine leere lokale. Wer anfragt, steht nie im Ablauf: Es ist die angemeldete Person, sonst ein Gast mit Level 0. Nur ein ausdrückliches `level` ab 1 verlangt eine Anmeldung.

Kein `eval`, keine freien Ausdrücke. Schlägt ein Block fehl, stoppt der Ablauf; der Block wird markiert und zeigt die Meldung. Eigener Code gehört in einen Mod oder Flow (E18).

## 4a. isaa-Tools für Abläufe (E20)

| Tool | Tut |
|---|---|
| `list_flows` · `get_flow` | Abläufe auflisten, Blöcke lesen |
| `search_functions` | Katalog durchsuchen, damit isaa nur vorhandene Funktionen einsetzt |
| `create_flow` · `edit_flow` | Blöcke schreiben. Unbekannte Funktion oder falscher Parameter → Fehlertext an isaa, nichts wird gespeichert |

| Grenze | Grund |
|---|---|
| Nur von localUI erstellte Abläufe, nie Löschen, nie fremde `.py` | Bestand bleibt sicher |
| Vor jeder Änderung wird die alte Fassung behalten (letzte 10), „Rückgängig“ in der UI | isaa kann sich irren |
| Von isaa Erstelltes trägt „Von isaa“ und läuft erst, wenn du es startest. Auslöser schlägt isaa nur vor, du schaltest sie ein | Text aus dem Internet darf keinen Dauerauftrag anlegen |

Die Tools stehen in `localUI/flow_tools.py` und werden wie `jobs/job_tools.py` beim Bau des Agenten registriert. Damit gibt es sie auch in `icli`.

## 4b. isaa im einfachen Modus (E21)

| Fall | Verhalten |
|---|---|
| Tippen | Treffer aus Sammlung und Katalog wie bisher; letzte Zeile „isaa fragen: …“. Ohne Treffer ist sie vorausgewählt |
| Antwort | läuft unter dem Suchfeld ein, mit Stopp und Nachfrage. Ein erstellter Ablauf erscheint als Karte mit **Ansehen**, **Starten**, **Sammeln** |
| Agent | `self`, im Profi-Modus wählbar; eigene Session `localui` |
| Laden | isaa wird erst bei der ersten Frage geladen (3,6 s, mit Anzeige) |
| isaa fehlt oder kein Modell eingerichtet | einfacher Modus: Zeile erscheint nicht. Profi-Einstellungen: Grund und nächster Schritt |
| Abgeschaltet (E22) | Platzhalter heißt nur „Suchen“. Einträge des Pakets, die zu isaa gehören oder es im Text nennen, fehlen im Katalog. `/ask` lehnt ab, isaa wird nicht geladen |
| Eigene Abläufe mit isaa-Block, isaa aus | bleiben in der Sammlung und laufen weiter; im Raster heißt der Block „Abgeschaltete Funktion“ |

## 4c. Der Block „Wert“ kennt die Klassen

`shapes.py` liest aus dem Quelltext (nur `ast`, es läuft nichts), was ein Parameter annimmt, und legt es als `shape` an den Parameter.

| Erkannt | Eingabe |
|---|---|
| Pydantic `BaseModel`, `dataclass`, `TypedDict`, `NamedTuple`, eigene Klasse mit `__init__`, auch geerbt oder aus einer anderen Datei | Feld für Feld, verschachtelt |
| `Enum`, `Literal` | Auswahl |
| `list[…]`, `dict[str, …]` | Einträge hinzufügen und entfernen |
| `Optional`, Union mit anderen Typen | Feld darf fehlen, andere Werte bleiben erlaubt (`open`) |
| unbekannt | wie bisher Text oder JSON |

- Ein Wert-Block bietet unter „Passend für die nächsten Schritte“ an, was die folgenden Funktionen brauchen, und verbindet sich dabei.
- Eine Funktion legt sich ihren Wert-Block selbst an („… anlegen“).
- Gespeichert wird JSON. Erst beim Aufruf baut `shapes.build()` im Runner das echte Objekt.
- Fehlt ein Feld oder passt es nicht, nennt der Fehler das Feld und steht am Wert-Block.

## 4d. Sprache

Manifest `app.language`: `de` (Vorgabe) oder `en`. Beschrieben in [`lang/README.md`](../lang/README.md). Umstellen: Einstellungen › Sprache,
`tb manifest set app.language en` oder F8 im Terminal.

`/account` wird vom Server übersetzt. `/setup` steckt auch in der Desktop-App und trägt beide Sprachen selbst:

| `/setup` | im Browser, vom Core | in der Desktop-App, ohne Core |
|---|---|---|
| Schritte | Willkommen mit Sprache, Profil, Speichern, Fertig | zusätzlich Ordner; statt Speichern läuft der Installer |
| Sprache vorab | erster Start: Browser, sonst Manifest | System |
| Sprache speichern | `POST /api/wizard/profile {profile, language}` | `language` in `tb-install.yaml`, der Installer ruft `tb manifest set app.language` |
| Fehler | Grund steht da, „Zurück“ versucht es noch einmal; „Fertig“ erscheint nur, wenn gespeichert wurde | ebenso |

## 5. API (alle Routen nur Loopback, Schreiben nur per POST)

| Route | Zweck |
|---|---|
| `GET /` · `/setup` · `/account` | UI, Einrichtung, Konto |
| `GET /api/local/ping` | `{"app": "localui"}`; `tb local-ui` erkennt damit eine laufende Instanz |
| `GET /api/local/catalog` | alles, was es gibt; mit `errors` statt stillem Weglassen |
| `GET /api/local/source?kind=&name=` | Quelltext, nur für Einträge aus dem Katalog |
| `POST /api/local/source` | Quelltext speichern, nur unter `TB_HOME` (E18) |
| `GET /api/local/state` · `POST …/state` | Sammlung, Ansicht, Tipps |
| `POST /api/local/ask` | Frage an isaa; Antwort über `events` |
| `POST /api/local/flow/undo` | vorige Fassung |
| `POST /api/local/run` · `…/stop` | starten → `run_id`; stoppen |
| `GET /api/local/events` | SSE: Ausgabe, Ergebnis, Fehler |
| `GET /api/local/runs` | Verlauf, letzte 200, ohne Werte von Geheimfeldern |
| `POST /api/local/mod` · `…/flow` | erstellen; vorhandene Namen → Fehler, nie überschreiben |
| `POST /api/local/flow/save` · `…/delete` | nur Abläufe, die localUI erstellt hat |
| `GET /api/local/flow?name=` | Blöcke eines Ablaufs für das Raster |
| `GET /api/local/triggers` | alle Auslöser mit nächstem Lauf und Verpasstem |
| `POST /api/local/trigger` | Auslöser setzen, pausieren, löschen |

## 6. Sicherheit

| Regel | Verhalten |
|---|---|
| Zugriff | Peer **und** Host Loopback (`_ensure_local`), CSRF-Prüfung von FastTB |
| Namen | Mods und Flows: `[A-Za-z_][A-Za-z0-9_]*`, höchstens 64 Zeichen, kein Python-Schlüsselwort |
| HTML-Ausgabe | iframe mit `sandbox="allow-scripts allow-forms"` ohne `allow-same-origin`, CSP ohne Netzzugriff. Grund: HTML aus dem Internet oder von einem Agenten darf nicht im Namen der UI Code starten |
| Interaktives HTML | `hx-get`, `hx-post`, `hx-target`, `hx-swap`, `hx-trigger`, `hx-vals` laufen über `frame.js`. Erlaubt sind nur Funktionen **desselben** Mods (`/api/<Mod>/<fn>`) bzw. derselbe Flow (`/api/flow/<name>` oder leer) |
| Geheimfelder | Parameter mit `password`, `token`, `secret`, `key` im Namen: verdeckte Eingabe, nie im Verlauf |
| Erreichbar | nur von diesem Rechner: `127.0.0.1`. `services.manager.live_ui_host` im Manifest (Vorgabe `127.0.0.1`) ist die Stelle, an der es später geöffnet wird. Heute hat localUI keine Anmeldung, und jeder, der sie erreicht, gilt als Besitzer. Deshalb wird jeder andere Wert mit **CRITICAL SECURITY FAILURE** gemeldet und nicht benutzt |
| **CRITICAL SECURITY FAILURE** (offen) | localUI nimmt Schreibzugriffe von jedem Port auf `localhost` an (`tb_web.access.is_allowed_origin`). Ein anderer Webserver auf diesem Rechner, der fremde Seiten zeigt, könnte sie damit bedienen. F7 umgeht das mit eigenen Namen |
| **CRITICAL SECURITY FAILURE** (offen) | Auf einem Rechner mit mehreren Betriebssystem-Konten erreicht jedes davon `127.0.0.1`, also auch die normale localUI. Der Tunnel (§6a) ist davor geschützt, `tb local-ui` nicht |

## 6a. Für den Browser eines anderen Geräts (F7)

`tb local-ui --tunnel --port N [--account NAME]`, gestartet vom `ssh` der anderen CLI (localCLI/specs.md §4). Eine eigene Instanz;
eine laufende localUI wird weder benutzt noch geändert, `local_ui.json` nicht geschrieben. Zeitpläne führt sie nicht aus.

| Punkt | Regel |
|---|---|
| Schlüssel | 256 Bit aus `secrets`, gilt einmal und 2 Minuten. Er geht nur durch `ssh` an die andere CLI, nie auf den Bildschirm oder in ein Log. Auf dem eigenen PC steht er kurz in der Prozessliste, im Aufruf des Browsers; benutzt ist er wertlos. `/?key=…` tauscht ihn gegen ein Cookie (`HttpOnly`, `SameSite=Strict`) |
| Ohne Cookie | 403 auf alles: Seiten, Dateien, API, WebSocket. `tb_web` fragt dafür `app.gate(environ)` vor jeder anderen Prüfung |
| Antwort an die CLI | eine JSON-Zeile je Schlüssel `{"tunnel": 1, "key": …}` oder `{"tunnel": 1, "error": …}`. Im Terminal steht stattdessen der Link |
| Neuer Schlüssel | je Zeile auf stdin |
| Ende | wenn stdin endet, also mit der Verbindung |
| Konto | Ist dort niemand angemeldet (oder nur der lokale Admin), geht es. Sonst muss der andere PC dasselbe Konto haben, oder es steht in `services.manager.live_ui_accounts` (`tb manifest set services.manager.live_ui_accounts anna,bert`, `*` für alle) |
| **CRITICAL SECURITY FAILURE**, wenn man das Konto als Schutz versteht | Den Namen nennt der andere PC, geprüft wird er nicht. Die Regel verhindert Verwechslungen. Schutz ist der SSH-Schlüssel: Wer ihn hat, darf auf dem Gerät ohnehin alles, was dieses Betriebssystem-Konto darf |
| Rechte | wie dort im Terminal: Wer sich dort mit `tb login` als Admin angemeldet hat, ist es im Browser. Die Seite „Konto“ sagt, dass man sich dort anmeldet |
| Grenze | isaa auf dem Gerät kann Seiten dieser Instanz nicht selbst abrufen |

## 7. Verhalten

| Fall | Ergebnis |
|---|---|
| Port 8467 frei | localUI startet dort |
| localUI läuft schon | `tb local-ui` öffnet nur den Browser |
| 8467 von etwas anderem belegt (z. B. Server) | nächster freier Port, URL steht im Terminal |
| `waitress` fehlt | eine Zeile mit `pip install "toolboxv2[web]"`, Exit-Code 1 |
| Mod mit Syntax- oder Ladefehler | bleibt sichtbar, mit der Meldung |
| Flow braucht ein Terminal (`input()`, `prompt_toolkit`) | kein Start-Knopf, stattdessen der Befehl zum Kopieren |
| Stopp | erst Abbruch; nach 3 s wird der Runner neu gestartet, mitbetroffene Läufe werden als „abgebrochen“ geführt |
| Runner stürzt ab | Lauf zeigt den Fehler, Runner startet beim nächsten Lauf neu |
| Zeitgrenze | 300 s je Lauf, im Profi-Modus je Ablauf änderbar. Ein Flow im Code setzt sie mit `TIMEOUT = <Sekunden>` |

## 8. Grenzwerte (gemessen in OODA 5)

| Was | Ziel |
|---|---|
| Startseite nach Serverstart nutzbar | < 1 s |
| Katalog über alle Mods | < 2 s, danach aus dem Zwischenspeicher < 100 ms |
| Umschalten der Ansicht | < 100 ms |
| Terminal-Menü: Reaktion auf eine Taste | < 50 ms |
| Kleinste Breite | 360 px, ohne seitliches Scrollen (Raster scrollt in sich) |

## 9. Änderungen außerhalb von localUI

| Datei | Änderung |
|---|---|
| `mods/CloudM/ModManager.py` | E7 |
| `utils/toolbox.py`, `flows/__init__.py` | E6, eine gemeinsame Pfadliste |
| `tb_manifest/schema.py` | Feld `paths.flows_dir` (Vorgabe `./flows`) |
| `mods/isaa` (Bau des Agenten) | E20: Tool-Liste registrieren |
| `__main__.py` | Runner `local-ui` |
| `init_onboarding.py`, `tauri_integration.py` | E2 (das Tray steht in `tb_core/tray`) |
| `utils/clis/local_cli.py` | E19 |
| `tb_web/server.py`, `tb_web/access.py` | F7: `app.gate` vor allem anderen; Namen unter `.localhost` gelten als dieser Rechner |
| `tb_manifest/schema.py` | `services.manager.live_ui_accounts` (F7) |
| `conftest.py`, `pyproject.toml` | Testbereich `localui`; `static/` ins Wheel, `tests/` nicht |

Nicht angefasst, nur gemeldet: F5, F6, F9, F13, F14.

## 10. Abnahme

isaa wird mit einem Modell-Double geprüft. Ein Lauf mit echtem Modell braucht einen API-Schlüssel; ohne ihn steht er in OODA 5 als „blockiert“.

| OODA | Nachweis |
|---|---|
| 3 | Tests je E-Punkt, erst rot, mit Gegenprobe; danach eingefroren |
| 4 | Tests grün; Baseline: neu rot 0 |
| 5 | Wheel in frischer venv, Browser hell/dunkel/360 px, Tastatur, Absturz und Neustart, Zeitplan echt gelaufen, vorhandenes `TB_HOME`. Tauri und Windows, soweit hier möglich, sonst „blockiert“ mit Grund |

## 11. Runden 3 und 4 (Owner, 2026-12-27)

| # | Punkt | Entscheidung |
|---|---|---|
| W1 | Befehl | `tb local-ui`. Nicht `tb ui`: Die CLI erkennt Befehle an jeder Stelle, `tb -c isaa ui` würde abgefangen |
| W2 | `tb` ohne Argument | bleibt das Terminal-Menü, wird überarbeitet und liegt in `tb_core` → E19 |
| W3 | Freier Code im Raster | nein; Code kommt in einen Mod oder Flow → E18 |
| W4 | `paths.flows_dir` in `tb_manifest` | ja |
| W5 | Stil | an `tbjs-main.css` annähern → E17 |
| W6 | isaa erstellt und ändert Abläufe | E20 |
| W7 | isaa im einfachen Modus, abschaltbar im Profi-Modus | E21 |

## 12. Formate (festgelegt in OODA 3, die Tests stützen sich darauf)

**Befehl:** `tb local-ui [--port N] [--no-browser]`. `--port` ersetzt 8467 als Wunschport. Die URL steht auf stdout.

| Anfrage | Antwort |
|---|---|
| Fehler, überall | HTTP 4xx mit `{"error": "<Satz>"}`: 400 ungültig, 403 nicht erlaubt, 404 unbekannt, 409 gibt es schon |
| `catalog` | `{"items": […], "errors": [{"path", "message"}], "templates": [{"name", "desc"}]}` |
| Eintrag | `kind` (`function`, `flow`, `mod`, `app`), `name` (Funktion: `Mod.fn`), `title`, `desc`, `mod`, `source` (`package`, `home`, `extern`), `params` (`name`, `type`, `required`, `default`, `secret`), `callable`, `reason`, `terminal`, `command`, `editable` |
| `state` | `{"view", "collection": [{"kind","name"}], "tip": {"id","text"} oder null, "settings": {"isaa": true, "agent": "self"}}`; POST ändert nur genannte Schlüssel, `{"dismiss_tip": id}` blendet einen Tipp aus |
| `run` `{"kind","name","args","timeout"?}` | `{"run_id"}` |
| `runs` | `{"runs": [{"id","kind","name","args","status","output","error","block","seconds","trigger"}]}`, neueste zuerst. `status`: `running`, `ok`, `error`, `stopped`. `trigger`: `button`, `schedule`, `after`, `ask` |
| `output` | `{"type": "text", "table", "html" oder "json", "value"}` |
| `events` | je Zeile `data: {"type": "output", "result" oder "error", "run_id", …}` |
| `mod` `{"name","template","description"}` · `flow` `{"name","code": true?}` | `{"path"}` |
| `flow/save` `{"name","title","blocks"}` · `flow/undo`, `flow/delete` `{"name"}` | `{"ok": true}` |
| `flow?name=` | `{"name","title","blocks","by_isaa"}` |
| `source` POST `{"kind","name","text"}` | `{"ok": true}` |
| `trigger` `{"action": "set", "flow", "type", …}` | `{"id"}`; `pause`, `resume`, `delete` mit `id`. `type`: `every` (`minutes`), `daily` (`time`, `days` 0–6, leer = täglich), `after` (`after`, `on`: `ok`, `error`, `always`) |
| `ask` `{"text"}` | `{"run_id"}`, Verlauf mit `kind` = `ask` |

**Blöcke:** jeder hat `id` und `type`. Ein Wert ist `{"value": x}` oder `{"ref": "<id>"}`; Eingaben des Starts sind `{"ref": "<id>.<name>"}`, das Element in „Für jedes“ ist `{"ref": "<id>.item"}`.

| `type` | Felder |
|---|---|
| `start` | `inputs`: `name`, `type` (`str`, `int`, `float`, `bool`), `default` (fehlt = nötig) |
| `function`, `flow` | `target`, `args` |
| `value` | `value` |
| `text` | `template`, `args` |
| `if` | `left`, `op` (`eq`, `ne`, `gt`, `lt`, `contains`, `empty`, `not_empty`), `right`, `then`, `else` |
| `each` | `list`, `do`; Ergebnis je Durchgang ist das des letzten Blocks |
| `output` | `format` (`text`, `table`, `html`), `content` |

**Aus den Tests präzisiert:** Ein gestoppter Lauf löst nichts aus, auch nicht „immer“. Ein Ablauf darf sich nicht selbst aufrufen. Als Geheimfeld zählt nur ein Text-Parameter, damit `max_tokens: int` sichtbar bleibt.
