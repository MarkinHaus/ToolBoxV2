# OODA 1 — Neuanlauf localUI (Entwurf 2)

Stand: 2026-12-27 · Sprint 1 (Planung) und 2 (QA) · **wartet auf Entscheidungen des Owners** · Mockup: `mockup.html`

Anlass: Der Owner lehnt Oberfläche und isaa-Einbindung aus Sprint 5 ab. Ziel ist das neue Hauptgesicht der ToolBox.
`specs.md` und die Tests gelten unverändert, bis die neue Richtung freigegeben ist.

## 1. Kritik, geprüft am Code

| Punkt | Befund | Folge |
|---|---|---|
| isaa streamt nicht, Text ist roh | `runner.ask()` ruft `run_agent` und gibt nur den Endtext zurück. `FlowAgent.a_stream` liefert bereits Stücke, Werkzeugschritte und Endantwort | `a_stream` nutzen, Markdown beim Eintreffen formatieren |
| isaa kann in der UI nichts tun | Es gibt nur 5 Flow-Werkzeuge. Karten und Mods fehlen | UI-Werkzeuge, §4 |
| Mount der isaa-UI | **behoben**, Commit `cc0c527`, §5 | — |
| Katalog ohne Gliederung | Funktionen, Flows, Mods je eine flache Liste | Baum, §3 |
| „Sammeln“ macht nichts | Es ändert nur die Einfach-Ansicht, in Profi ohne Rückmeldung | heißt „anheften“, Zustand sichtbar, mit Rückgängig |
| Docs fehlen | `utils/extras/mkdocs.py::DocsSystem` ist nutzbar: 2.029 Abschnitte in 0,7 s, dazu Zeilennummern im Code | Reiter Doku und Code, die aufeinander springen |
| Docs im Paket | `docs/` liegt außerhalb von `toolboxv2/` und steht nicht in `pyproject.toml` | muss in das Wheel, sonst fehlt die Doku nach `pip install` |
| Nur wenige Funktionen im Builder | 388 Funktionen, 188 aufrufbar. Gesperrt ist alles mit einem Parameter `request` | §2 |

## 2. Was der Builder darf

| Gruppe (Mods im Paket, 192 Funktionen mit `request`) | Anzahl | Vorschlag |
|---|---|---|
| `request` wird nie benutzt | 53 | sofort freigeben |
| `request` geht nur an eine andere Funktion, meist „wer ist der Benutzer“ | 98 | lokalen Benutzer mitgeben, je Hilfsfunktion prüfen |
| liest `body`, `form_data`, `query_params`, `session` | 41 | Eingabefeld für die gelesenen Werte |

Die Zählung stammt aus dem Quelltext, ausgeführt wurden die Funktionen nicht.
„Alles“ geht trotzdem erst mit allgemeinen Schritten: **Python-Code, isaa fragen, HTTP, Datei, Terminal-Befehl, Unterflow, Warten**.

## 3. Was vergleichbare Produkte tun

Quelle sind Suchergebnisse vom 2026-12-27. Die Originalseiten waren aus der Arbeitsumgebung nicht abrufbar, Details sind also nicht am Original geprüft.

| Produkt | Muster | Für uns |
|---|---|---|
| Open WebUI 0.11–0.14 | Tabs neben dem Chat für Dateien, Terminal, Vorschau; Modell legt Python-Werkzeuge an; Erlauben/Ablehnen und Fragekarten im Chat | Arbeitsfläche neben dem Gespräch, Freigabe im Gespräch |
| n8n Assistant | baut, ändert und testet Abläufe im Gespräch; Ergebnis ist ein normaler Workflow | isaa erzeugt normale Flows, kein Sonderformat |
| Windmill | Formular aus der Signatur, Code als Schritt, Vorschlag aus vorhandenen Skripten; KI-Änderungen als Entwurf mit Diff | Code-Schritt, Suche vor Neubau, Diff im Profi-Modus |
| Home Assistant 2026 | fertige Startseite statt leerer Fläche, Strg+K, Karte ausgehend vom Gegenstand | nie leer starten, ein Suchfeld für alles |
| Raycast, Glaze | KI ruft Erweiterungen auf, Rückfrage vor heiklen Aktionen; Apps entstehen im Gespräch | Mods und Apps aus dem Gespräch |
| Node-RED | Palette nach Kategorien, Hilfe zu jedem Knoten in der Seitenleiste | Baum mit Doku am Eintrag |
| OpenClaw | lokales Gateway mit Fläche, die der Agent selbst füllt | dieselbe Idee, aber mit unseren Karten |
| Doku-Seiten (Vercel, Salesforce, Mintlify) | „Seite kopieren“ als Markdown | Kopieren je Seite und Abschnitt |

**Trend:** Das Gespräch erzeugt bleibende, bearbeitbare Dinge (Karten, Flows, Apps). Dafür entstehen Standards:
AG-UI (Ereignisse), A2UI (Karten als Daten), MCP Apps (App im Rahmen). Sie sind noch in Bewegung.
Vorschlag: eigene Karten **als Daten** beschreiben, nah an A2UI, aber keine Abhängigkeit davon.

## 4. Neue Richtung

| Bereich | Einfach | Profi |
|---|---|---|
| Links | Gespräch mit isaa, streamt formatiert, zeigt Schritte | gleich |
| Mitte | „Meine Fläche“: Karten mit lebendem Inhalt | Reiter Fläche, Flow, Code, Doku |
| Rechts | — | Baum: Bausteine, Mods, Flows, Apps, Doku |
| isaa aus | Fläche nutzt die ganze Breite | gleich; isaa erscheint nirgends (E22 bleibt) |

| Werkzeug für isaa | Verhalten (Vorschlag) |
|---|---|
| Karte, Flow oder Mod anlegen und ändern | sofort, mit „Rückgängig“ im Gespräch |
| Löschen, Zeitplan einschalten, Terminal-Befehl, neuen Code ausführen | Rückfrage im Gespräch |
| Doku und Funktionen suchen, Ansicht öffnen | sofort |

Karten von isaa sind Daten (Text, Tabelle, Zahl, Diagramm, Formular, Knopf). Freies HTML läuft weiter im abgeschotteten Rahmen.
Für Formatierung kommen `marked`, `DOMPurify` und `highlight.js` als Dateien ins Repo, nichts lädt aus dem Internet.

## 5. Mount-Fehler: Ursache und Beleg

| Ursache | Behebung |
|---|---|
| localUI belegte `/static`; `mount_app` ließ den gleichnamigen Ordner der App still weg | localUI liegt unter `/localui`; `mount_app` behält alle Ordner |
| `tb local-ui` hatte keinen WebSocket-Server, der isaa-Chat blieb stumm | Server startet beim Einhängen, vor der Brücke, falls keiner läuft |

Test `tests/test_localui/test_mounted_apps.py`: Browser, echter Agent, Ersatz nur für das Sprachmodell. Beide Reparaturen einzeln entfernt → rot.

## 6. Gemeldet, nicht geändert

| Fund | Wo |
|---|---|
| `llama_lab` legt beim Start `webapp/data/gateway.db` in den Paketordner | `mods/llama_lab/webapp` |
| `Minu.demo_minu_ws_sse` lässt sich nicht einhängen, `/docs` und `/routes` sind belegt | Beispiel-App |
| Zwei Apps mit gleichem Dateinamen unter `/static` verdecken sich weiter; heute betrifft das nur `index.html` | `resolve_static` |
| isaa-Seite formatiert ohne Internet nicht, `marked` und `highlight.js` kommen von CDNs | `mods/isaa/ui/static/index.html` |
| `test_format_html_string` ist schon ohne diese Änderungen rot | `test_fast_tb.py` |
