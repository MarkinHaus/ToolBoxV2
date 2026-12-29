# Specs — cliAdapter (OODA 2.1)

Stand: 2026-12-27 · **freigegeben** (Specs), Vertrag in Sprint 4 um vier Punkte ergänzt (§2) · gehört zu [`localCLI/specs.md`](../localCLI/specs.md).

Der Adapter ist die eine Stelle, an der ein CLI-Werkzeug an die ToolBox angebunden wird. Zuerst **Manifest**, **Daten** und
**Logger**. Danach kann jedes Werkzeug aus `utils/clis` einzeln folgen, ohne dass sich localCLI ändert.

## 1. Drei Stufen

| Stufe | Was nötig ist | Was localCLI daraus macht | Heute |
|---|---|---|---|
| 1 Automatisch | nichts | Suchtreffer, Formular aus `argparse`, Auftrag im Hintergrund | alle Befehle mit lesbarem Parser |
| 2 Angebunden | eine Datei mit `parser` und `main` | dazu: Start ohne App (schneller, ohne Startblock), Rechte und Geheimnisse je Unterbefehl | — |
| 3 Nativ | dazu `views` | eigene Seite in localCLI: Listen, Suche, Bearbeiten | neu: `manifest`, `data`, `logs` |

Kein Werkzeug verliert etwas: Wer nichts anbindet, bleibt auf Stufe 1.

## 2. Vertrag

Ein Werkzeug beschreibt **was** es zeigt und kann, nie **wie** es aussieht. Es druckt nicht, fragt nicht und kennt kein
`prompt_toolkit`. Dadurch können localUI und später das MCP-Tool dieselbe Beschreibung nutzen.

```python
@dataclass(frozen=True)
class Row:
    id: str
    cells: tuple[str, ...]
    state: str = ""            # "", "ok", "warn", "error", "off"
    opens: bool = False        # Enter opens page(path + (id,))

@dataclass(frozen=True)
class Page:
    title: str
    columns: tuple[str, ...] = ()
    rows: tuple[Row, ...] = ()
    text: str | None = None    # detail text instead of rows
    note: str = ""
    total: int | None = None   # rows may be cut to the asked limit

@dataclass(frozen=True)
class Action:
    key: str                   # one letter, e.g. "e"
    label: str
    run: Callable              # run(path, row_id, **values) -> message, Goto or Command; raises ToolError
    fields: tuple[dict, ...] = ()   # same shape as the forms of the commands
    admin: bool = False
    confirm: str | None = None      # text the person has to type; "{id}" stands for the row
    needs_row: bool = True
    values: Callable | None = None  # values(path, row_id) -> what the form starts with

@dataclass(frozen=True)
class Goto:                    # result of an action: open this page, e.g. a filter of the logs
    path: tuple[str, ...]

@dataclass(frozen=True)
class Command:                 # result of an action: run `tb <argv>` as a job or, with a secret, in the terminal
    argv: tuple[str, ...]
    env: dict = {}             # for secrets, so that none is in the command line

class Tool:
    title: str
    group: str
    feature: str | None = None
    needs_app: bool = False
    live: float | None = None                    # seconds between refreshes of the open page
    secret_output: frozenset[str] = frozenset()  # sub commands whose output holds a secret

    def parser(self) -> argparse.ArgumentParser: ...
    def main(self, argv: list[str]) -> int: ...
    def page(self, path: tuple[str, ...], query: str, limit: int) -> Page | None: ...   # None: no own page
    def actions(self, path: tuple[str, ...]) -> tuple[Action, ...]: ...
```

| Punkt | Regel |
|---|---|
| Zustand | ein Werkzeug hält keinen Zustand zwischen zwei Aufrufen. `path` und `query` sagen alles |
| Blockieren | `page` und `run` laufen im Thread, nie im Bildschirm. Nach 200 ms steht „lädt …“, Tippen geht weiter. Eine ältere Antwort überschreibt nie eine neuere |
| Fehler | `ToolError(text)` für Erwartbares. Alles andere zeigt localCLI als Fehler und schreibt es in den Logger; das Menü bleibt offen |
| Tasten | Buchstaben einer Aktion gelten auf der Seite, `/` öffnet die Suche. `Esc`, Pfeile, `Enter`, `/` und F-Tasten sind vergeben; doppelte Tasten lehnt der Adapter beim Laden ab |
| Ergänzt in Sprint 4 | `Goto` (Filter und Prüfung sind Seiten, so bleibt das Werkzeug ohne Zustand), `Command` (Aktionen, die als Auftrag laufen), `values` (Formular mit heutigem Wert; daran erkennt „ändern“ auch eine fremde Änderung), `{id}` in `confirm` |
| Rechte | `admin` und `confirm` prüft der Adapter vor `run`, nicht das Werkzeug und nicht nur die Anzeige |

**Texte:** `title` und `group` mit `N_("…")`, alles andere mit `T("… {0}", wert)` aus `tb_core/lang`, dazu die englische Zeile in `en.json`.

## 3. Anbinden

Eine Datei in `tb_core/cliAdapter/tools/`, darin `TOOL = …`. Der Dateiname ist der Befehl: `tools/data.py` → `tb data`.
Bindestrich im Befehl, Unterstrich in der Datei (`llm_gateway.py` → `tb llm-gateway`).

| Punkt | Regel |
|---|---|
| Finden | der Ordner ist die Liste. Es gibt keine zweite, auch nicht in `RUNNER_KEYS`: sie wird um die gefundenen Namen ergänzt |
| Laden | die Namen kosten keinen Import. Die Datei wird erst geladen, wenn man das Werkzeug benutzt oder die Befehle liest |
| Defekte Datei | nur dieses Werkzeug fehlt, mit Grund auf der Seite „Werkzeuge“. `tb` startet trotzdem |
| Vorrang | gibt es den Namen auch als alten Runner, gilt das Werkzeug. Beim Umzug fällt der alte Eintrag weg |
| Herkunft | nur Dateien aus dem Paket. Mods bringen vorerst keine Werkzeuge mit, denn der Code liefe bei jedem `tb` |
| localUI | liest denselben Parser. `data` bekommt damit im CLI-Studio ein Formular mit seinen sechs Unterbefehlen; heute steht dort nur ein freies Textfeld |

`tb data`, `tb manifest` und `tb logs` **ohne** Unterbefehl öffnen im Terminal die native Seite, auch über `tb @web1 data`.
Ohne Terminal bleibt das heutige Verhalten. **Mit** Unterbefehl ändern sich Ausgabe und Exit-Code nicht, nur der Startblock
von `manifest` entfällt.

## 4. Geheimnisse

Gemessen: `tb data export` druckt den Paketschlüssel, `tb session generate-secret` das Secret, `tb user rotate-minio` den
Secret Key, `tb manifest show` das Cookie-Secret. Als Hintergrund-Auftrag stünde das danach in einer Datei.

| Punkt | Regel |
|---|---|
| `secret_output` | solche Unterbefehle laufen nie im Hintergrund, sondern im Terminal. Ihre Ausgabe wird nirgends gespeichert |
| Nicht angebundene Befehle | dieselbe Regel, wenn ein Wort im Namen `secret`, `key`, `token`, `rotate` oder `rekey` ist, dazu `data export` und `manifest show`. Das ist eine Schätzung nach dem Namen; sicher ist erst Stufe 2 |
| Werte in nativen Seiten | verdeckt, wenn der Schlüsselname nach Geheimnis aussieht: Regel des Loggers (`is_secret_key`) **und** `key`, `token`, `password`, `access_code`, `salt`. Der Logger allein übersieht `remote.access_code`, `live_dashboard_key` und das Salt |
| Aufdecken | Taste `v`, nur für diese Zeile und bis man sie verlässt. Kein Protokoll, keine Datei |
| `tb_data` | die Liste zeigt nie Werte, nur Größe und Art. Alte Schlüssel wie `comm-tok~~` verraten am Namen nicht, dass ein Token darin steht |

## 5. Werkzeug `manifest`

Quelle: `get_manifest`, `read_raw`, `set_values`, `validate`, `save_manifest`. Kein Umweg über die Textausgabe.

| Seite | Inhalt |
|---|---|
| `/` | die Abschnitte (`app`, `database`, `workers` …) mit Zahl der Werte und Fehler der Prüfung; dazu „Features“ |
| `/<abschnitt>` | Schlüssel, geltender Wert, Art, Herkunft: Datei, Standard oder Platzhalter `${VAR}` |
| `/features` | alle Features mit Version, an oder aus |

| Taste | Aktion |
|---|---|
| `e` | Wert ändern. Schreibt nur über `set_values`: gesperrt, geprüft, ungültig schreibt nichts. Platzhalter bleiben erhalten |
| `v` | verdeckten Wert zeigen |
| `p` | prüfen (`validate`), Meldungen mit Sprung zum Schlüssel |
| `x` | Feature ein- oder ausschalten, nur über `manifest enable` / `disable`. Läuft als Auftrag, weil dabei Pakete installiert werden. Der Zustand kommt vom Feature-Loader; ein abweichender Manifest-Eintrag steht als Hinweis daneben (B15) |
| `a` | `manifest apply` als Auftrag, vorher `--dry-run` zur Ansicht |

Der Wert wird nach der Art des Schemas gelesen, nicht geraten: `tb manifest set` macht heute aus dem Text `123` immer eine Zahl,
auch wenn das Feld Text erwartet, und wird dann abgelehnt (`app.name`). Werte mit Entsprechung in `.env` werden wie bei `set` mitgeschrieben.

## 6. Werkzeug `data`

Quelle: `open_store(default_app_id())`. Damit ist es derselbe Speicher wie in der App.

| Seite | Inhalt |
|---|---|
| `/` | Namespaces mit Zahl der Schlüssel. Kopf: Pfad, Größe, Stand, Schlüssel verpackt ja/nein, Konflikte |
| `/<namespace>` | Schlüssel mit Größe und Art (JSON, Text, Datei) |
| `/<namespace>/<key>` | Wert, JSON eingerückt, ab 200 KB gekürzt |
| `/konflikte` | Konfliktkopien neben dem gültigen Wert |

| Taste | Aktion |
|---|---|
| `n`, `e` | Wert anlegen oder ändern (JSON oder Text). Hat ein anderer Prozess ihn inzwischen geändert, wird abgelehnt statt überschrieben |
| `d` | Schlüssel löschen, Admin und abgetippter Schlüssel |
| `v` | verdeckten Wert zeigen |
| `x` | exportieren, im Terminal, weil der Paketschlüssel erscheint |
| `i` | importieren. Der Schlüssel wird verdeckt gefragt und steht nicht in der Befehlszeile. Dafür bekommt `tb data import` zusätzlich `--key-env` |
| `k` | Konfliktkopien verwerfen, Admin und Bestätigung |

`tb db` zeigt denselben Speicher und bleibt vorerst unverändert. Es ist der erste Kandidat zum Zusammenlegen (§8).

### Werkzeug `com` (Nodes)

Quelle: `tb_com.open()`. Die Seite `/` zeigt gekoppelte Rechner mit Weg und Rechten und aktualisiert sich alle zwei Sekunden.

| Taste | Aktion |
|---|---|
| `e` | Rechte ändern. Namen mit Leerzeichen trennen, leer = keine |
| `n` | einladen, im Terminal, weil die Einladung erscheint |
| `j` | mit einer Einladung beitreten |
| `b` | für immer sperren, abgetippter Name |

## 7. Werkzeug `logs`

Quelle: `files.log_files`, `status`, `settings`. Einträge werden vom Ende der Dateien gelesen. `tb logs tail` lädt heute alle
Dateien ganz in den Speicher.

| Seite | Inhalt |
|---|---|
| `/` | neueste zuerst: Zeit, Stufe, Kategorie, Logger, Meldung. Aktualisiert sich jede Sekunde; wer blättert, hält die Liste an |
| `/<eintrag>` | ganze Meldung mit Traceback und Zusatzfeldern |
| `/status` | je Kategorie: Datei, Größe, gesendet, ausstehend, letzter Fehler, Senden an oder aus |

| Taste | Aktion |
|---|---|
| `0` `1` `2` `3` | alle, `system`, `audit`, `error` |
| `w` | nur Warnungen und Fehler |
| `t` | Zustand der Kategorien |
| `z` | Zeitraum: 15 min, 1 h, 24 h, 7 Tage |
| `/` | Suche in Meldung, Logger und Traceback |
| `s` | Senden der Kategorie an oder aus. Gilt ab dem nächsten Start, das steht dabei |
| `f` | Ausstehendes senden (`flush`, bis 30 s), als Auftrag |
| `c` | aufräumen (`cleanup`), Admin und Bestätigung |

F4 „Fehler“ in localCLI ist der Einstieg in dieses Werkzeug: gleiche Einträge zusammengefasst, Enter führt zum Eintrag im Log.
Fehlgeschlagene Aufträge und Abstürze eines Befehls schreiben künftig einen Fehler-Eintrag. Heute steht der Absturz von
`tb event` nur im Terminal und in keinem Log.

## 8. Weitere Werkzeuge aus `utils/clis`

Je Werkzeug ein eigener Auftrag. Reihenfolge nach Nutzen für Server und Entwickler:

| Werkzeug | Datei heute | Zeilen | Ziel | Gewinn der nativen Seite |
|---|---|---|---|---|
| `db` | `db_cli_manager.py` | 388 | geht in `data` auf | heute zehn `input()`-Abfragen |
| `services` | `service_manager.py` | 1001 | Stufe 3 | F2 nutzt dieselbe Seite |
| `workers` | `cli_worker_manager.py` | 2440 | Stufe 3 | Live-Zustand, Neustart je Worker |
| `user` | `user_manager.py` | 828 | Stufe 3 | Liste, Rolle ändern |
| `registry` | `cli_registry.py` | 1502 | Stufe 3 | Pakete suchen und installieren |
| `docker-image` | `docker_image_cli.py` | 365 | Stufe 2 | — |
| `llm-gateway` | `llm_gateway_cli.py` | 551 | Stufe 2 | — |
| `venv` | `venv_runner.py` | 974 | Stufe 2 | heute kein Formular |
| `gui`, `mkdocs`, `jsx` | `tauri_cli.py`, `cli_mkdocs.py`, `cli_jsx_server.py` | 2486 | Stufe 2 | — |
| `-init config` | `config_wizard.py` | 1212 | geht in `manifest` auf | — |
| `p2p` | `tcm_p2p_cli.py` | 2187 | bleibt im Terminal (F6) | eigene Oberfläche mit 68 Abfragen |

Gemeinsame Helfer (`cli_input`, `cli_printing`, `cli_oauth`) sind keine Werkzeuge und bleiben, solange sie jemand nutzt.

## 9. Dateien

| Datei | Inhalt |
|---|---|
| `cliAdapter/__init__.py` | Vertrag aus §2, `names()`, `load(name)` |
| `cliAdapter/guard.py` | Rechte, Bestätigung, Geheimnisse; eine Prüfung für alle Werkzeuge und Aufträge |
| `cliAdapter/tools/manifest.py`, `data.py`, `logs.py` | die drei nativen Werkzeuge |
| `cliAdapter/README.md` | Anleitung „Ein Werkzeug anbinden“ mit einem kleinen, geprüften Beispiel |

`manifest_cli.py`, `tb_data/cli.py` und `tb_logger/cli.py` bleiben als Text-Befehle bestehen. Das Werkzeug ruft für Unterbefehle
deren `main` auf und für die Seiten direkt die Bibliothek.

## 10. Abnahme

| Nr. | Prüfung |
|---|---|
| D1 | Eine neue Datei in `tools/` erscheint ohne weitere Änderung in `tb help`, Suche, „Werkzeuge“ und CLI-Studio |
| D2 | Eine defekte Datei verhindert weder `tb` noch ein anderes Werkzeug; der Grund ist sichtbar |
| D3 | `tb` ohne Benutzung eines Werkzeugs importiert keines |
| D4 | Alle Unterbefehle von `manifest`, `data` und `logs` liefern dieselbe Ausgabe und denselben Exit-Code wie vorher (ohne Startblock) |
| D5 | Manifest: ungültiger Wert schreibt nichts, Platzhalter bleiben, Text `123` bleibt Text, wo das Schema Text verlangt |
| D6 | Daten: anlegen, ändern, löschen gegen einen echten Speicher; gleichzeitige Änderung wird erkannt |
| D7 | Logger: neuer Eintrag eines anderen Prozesses erscheint in höchstens 2 s; 100 MB Log öffnen in unter 1 s |
| D8 | Kein Geheimnis in Auftragsdatei, Log oder Anzeige; `data export`, `generate-secret`, `rotate-minio` laufen nie im Hintergrund |
| D9 | Aktionen mit `admin` oder `confirm` werden auch ohne Bildschirm abgelehnt, wenn etwas fehlt |
| D10 | Eine Seite, die 5 s braucht, sperrt weder Tippen noch Esc |
| D11 | Der Vertrag enthält nichts von `prompt_toolkit`; dieselbe Seite lässt sich ohne Terminal als Text ausgeben |
