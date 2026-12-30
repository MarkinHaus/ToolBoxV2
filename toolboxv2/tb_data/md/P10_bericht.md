# Phase 10 – Validierung im Betrieb: Bericht (Teil 1, Container)

Geprüfter Stand: P9-Branch `claude/nifty-rubin-72mi08` (`11f1f58`) = `master` (`5d46d98`) + Nachtrag. Fixes auf `claude/confident-gauss-j883pg`, für `master`: `patches/P10_master_nachzug.patch`.

**Ergebnis:** Die Umstellung trägt. Echte Worker haben zwei Fehler gezeigt, die P9-Tests nicht sahen, dazu drei übersehene Stellen. Alle behoben. Offen ist der Lauf auf deiner echten Instanz (§5).

## 1. Betrieb geprüft (echte Prozesse, eigener `TB_HOME`)

| Prüfung | Ergebnis |
|---|---|
| Frisches System, `tb workers start` + 2 HTTP-Worker | alle teilen **eine** `tb_data.db`, keine Altspeicher angelegt |
| Login über Prozesse: Code im CLI, einlösen an A, prüfen an B und Live-UI, abmelden an B | überall sofort gültig bzw. ungültig |
| `kill -9` auf 3 schreibende Prozesse und alle Worker | 8 035 bestätigte Schreibvorgänge, 0 verloren, `integrity_check` ok |
| Upgrade: Altsystem mit altem Code (30 Nutzer, Mount, Warteliste, Widget, Blob, strict-Manifest) | nach `migrate --manifest` + `migrate` alles da, zweiter Lauf importiert nichts doppelt |
| Canvas-Daten aus dem alten CB-Cache | werden importiert und gefunden |
| Nutzerdaten-Mods über den Adapter: Kurse, WidgetsProvider, `scoped_storage` | schreiben, Neustart, lesen ok |

## 2. Gefunden und behoben (Tests zuerst rot: `test_p10_betrieb.py`)

| # | Fund | Wirkung | Fix |
|---|---|---|---|
| B1 | Einmal-Codes wurden gelesen, dann gelöscht (Magic-Link, Geräte-Code, OAuth-State, Passkey-Challenge). Schon vor P9 so | ein Code gab bei 8 gleichzeitigen Versuchen 7–8 Logins, über echte Worker 2 | `_db_take`: wer löscht, hat gewonnen (eine Transaktion). Danach 6 × 16 Versuche: immer 1 |
| B2 | `FileHandler`, Session, CLI-Login, `scoped_storage` lasen die App-ID aus `last-app-prefix.txt` | `tb -n debug` lenkte eine laufende Instanz auf eine andere Datenbank um | `running_app_id()`: die laufende App bestimmt |
| B3 | Canvas und `clear_db` riefen gelöschte DB-API (`mode`, `edit_cli`, `data_base`) | jeder Canvas-Zugriff: `AttributeError` | Aufrufe entfernt (auch UltimateTTT, dort schon vor P9 kaputt) |
| B4 | `test_01b_file_handler` prüfte ein entferntes Attribut | 9 rote Subtests; ohne Subtest-Plugin unsichtbar, darum „neu rot 0“ im P9-Bericht | 2 Zeilen entfernt, Rundlauf bleibt geprüft |
| B5 | `UPGRADE.md`: „App läuft mit Schema-Defaults“ | falsch: mit altem strict-Manifest bricht jeder Datenzugriff ab | korrigiert, dazu Reihenfolge auf einem Server und Canvas |
| B6 | `test_whatsapp_documents…` braucht optionale Pakete | rot ohne google-auth/python-dateutil | wird dann übersprungen |

## 3. `master` ist nicht vollständig

Der Code stimmt, aber es fehlen: Specs §17/§18 (Source of Truth, E41–E45), Migrationstabelle in `test_migrate.py`, Fixtures (`.data/`, `.config/`) und ihre `.gitignore`-Ausnahme, der Nachtrag. Folge: 21 rote Migrations-Tests. `patches/P10_master_nachzug.patch` bringt alles nach.

## 4. Tests

| Lauf | Ergebnis |
|---|---|
| `data` | 193 grün |
| `manifest` | 147 grün |
| Volllauf gegen Baseline Phase 8 | neu rot nur B4 (behoben) und ein flackernder Test (Q1, behoben) |

## 5. Checkliste für die echte Instanz

- [ ] Sicherung von `TB_HOME` und `~/.tb_server_cache`
- [ ] `UPGRADE.md`, Abschnitt „Reihenfolge auf einem Server“; `tb data status` nach der Migration
- [ ] War der Server im CB-Modus mit MinIO: `tb data migrate --from-minio --dry-run`, Zahl der Werte ansehen, dann ohne `--dry-run`
- [ ] Login Web (OAuth/Magic-Link/Passkey), `tb login`, Admin-Dashboard, Container starten
- [ ] Canvas, FileWidget, Widgets öffnen: alte Inhalte da?
- [ ] LiveSync mit externem MinIO, `tb-registry` mit `REGISTRY_MINIO_ENDPOINT`
- [ ] Tauri-Installer bauen

Im Container nicht prüfbar: OAuth/Passkey mit echten Anbietern, Docker, LiveSync, Tauri.

## 6. Entscheidungen (Owner, 2026-12-22: alle Empfehlungen übernommen)

| # | Frage | Entscheidung |
|---|---|---|
| Q1 | `test_poller_reports_latest_version_per_key` (eingefroren) flackert unter Last: Fällt eine Abfrage zwischen Set und Delete, sind zwei Events nach §8 richtig, der Test verlangt eins | umgesetzt: letztes Event ist `delete`, kein Event doppelt (specs §19 T7) |
| Q2 | E-Mail steht als Key-Name lesbar in der DB (`AUTH_USER_EMAIL::…`, P9 F1) | Index-Key hashen, beim CloudM-Umbau (§19 C1) |
| Q3 | Specs-Nachtrag §19: `router.py`, `legacy_value`, neue Namensräume (P9 Q3), `running_app_id` | umgesetzt |
| Q4 | Alte lokale UserDataAPI-Dateien (P9 Q2) | so lassen bis CloudM-Umbau (§19 C2) |

## 7. Paket A: Grenzen und Leistung (2026-12-27/28, `test_p10_limits.py`, Specs §19.4)

Gemessen im Container (4 Kerne, ext4). Stand `master` `aae13ca` ist eingearbeitet.

| Fund | vorher | jetzt |
|---|---|---|
| Offene Dateien nach beendeten Threads | +2 je Thread, bei Limit 1024 Abbruch nach 510 | keine, 2 000 Threads ok |
| Lesen, während ein großer Wert ersetzt wird (10 s Dauerlast) | 8 Fehler auf 8 700 | 0 auf 8 700 |
| `get` 100 MB / 500 MB | 0,8 s / 20 s | 0,15 s / 0,75 s |
| `list("X::")`, 1 Treffer unter 100 000 Keys | 20 ms | 0,02 ms |
| `DB.get(<Key>)` im Adapter bei 100 000 Nutzern | 18 ms | 0,5 ms |
| Andere Schreiber warten bei `set` mit 1 GB | 2,2 s | 0,2 s |
| FileWidget-Download, 200 MB über HTTP | ganze Datei plus base64 im RAM | in Stücken, +24 MB RAM |

`DB.get` brauchte keine eigene Suche nach dem exakten Key: die Index-Suche reicht, die Präfix-Bedeutung bleibt unverändert.

Paket B (`scan`, Import, Token-Sperrliste) kommt mit dem CloudM-Umbau: Specs §19.3 C4–C6.

Tests: `data` 213 und `manifest` 147 grün. `core`, `mini`, `web`, `clis`, `container`, `localui`: nichts neu rot gegenüber `master` `aae13ca`. Patch für `master`: `patches/P10_paketA.patch` (mit `git apply` einspielen, er enthält Binärdateien).

**`master`:** Zwei Fixtures sind dort 0 Byte groß (`evil/blobs.db`, `srv1/offline.db`). Dieser Branch hat die richtigen Dateien.

## 8. Echte Instanz (Windows, 2026-12-29)

`tb data status`: 2 807 Änderungen, 10 Namensräume, 0 Konflikte. Keine Auffälligkeit in der Datenbank.

| Fund | Fix |
|---|---|
| `migrate` ließ Quellen mit unlesbaren Dateien offen und importierte bei **jedem** Lauf ihre lesbaren Werte neu: neuere Einstellungen wurden zurückgesetzt, gelöschte kamen wieder | Specs §19.5 M1, `test_p10_migrate.py` (vorher 3 von 5 rot) |

Zusammenspiel mit tb_com: [`tb_core/00_bereitschaft.md`](../../../docs/devdocs/tb_way/tb_core/00_bereitschaft.md).

## 9. Funde außerhalb (nicht behoben)

| # | Fund |
|---|---|
| F1 | WidgetsProvider `remove_sto_name` löscht den Inhalt, scheitert dann am Namen (`get` liefert Liste in Liste). Schon vor P9 |
| F2 | TruthSeeker speichert den Sitzungsstand (Guthaben) als Pickle; `get_db` ruft `edit_cli("LD")`, das schon im alten Code scheiterte. Speichern ging dort nie |
| F3 | Der 6-stellige Geräte-Code (`verify_device_invite`) wird im Code ohne Begrenzung der Versuche geprüft. nginx begrenzt Anfragen je IP; ohne nginx gibt es keine Grenze |
