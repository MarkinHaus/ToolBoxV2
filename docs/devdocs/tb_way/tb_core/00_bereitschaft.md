# Sind tb_data und tb_com bereit für tb_core? (2026-12-29)

Lesezeit: 4 Minuten. Stand `master` `6a5f940`, gemessen im Container (Linux, 4 Kerne), jeder Node mit eigenen echten Prozessen und eigenem `TB_HOME`.

**Ergebnis: Ja, OODA 1 (Analyse) für tb_core kann beginnen.** Beide Bausteine erreichen ihr Ziel. O2 und O3 in §3 sollten entschieden sein, bevor tb_core geteilte Daten im Betrieb nutzt.

## 1. Ziel erreicht?

| Ziel | tb_data | tb_com |
|---|---|---|
| ersetzt die alten Bausteine | ja, in Betrieb | gebaut, **noch nicht angeschlossen** (Stand `6a5f940`; seit `cdff914` nutzt es `tb_web`, der alte Bus ist gelöscht) |
| verschlüsselt, ohne Klartext auf Platte bzw. Leitung | ja | ja |
| teilen und abgleichen | Export/Import | `share`, funktioniert mit tb_data zusammen |
| nur `tb_manifest` und `tb_logger` darunter | ja | ja, dazu tb_data in `share.py` |
| eigene Tests | 218 grün | 147 grün, 2 übersprungen |

## 2. Zusammen unter Last

| Prüfung | Ergebnis |
|---|---|
| eine Änderung, sichtbar auf dem anderen Node | 60 ms (Mitte), höchstens 63 ms, 100 von 100 (Ziel ≤ 1 s) |
| Dauerlast, 367 Änderungen/s, 10 s | Verzögerung 0,04 s, höchstens 0,07 s |
| Schub von 5 000 Keys | vollständig nach 2,4 s, davon 2,2 s Schreiben |
| Erstabgleich mit 20 000 Keys | 7,8 s |
| Datei mit 300 MB | 1,4 s, RAM-Spitze 68 MB beim Sender (vor dem Fix 667 MB) |
| 3 Nodes, je 300 Keys gleichzeitig | überall gleich nach 0,4 s, 0 Konflikte |
| 3 Nodes, 60-mal **derselbe** Key | überall gleich, 40 Konfliktkopien, danach Ruhe |
| 2 Nodes mit je 2 Prozessen, 160 Keys | gleich, 0 Konflikte, kein endloses Hin und Her |
| `kill -9` beim Empfänger mitten im Abgleich | vollständig nach Neustart, Datenbank heil, 0 Konflikte |
| 1 000 Aufgaben, jede ändert denselben Zähler | 721/s, Zähler genau 1 000 |
| Leerlauf mit `share` | rund 0,6 % einer CPU je Prozess |

## 3. Offen

| # | Fund | Folge | Empfehlung |
|---|---|---|---|
| O2 | War ein Gerät länger als `tombstone_days` (30) weg, kennt niemand mehr die Löschung | Gelöschtes bleibt dort stehen und **kommt zurück**, sobald es dort geändert wird | Regel festlegen: nach dieser Zeit lädt das Gerät neu, statt abzugleichen |
| O3 | Ein Key, den mehrere Nodes ständig ändern, erzeugt Konfliktkopien ohne Grenze | Zähler und Status wachsen | Kein Fehler, sondern Regel für tb_core: So etwas läuft als Aufgabe oder Kanal, nicht über `share` |
| O4 | Windows: tb_com braucht laut P7-Bericht 1,7–2,15 ms je Umlauf statt 1 ms | hier nicht prüfbar | reicht für tb_core, Zielwert dort entscheiden |
| O5 | zwei echte Rechner mit echten Routern | nur nachgebaut | vor dem ersten Teilen über das Internet |
| O6 | `tb --test manifest`: `test_tb_start_creates_no_backslash_entries` ist auf `master` rot, `tb manifest validate` legt `.info/pids` nicht mehr an | Test oder Start passt nicht mehr | in OODA 1 klären, der Start gehört zu tb_core |

**Behoben in `tb_com/share.py`:** Der Sender hielt das ganze Paket im RAM (O1). Und wer seine vorhandenen Daten als Zweiter teilte, meldete sie nicht: Der andere Node bekam sie erst mit der nächsten Änderung. Tests: `test_share_large.py`.

## 4. Grundregel: tb_* importiert nichts aus dem Altbestand

| Paket | Stand |
|---|---|
| `tb_manifest`, `tb_logger`, `tb_data`, `tb_com` | sauber, auch bei Importen innerhalb von Funktionen |
| `tb_web` | sauber, liegt unter `tb_core` |
| `tb_core` (localUI, localCLI, cliAdapter) | 31 verschiedene Importe aus `utils`, `mods` und Co. (vor `tb_web` 36). Sie stehen als Restliste im Test und dürfen nur weniger werden |

Wächter: `tests/test_core/test_tb_import_rule.py`.

**Eine Lücke bleibt:** `import toolboxv2` lädt selbst schon 32 Module aus dem Altbestand, weil `toolboxv2/__init__.py` `App`, `Style` und mehr sofort importiert. Wer `from toolboxv2 import tb_data` schreibt, lädt sie also mit.

## 5. Vorschlag für den Schnitt (Grundlage für OODA 1, nicht entschieden)

`toolbox.py`: 2 734 Zeilen, eine Klasse `App`. Zahlen zu den Aufrufern und die belegten Fehler: [OODA 1](../../../../toolboxv2/tb_core/OODA1_analyse.md).

| Schritt | Inhalt |
|---|---|
| 1 | `toolboxv2/__init__.py` lädt lazy. Danach sind die Bausteine wirklich frei vom Altbestand |
| 2 | `utils/system/types.py` (3 421 Zeilen) teilen. Nach tb_core: `Result`, `RequestData`, `MainToolType`, `AppType`. Heute importiert die Datei auch CLI und Worker |
| 3 | Kern von `App`: Register und Dekorator (`tb`, `export`), Mods laden und entladen, `run_any`/`a_run_any`, Hintergrundaufgaben, Beenden. Dazu `get_app`, `MainTool`, `code_paths`, `cache`, `Singleton` |
| 4 | Alte Namen (`toolboxv2.App`, `utils.toolbox`) bleiben als dünne Weiterleitung, bis alle Aufrufer umgestellt sind |

| Nicht nach tb_core | Wohin |
|---|---|
| `ws_send`, `ws_broadcast`, `_handle_ws_internal`, `web_context`, `run_http` | tb_web |
| Konfiguration über `FileHandler` | tb_data direkt |
| Bus, Ereignisse | tb_com (Phase 8) |
| `mkdocs.py` (3 806 Zeilen, heute bei jedem Start geladen), `Style.py` | bleiben in `utils`, Anbindung von außen |

`init_mod`, `wait_for_bg_tasks`, `run_local` und `_set_rust_ws_bridge` haben keinen direkten Aufrufer mehr (Aufrufe über `getattr` nicht geprüft).
