# OODA 10: Isaa Systemwissen, Teil 1 (Schalter, Wissen, Mods, Flows)

Patch: `patches/OODA10_isaa_systemwissen.patch`. Er baut auf `patches/OODA9_isaa_ui.patch` auf: erst 9, dann 10.

## 1. Ergebnis

| Was | Stand |
|---|---|
| Schalter am Builder und im FlowAgent, ohne Wahl nur bei `self` an | fertig |
| tb-admin-Flows (`toolbox_admin`, `minicli`, `icli_admin`) schalten für ihren Agenten ein, eine eigene Wahl bleibt | fertig |
| Flow-Werkzeuge hat nicht mehr jeder Agent, sondern nur, wer den Schalter an hat | fertig |
| Doku, TB way, Mods, Flows und Funktionen nachschlagen, Deutsch und Englisch | fertig |
| Mods anlegen, bearbeiten, in eigenem Prozess prüfen; Flows anlegen und ändern | fertig |
| Neues liegt in `TB_HOME/mods` und `TB_HOME/flows`; `tb -c` und `tb -m` starten es von dort | fertig, gemessen |
| FastTB-Apps in der laufenden UI | Teil 2 |

## 2. Umschalten

| Ort | Bedienung |
|---|---|
| Isaa-UI | Agent Config → Systemwissen der ToolBox: Standard, An, Aus |
| icli | `/agent knowledge on\|off\|default [name]` |
| icli2 | `/set system_knowledge on\|off\|default` |
| Code | `builder.with_system_knowledge(True)`, `agent.set_system_knowledge(True)`, `isaa.set_system_knowledge("name", True)` |

Es wirkt ab dem nächsten Lauf und übersteht den Neustart. `isaa.set_system_knowledge` geht auch bei noch nicht gebauten Agenten.

## 3. Was es an Kontext kostet

Erster Modellaufruf, Zeichen durch 4 geteilt (der genaue Tokenizer ist hier nicht ladbar).

| Lage | V3 | page |
|---|---|---|
| Aus | 0 | 0 |
| An, Aufgabe ohne Bezug zur ToolBox | ≈ 65 Tokens | ≈ 50 |
| An, „bau mir einen neuen Mod“ | ≈ 1.150 (Anleitung und Werkzeuge) | ≈ 50, die Anleitung folgt beim Nachschlagen |

Eine Suche liefert höchstens rund 1.000 Tokens und dauert etwa 20 ms. Der Index entsteht beim ersten Mal in 0,3 s.

## 4. Prüfung

| Prüfung | Ergebnis |
|---|---|
| isaa-Tests gegen master | neu rot: 0. Auf master sind 180 schon rot, hier dieselben |
| Golden-Aufnahme, Schalter aus | 56 Modellaufrufe und 108 Schritte gleich mit master |
| Neue Tests `test_system_knowledge.py` | grün, V3 und page |
| Gegenproben: 12 Stellen absichtlich kaputt gemacht | alle 12 rot |
| UI-Feld im Browser, Deutsch und Englisch | 20 von 20 |
| Gebautes Wheel mit isaa-Paket, außerhalb des Repos | Doku, Suche und alle Verweise der Anleitungen gehen |
| Echte Aufgabe mit echtem Sprachmodell | **nicht gelaufen**: hier ist kein Modell erreichbar. Der ganze Weg lief mit vorgegebenen Modellantworten |

Beim Prüfen gefunden und behoben: `check_mod` suchte neue Mods im falschen Ordner, und beim Ausschalten blieben vier Werkzeuge stehen.

## 5. Funde außerhalb

| Fund | Stand |
|---|---|
| Vorlage `async_service` des ModManagers erzeugte einen Mod, der nicht lädt | behoben, sonst hätte `create_mod` Defektes geliefert |
| `docs/devdocs/howto-create-mod.md` beschreibt Aufrufe, die es nicht gibt | offen, in der Suche abgewertet |
| Die ModManager-Vorlagen `workflow` und `minimal_flow` überschreiben `mods/requirements.txt` des Nutzers | offen; `create_mod` bietet beide nicht an |
| Andere Felder der Agent Config speichert die UI nur im Speicher; nach dem Neustart gilt wieder die Datei | offen |
| Im Quell-Checkout ohne gesetztes `TB_HOME` ist das Paket selbst `TB_HOME`. Neue Mods liegen dann im Repo, wie eigene auch | bekannt, so entschieden (localUI E6) |

## 6. Grenzen

- `check_mod` führt den Mod mit deinen Rechten aus. Es schützt Isaa vor Abstürzen, nicht vor schädlichem Code.
- Ein neuer Mod wird nicht bei jedem Start geladen. Das trägt Isaa erst nach deinem OK ins Manifest ein.
