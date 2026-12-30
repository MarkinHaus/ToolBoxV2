# Isaa Systemwissen: Specs

> Source of Truth. Freigegeben am 29.12.2026, mit der Änderung an E2; E8 am selben Tag vom Owner bestätigt.

## 1. Ziel

Ein Agent kennt die ToolBox und kann damit Mods, Flows und FastTB-Apps bauen. Er lädt nur, was die Aufgabe braucht.

## 2. Entscheidungen

| Nr. | Entscheidung | Quelle |
|---|---|---|
| E1 | Der Schalter sitzt **am Agenten**, nicht im Manifest: `AgentConfig.system_knowledge: bool \| None`, durchgereicht nach `AgentModelData` | Owner |
| E2 | `None` = nie gewählt → **an** nur für `self`, **aus** für alle anderen, auch in icli und icli2. Wer es braucht, bekommt es dort, wo er gebaut wird: Die tb-admin-Flows (`tb_admin`, `cli_admin`, `icli_admin`) schalten es ein, solange dort noch niemand gewählt hat | Owner |
| E3 | Ein ausdrückliches An oder Aus gewinnt immer und übersteht den Neustart. Kein Zwangs-An beim Bau | folgt aus E1 |
| E4 | Umschalten geht von überall und für jeden Agenten, ohne Neubau (§3) | Owner |
| E5 | Aus = keine Kurzzeile, keine Anleitungen, keine Werkzeuge: 0 Tokens | Owner |
| E6 | Wissen in Stufen (§4). Volltext nie ungefragt | Owner |
| E7 | Isaa baut FastTB-Apps, hängt sie in die laufende UI ein und gibt den Link `/apps/<name>` zurück | Owner |
| E8 | Neues landet nur in `TB_HOME/mods` und `TB_HOME/flows`. Dort lädt sie die ToolBox wie die eigenen des Nutzers. Vorhandenes wird nie überschrieben | Owner, localUI E6 |
| E9 | Flows startet der Nutzer. Neue Mods werden erst nach seinem OK dauerhaft aktiv | Vorschlag |
| E10 | Sub-Agents dürfen nachschlagen, aber nichts anlegen oder einhängen | Vorschlag |

## 3. Der Schalter

Eine Stelle entscheidet und eine schaltet; alle Oberflächen rufen diese auf.

| Ort | Bedienung |
|---|---|
| Builder | `builder.with_system_knowledge(True \| False \| None)` |
| FlowAgent | `agent.system_knowledge` (lesen), `agent.set_system_knowledge(True \| False \| None)` (sofort wirksam, wird gespeichert) |
| Isaa-UI | Schalter in der Konfiguration jedes Agenten, über `PUT /api/agents/{name}/config` als Hot-Feld |
| icli | `/agent knowledge on\|off\|default [name]`, ohne Namen der aktive Agent |
| icli2 | `/set system_knowledge on\|off\|default` für den aktiven Agenten |

- Wirkt ab dem nächsten Lauf. Ein laufender Lauf behält seinen Stand, damit der feste Prompt-Anfang gleich bleibt.
- Noch nicht gebauter Agent: Die Änderung landet in seiner gespeicherten Konfiguration.
- Die fünf Flow-Werkzeuge der localUI, heute bei jedem Agenten registriert, hängen künftig an diesem Schalter. Andere Agenten haben sie nur nach dem Einschalten.

## 4. Wissensstufen

| Stufe | Inhalt | Wann | Ziel |
|---|---|---|---|
| 0 | Kurzzeile im festen Prompt-Teil | immer | ≤ 80 Tokens |
| 1 | Anleitung: `mod`, `flow`, `app`, `tb_way`, `system` | passende Aufgabe (Skill-System) oder `tb_guide` | ≤ 700 |
| 2 | Abschnitte aus Doku, Katalog, Mods und Flows | `tb_search` | ≤ 1.500 je Aufruf |
| 3 | ganze Seite oder Quellcode, nur lesbar | `tb_read` | seitenweise |

- Funktionen und Parameter kommen live aus dem Katalog, nie aus der Doku. Der Katalog lädt im Hintergrund.
- Suche: Titel und Pfad vor Text, Anleitungen vor Berichten, Deutsch und Englisch finden dasselbe.
- `docs/` wird im Paket mitgeliefert.

## 5. Werkzeuge

| Werkzeug | Tut |
|---|---|
| `tb_guide(topic)` · `tb_search(query, kind="")` · `tb_read(ref, page=1)` | nachschlagen |
| `create_mod(name, template, description)` · `check_mod(name)` | aus Vorlage anlegen; in eigenem Prozess laden und testen |
| `create_flow` · `edit_flow` · `get_flow` · `list_flows` · `search_functions` | vorhanden |
| `publish_app(name)` · `unpublish_app(name)` | prüfen, einhängen, Link zurück; aushängen |

## 6. Apps in der laufenden UI

| Punkt | Regel |
|---|---|
| Pfade | Alles liegt unter `/apps/<name>/`: Seiten, API, statische Dateien, WebSockets. Neuer Modus von `FastTB.mount_app`, Standardverhalten unverändert |
| Vor dem Einhängen | Prüfung in eigenem Prozess: Import, GET-Seiten ohne Parameter, Fehlertext zurück an den Agenten |
| Neue Fassung | gleicher Link. Schlägt die Prüfung fehl, bleibt die alte aktiv |
| Neustart | gespeicherte Liste, die Apps kommen wieder. Eine kaputte wird übersprungen und gemeldet |
| Zugriff | nur vom eigenen Rechner |
| Anzeige | Liste „Apps“ links: öffnen, neu laden, entfernen |
| Grenze | Die App läuft im Prozess der UI mit deren Rechten. Die Prüfung findet Fehler, sie schützt nicht vor schädlichem Code |

## 7. Abnahme

| Prüfung | Erwartung |
|---|---|
| Schalter | `self` an, tb-admin über seinen Flow an, alle anderen aus (UI, icli, icli2); Aus bei `self` übersteht Neustart; Umschalten über alle Orte |
| Kosten | Smalltalk kostet nur Stufe 0; bei Aus ist der Prompt bytegleich wie ohne den Baustein |
| Suche | feste Fragen auf Deutsch und Englisch, richtige Seite unter den ersten drei |
| Aktualität | Test schlägt an, wenn eine Anleitung etwas nennt, das es nicht gibt |
| Praxis | Mod, Flow und App von echter Aufgabe bis zum Ergebnis; App mit eigener `/api/chats` stört die Isaa-UI nicht |

## 8. Lieferung

1. Schalter, Wissensstufen, Mods und Flows. 2. Apps. Je ein eigener Patch nach dem Patch der Isaa-UI.
