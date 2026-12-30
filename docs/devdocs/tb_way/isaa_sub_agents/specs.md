# OODA 2 – Specs: Sub-Agents auf V3, zuverlässig, mit konstantem Speicher

Grundlage: `OODA1_analyse.md` (B1–B15, L1–L4) und deine Antworten auf Q1–Q7.

## Entscheidungen

| Frage | Entscheidung |
|---|---|
| Lohnt page → V3? | Ja. Die 5 GB sind ein Leck im Lauf-Protokoll, nicht der Preis von V3 (Gegenprobe: 2.321 → 195 MB ohne Protokoll) |
| Ist „Protokollierung“ der Narrator? | Nein. Der Narrator hält einen Satz. Gemeint ist `observability.py`: Es merkte sich je Schritt den **kompletten Prompt**, im RAM und auf Disk |
| Messung | gleiche Stufen und Zeitfenster wie bisher, kein längerer Lauf |
| Standard-Engine | V3; page über das Manifest (`isaa.engine.sub_agent_engine`), optional über `ISAA_SUB_AGENT_ENGINE` oder `amd.sub_agent_engine` |

## Anforderungen

| Nr | Anforderung | Behebt | Prüfung |
|---|---|---|---|
| **E1** | Golden: Main-Agent-Prompts, Stream und geladenes Protokoll bleiben **identisch**, außer den Texten der Sub-Agent-Tools | – | `golden.py` alt/neu |
| **E2** | Protokoll: alle Schritte auf Disk, im RAM nur die letzten vollständig. Gilt für Main- und Sub-Agents | L1 | RAM je Lauf unabhängig von der Schrittzahl |
| **E3** | Protokoll auf Disk wächst linear: je Schritt nur neue Nachrichten. Alte Dateien bleiben lesbar | L1 | Dateigröße bei doppelter Schrittzahl ≤ 2,5-fach |
| **E4** | Laufende Protokolle anderer Agents werden nie gelöscht | L1 | 5 parallele Läufe, alle vollständig |
| **E5** | VFS-Änderungsliste: ältere Inhalte auf Disk, Revert geht weiter bis zum ersten Schritt | L1 | Revert nach 200 Schreibvorgängen |
| **E6** | V3 ist Standard, page per Schalter | Schalter | beide Wege |
| **E7** | Aufgabe bleibt über den ganzen Lauf im Prompt | B1 | Prompt in Schritt 25 |
| **E8** | Resume macht echte neue Schritte im alten Kontext, auch mit `wait=false` | B2 | Anzahl LLM-Aufrufe |
| **E9** | `wait_for`-Zeitlimit beendet nur das Warten | B3 | Sub liefert danach |
| **E10** | API-Fehler oder leere Antwort: 3 Versuche mit wachsender Pause, dann `paused` mit Grund, fortsetzbar | B4, B8 | 1 Fehler → fertig, Dauerfehler → pausiert → Resume → fertig |
| **E11** | Jedes Ende liefert Antworttext oder Teilergebnis, Dateien und Grund | B5–B7 | Text der Tool-Antwort |
| **E12** | Verlauf und Zusammenfassung jedes Subs sind für den Main als Read-only-Dateien im VFS lesbar | B9 | `vfs_shell cat` durch den Main |
| **E13** | Der Agent erfährt das: in den Tool-Beschreibungen und in **jeder** Endmeldung (Erfolg, Limit, Pause, Fehler, läuft noch) | Q5 | Textprüfung |
| **E14** | Subs lesen das ganze VFS des Mains, schreiben nur in ihren Ordner (alle Schreibwege, auch `..`) | B10 | je Schreibbefehl ein Versuch |
| **E15** | Geöffnete Dateien eines Subs erscheinen nicht im Prompt des Mains | B10 | Prompt-Vergleich |
| **E16** | Subs gehören zum Chat, der sie gestartet hat | B11 | zwei Chats |
| **E17** | Fertige Subs geben Session, Tools und Engine frei; fortsetzbare bleiben | B12 | Zähler nach dem Lauf |
| **E18** | Chunk-Warteschlange begrenzt, Endmeldungen gehen nicht verloren | B13 | Sub ohne Zuhörer |
| **E19** | Token-Zahl je Sub statt des ganzen Agents | B14 | gleiche Arbeit → gleiche Zahl |
| **E20** | Pfade in Texten stimmen (`/global/sub/…`) | B15 | Textprüfung |
| **E21** | V3 spart CPU ohne anderes Ergebnis: Modell-Limit, Vault-Einstellung und VFS-Baum werden nicht je Schritt neu berechnet | L2, L3 | Golden + Messung |

E7–E20 gelten für **beide** Engines.

## Lösung in Kürze

- **Protokoll:** Jeder Schritt geht wie bisher sofort auf Disk. Danach behält der RAM nur die letzten 3 Schritte ganz, ältere als kurze Zeile. Beim Laden wird alles wieder zusammengesetzt.
- **VFS der Subs:** eine Sicht auf das VFS des Mains statt einer Kopie je Sub. Eigene geöffnete Dateien, eigene Schreibregel.
- **Ein Ablauf für beide Engines** im `SubAgentManager`: starten, warten, fortsetzen, aufräumen.
- **Kontext-Dateien:** `/.sub/<id>/summary.md` und `history.jsonl` (beide Engines), dazu `/.sub/<id>/page/` (page: ihre Seiten).

## Nicht enthalten

Keine neuen Dateien im Produktcode, keine neuen Abhängigkeiten. 10.000 gleichzeitige Subs sind laut Q1 kein Kriterium.
