# tb_com — Phase 3: Entscheidungen (offen)

Stand: 2026-12-27 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md). Jede Antwort wird zu einer E-Nummer und geht in Phase 4 nach `specs.md`.

## Entschieden

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | tb_com hält ZMQ und den Pub/Sub-Kanal | Owner, 27.12. |
| E2 | tb_com ist die Grundlage für tb_web; HTTP/WS für Browser bleibt tb_web | Owner, 27.12. + Start-Prompt |
| E3 | tb_com verbindet einzelne TB-Prozesse direkt und sicher, auch über Rechner hinweg | Owner, 27.12. |
| E4 | tb_com wird gebaut, **dünn**: Bus reparieren + eine sichere direkte Verbindung. Verschlüsselung und NAT kommen aus einer fertigen Bibliothek. TCM und die alten Wege fallen weg (P2 §5) | A1, 27.12. |
| E5 | Zwischen Rechnern beweisen wir zuerst **große Daten (A)** und **gemeinsamen Live-Zustand (C)**. Arbeitsteilung (B) ist von Anfang an im Entwurf vorgesehen | A2, 27.12. |
| E6 | Rechte für A, B und C laufen zuerst über einen **einfachen Platzhalter: sicher geprüfte Token**. Später bindet CloudM (User-/Login-Update) sie an einen Benutzer. tb_com kennt selbst keine Benutzer | A2, 27.12. |
| E7 | Fremde Nodes bleiben **blind**: Sie speichern oder leiten nur Verschlüsseltes. Gerechnet wird nur auf eigenen oder ausdrücklich vertrauten Nodes | A3, 27.12. |
| E8 | „Instant collab“ = Änderungen sofort sehen, nichts wird gemischt, der Verlierer bleibt als Kopie. Keine CRDT-Bibliothek | A4, 27.12. |
| E9 | Grundlage der Regeln für C ist LiveSync; Abweichungen gehen wir einzeln durch (Block R) | A2, 27.12. |

## Zielsatz (folgt aus E1–E8)

> **tb_com lässt TB-Prozesse über eine API miteinander reden: auf demselben Rechner über ZMQ, zwischen Rechnern direkt und Ende-zu-Ende verschlüsselt. Kommt eine Nachricht nicht an, gibt es einen Fehler, nie Stille.**

Fertig ist v1, wenn (Zahlen in Phase 4):

1. Pub/Sub und gezielte Anfragen jeden Prozess erreichen, auch den Leader und auch nach Broker-Ausfall (F1–F3).
2. Zwei gekoppelte Rechner einen großen tb_data-Strom übertragen, nach Abbruch fortsetzen und Fremde abgewiesen werden.
3. Zwei Rechner einen gemeinsamen Zustand sehen; gleichzeitige Änderungen verlieren nichts (Block R).
4. tb_web auf tb_com läuft und D–H sowie J gelöscht sind.

## Block R — Regeln für den gemeinsamen Zustand (jetzt)

Quelle ist der **Code** von LiveSync. `docs-developer.html` und `docs-user.html` beschreiben noch das alte Verhalten (Merge-Marker für `.md`), `conflict.py` hat es abgeschafft.

| # | Regel | LiveSync heute | tb_data heute | Vorschlag tb_com |
|---|---|---|---|---|
| R1 | Wer führt? | ein Server je Share | eine haltende Instanz (E11, E13) | **ein haltender Node je gemeinsamem Bereich** |
| R2 | Wann ist es ein Konflikt? | Der Absender nennt die Fassung, auf der er aufbaut. Passt sie nicht zum Stand des Servers → Konflikt | beide Seiten seit letztem Abgleich geändert | wie LiveSync |
| R3 | Wer gewinnt? | **wer zuletzt beim Server ankommt** | **die neuere Uhrzeit** (E31) | **offen, s. u.** |
| R4 | Verlierer | Kopie `<name>.conflict.<gerät>.<zeit>`, wird nicht verteilt | gleiche Regel (E26) | übernehmen |
| R5 | Löschen gegen Ändern | **Löschen gewinnt immer, ohne Prüfung** (`server.py`, `_process_file_deleted`) | Löschung ist ein Eintrag mit Zeit (E27) | **offen, s. u.** |
| R6 | Halter nicht erreichbar | lokal weiterarbeiten, beim Verbinden abgleichen, Offline-Änderung wird nie still überschrieben | Import mit Konfliktregel | übernehmen |

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| R3 | Wer gewinnt, wenn zwei gleichzeitig ändern? | a) Reihenfolge beim Halter · b) neuere Uhrzeit | **a**: Eine falsch gehende Uhr kann nicht gewinnen, alle sehen dieselbe Reihenfolge. Die Uhrzeit-Regel bleibt für Paket-Importe ohne Halter |
| R5 | Einer löscht, der andere ändert | a) Änderung gewinnt · b) Löschen gewinnt, Änderung bleibt als Kopie · c) wie LiveSync, ohne Prüfung | **a**: Wer löscht, kannte die neue Fassung nicht. Noch einmal löschen ist einfach |
| T1 | Wie sieht der Token-Platzhalter aus? | a) Einladung: zeitlich begrenzt, einmal gültig, enthält die Rechte (A/B/C, welcher Bereich). Danach weist sich der Node mit seinem eigenen Schlüssel aus, einzeln widerrufbar · b) wie LiveSync: ein signiertes Token, das jeder Besitzer bis zum Ablauf nutzt | **a**: Ein abgefangenes, verbrauchtes Token ist wertlos, und CloudM muss später nur Node-Schlüssel → Benutzer zuordnen |
| T2 | Kommt B (Arbeitsteilung) schon in v1? | a) nur vorgesehen: Recht im Token + gezielte Anfrage vorhanden, Verteilung folgt nach dem CloudM-Update · b) einfach mitbauen: Aufgabe an einen bestimmten Node, nur freigegebene Funktionen | **a**: Fremden Code ausführen lassen ist das heikelste Recht |

## Danach

| Block | Fragen |
|---|---|
| B Verbindung | iroh oder ZMQ+CURVE (vorher NAT-Test auf zwei echten Rechnern) · wer betreibt das Relay · Adressen und Ebenen |
| C Sicherheit | Node-Schlüssel, Pairing (nach T1), wer darf was aufrufen, Schutz des lokalen Busses (F4, F13) |
| D API | Namen aus deiner Rohfassung (`openchannel`, `connect`, `send` …), Zustellgarantie, Fehlertypen |
| E Arbeitsteilung | wer nimmt Aufgaben an, was bei Ausfall mitten in der Aufgabe |
| U Umstellung | Reihenfolge, was gelöscht wird, `tb p2p`, Instanz-Vertrag Server-Seite |
