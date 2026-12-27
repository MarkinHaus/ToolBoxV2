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
| E9 | ~~Grundlage der Regeln für C ist LiveSync~~ → überholt durch E10, E11 | A2, 27.12. |
| E10 | **LiveSync ist tot** und wird nicht weitergebaut (grundlegende Probleme). Es ist weder Vorlage noch Unterbau | Owner, 27.12. |
| E11 | **tb_com hat zwei Aufgaben: Transport und Zuteilung der Ausführung.** Welche Fassung gewinnt, Kopien, Löschungen: alles entscheidet tb_data mit seinen Regeln (dort E26, E27, E31). tb_com kennt keine Konflikte | R3 + Owner, 27.12. |
| E12 | Token-Platzhalter = **Einmal-Einladung**: kurz gültig, einmal nutzbar, enthält die Rechte (A/B/C, Bereich). Danach weist sich der Node mit eigenem Schlüssel aus und ist einzeln sperrbar. CloudM ordnet später Node-Schlüssel → Benutzer zu | T1, 27.12. |
| E13 | **Arbeitsteilung (B) kommt einfach in v1**: nur ausdrücklich freigegebene Funktionen, Recht aus dem Token. Wer den Node auswählt: Frage Z1 | T2, 27.12. |

## Zielsatz (folgt aus E1–E13)

> **tb_com transportiert Daten zwischen TB-Prozessen und teilt ihnen Arbeit zu, über eine API: auf demselben Rechner über ZMQ, zwischen Rechnern direkt und Ende-zu-Ende verschlüsselt. Kommt eine Nachricht nicht an, gibt es einen Fehler, nie Stille.**

Fertig ist v1, wenn (Zahlen in Phase 4):

1. Pub/Sub und gezielte Anfragen jeden Prozess erreichen, auch den Leader und auch nach Broker-Ausfall (F1–F3).
2. Zwei gekoppelte Rechner einen großen tb_data-Strom übertragen, nach Abbruch fortsetzen und Fremde abgewiesen werden.
3. Zwei Rechner einen gemeinsamen Zustand sehen; gleichzeitige Änderungen verlieren nichts (tb_data-Regeln).
4. Ein Node eine freigegebene Funktion auf einem anderen ausführt; nicht freigegebene werden abgelehnt.
5. tb_web auf tb_com läuft und D–H sowie J gelöscht sind.

## So trägt tb_com die drei Fälle

| Fall | tb_com liefert | Der Rest kommt von |
|---|---|---|
| A große Daten | Strom zu einem Node, Fortsetzen nach Abbruch | tb_data `export` / `import_` |
| B Arbeitsteilung | Zuteilung an einen Prozess oder Node (Z1), Prüfung der Freigabe, Ergebnis zurück | Mod-Funktionen der App |
| C Live-Zustand | „Bereich X hat sich geändert“ per Pub/Sub, dann Delta als Strom | tb_data `watch`, `export(since)`, `import_` |

**Geprüft (zwei echte tb_data-Speicher, ohne Netz):** Ein geänderter Eintrag bei 2 000 im Bestand = 10 KB Delta, Export + Import **1,9 ms** (p50). Beide Seiten endeten in allen drei Konfliktfällen gleich, keine Änderung ging verloren. C braucht damit **keine** eigene Logik in tb_com. Für Änderungen aus einem *anderen* Prozess kommt der tb_data-Abfragetakt dazu (Default 250 ms).

## Runde 3 — offen

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| R5 | Löschen gegen Ändern | Deine Wahl war „Änderung gewinnt“. tb_data macht es heute so: Das **Spätere** gewinnt. War das Löschen später, ist der Eintrag weg und die Änderung bleibt als Kopie (geprüft). Eine Änderung beträfe tb_data, dessen Specs und eingefrorene Tests | a) tb_data lassen · b) tb_data ändern | **a**: folgt E11, nichts geht verloren |
| B1 | Womit verbinden wir Rechner? | P2 §4 | a) iroh, hinter eigener kleiner Schnittstelle · b) ZMQ + CURVE | **a**, wenn der NAT-Test auf zwei echten Rechnern besteht; b ist der Rückfall |
| B2 | Wer betreibt das Relay? | nur nötig, wenn direkt nicht geht; es sieht nur Verschlüsseltes, aber wer wann mit wem spricht | a) eigener Server, Adresse im Manifest · b) öffentliche iroh-Relays · c) keins | **a** |
| Z1 | Wer wählt aus, wo eine Aufgabe läuft? | Gilt für Prozesse auf einem Rechner und für Nodes | a) beides: Aufrufer nennt ein Ziel, oder tb_com nimmt einen freien Prozess, der die Funktion anbietet · b) nur festes Ziel · c) mit Lastmessung (CPU, RAM, GPU) | **a**: „Zuteilung“ heißt, dass tb_com wählen kann. „Frei“ = wenigste laufende Aufgaben, ohne Messung |
| B3 | Node fällt mitten in einer Aufgabe aus | War sie schon ausgeführt? Das weiß der Absender nicht | a) Fehler „Ausgang unbekannt“, der Aufrufer entscheidet · b) automatisch wiederholen | **a**: Automatik kann doppelt ausführen (zwei Mails, zwei Buchungen) |

## Danach

| Block | Fragen |
|---|---|
| B Verbindung | NAT-Test auf zwei echten Rechnern · Adressen und Ebenen |
| C Sicherheit | Node-Schlüssel, Pairing (nach E12), wer darf was aufrufen, Schutz des lokalen Busses (F4, F13) |
| D API | Namen aus deiner Rohfassung (`openchannel`, `connect`, `send` …), Zustellgarantie, Fehlertypen |
| U Umstellung | Reihenfolge, was gelöscht wird, `tb p2p`, LiveSync (daran hängen noch Account-Sync, icli, Dashboard), Instanz-Vertrag Server-Seite |
