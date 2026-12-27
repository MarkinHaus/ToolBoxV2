# tb_com — Phase 3: Entscheidungen (offen)

Stand: 2026-12-27 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md). Jede Antwort wird zu einer E-Nummer und geht in Phase 4 nach `specs.md`.

## Entschieden

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | tb_com hält ZMQ und den Pub/Sub-Kanal | Owner, 27.12. |
| E2 | tb_com ist die Grundlage für tb_web; HTTP/WS für Browser bleibt tb_web | Owner, 27.12. + Start-Prompt |
| E3 | tb_com verbindet einzelne TB-Prozesse direkt und sicher, auch über Rechner hinweg | Owner, 27.12. |

## Block A — Kern (jetzt)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| A1 | Brauchen wir tb_com, und wie groß? | Bus wird gebraucht, ist aber lückenhaft (F1–F5). Zwischen Rechnern funktioniert nichts Allgemeines (F8, F12). tb_data wartet auf den Transport | a) nur Bus reparieren, Rechner per WireGuard/Tailscale · b) Bus + sichere Verbindung, dünn, NAT/Krypto aus fertiger Bibliothek · c) alles selbst, TCM fertig bauen | **b**: a erfüllt „einzelne Prozesse direkt“ nicht, c heißt Krypto und NAT dauerhaft selbst pflegen |
| A2 | Was muss v1 als Erstes beweisen? | Bus kommt in jedem Fall zuerst, er trägt tb_web | a) großen Datenstrom Rechner → Rechner · b) Aufgabe auf anderem Node ausführen · c) gemeinsamer Live-Zustand | **a**: tb_data liefert den Strom schon, und b und c brauchen dieselbe Verbindung |
| A3 | Was heißt „privat“ auf fremden Nodes? | Wer rechnet, sieht Klartext (P2 §3) | a) fremde Nodes speichern/leiten nur Verschlüsseltes, gerechnet wird nur auf vertrauten · b) je Aufgabe freigeben, was ein fremder Node sehen darf · c) nur eigene Nodes | **a** für v1: ein ehrliches Versprechen, das sich testen lässt; b kann folgen |
| A4 | Was heißt „instant collab“? | Text-Mischung wie Google Docs braucht eine CRDT-Bibliothek; Rest geht mit Pub/Sub + tb_data | a) Änderungen sofort sehen, je Eintrag gewinnt die neueste, Verlierer bleibt als Kopie (tb_data E26) · b) gleichzeitig im selben Text schreiben · c) nur Anwesenheit/Ereignisse | **a**: nutzt vorhandene Regeln; b später als eigener Baustein darüber |

### Vorschlag für den Zielsatz (gilt, wenn A1–A4 wie empfohlen)

> **tb_com lässt TB-Prozesse über eine API miteinander reden: auf demselben Rechner über ZMQ, zwischen Rechnern direkt und Ende-zu-Ende verschlüsselt. Kommt eine Nachricht nicht an, gibt es einen Fehler, nie Stille.**

Fertig ist v1, wenn (Zahlen in Phase 4):

1. Pub/Sub und gezielte Anfragen jeden Prozess erreichen, auch den Leader und auch nach Broker-Ausfall (F1–F3).
2. Zwei gekoppelte Rechner einen großen tb_data-Strom übertragen, nach Abbruch fortsetzen und Fremde abgewiesen werden.
3. tb_web auf tb_com läuft und D–H sowie J gelöscht sind.

## Danach

| Block | Fragen |
|---|---|
| B Verbindung | iroh oder ZMQ+CURVE (vorher NAT-Test auf zwei echten Rechnern) · wer betreibt das Relay · Adressen und Ebenen |
| C Sicherheit | Node-Schlüssel, Pairing, wer darf was aufrufen, Schutz des lokalen Busses (F4, F13) |
| D API | Namen aus deiner Rohfassung (`openchannel`, `connect`, `send` …), Zustellgarantie, Fehlertypen |
| E Arbeitsteilung | wer nimmt Aufgaben an, was bei Ausfall mitten in der Aufgabe |
| U Umstellung | Reihenfolge, was gelöscht wird, `tb p2p`, Instanz-Vertrag Server-Seite |
