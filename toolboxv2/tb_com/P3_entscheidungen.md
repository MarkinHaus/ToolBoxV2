# tb_com — Phase 3: Entscheidungen (offen)

Stand: 2026-12-27 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md). Jede Antwort wird zu einer E-Nummer und geht in Phase 4 nach `specs.md`.

## Entschieden

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | tb_com hält ZMQ und den Pub/Sub-Kanal | Owner, 27.12. |
| E2 | tb_com ist die Grundlage für tb_web; HTTP/WS für Browser bleibt tb_web | Owner, 27.12. + Start-Prompt |
| E3 | tb_com verbindet einzelne TB-Prozesse direkt und sicher, auch über Rechner hinweg | Owner, 27.12. |
| E4 | tb_com wird gebaut, **dünn**: Bus reparieren + eine sichere direkte Verbindung. Verschlüsselung kommt aus einer fertigen Bibliothek (NAT: siehe E16). TCM und die alten Wege fallen weg (P2 §5) | A1, 27.12. |
| E5 | Zwischen Rechnern beweisen wir zuerst **große Daten (A)** und **gemeinsamen Live-Zustand (C)**. Arbeitsteilung (B) ist von Anfang an im Entwurf vorgesehen | A2, 27.12. |
| E6 | Rechte für A, B und C laufen zuerst über einen **einfachen Platzhalter: sicher geprüfte Token**. Später bindet CloudM (User-/Login-Update) sie an einen Benutzer. tb_com kennt selbst keine Benutzer | A2, 27.12. |
| E7 | Fremde Nodes bleiben **blind**: Sie speichern oder leiten nur Verschlüsseltes. Gerechnet wird nur auf eigenen oder ausdrücklich vertrauten Nodes | A3, 27.12. |
| E8 | „Instant collab“ = Änderungen sofort sehen, nichts wird gemischt, der Verlierer bleibt als Kopie. Keine CRDT-Bibliothek | A4, 27.12. |
| E9 | ~~Grundlage der Regeln für C ist LiveSync~~ → überholt durch E10, E11 | A2, 27.12. |
| E10 | **LiveSync ist tot** und wird nicht weitergebaut (grundlegende Probleme). Es ist weder Vorlage noch Unterbau | Owner, 27.12. |
| E11 | **tb_com hat zwei Aufgaben: Transport und Zuteilung der Ausführung.** Welche Fassung gewinnt, Kopien, Löschungen: alles entscheidet tb_data mit seinen Regeln (dort E26, E27, E31). tb_com kennt keine Konflikte | R3 + Owner, 27.12. |
| E12 | Token-Platzhalter = **Einmal-Einladung**: kurz gültig, einmal nutzbar, enthält die Rechte (A/B/C, Bereich). Danach weist sich der Node mit eigenem Schlüssel aus und ist einzeln sperrbar. CloudM ordnet später Node-Schlüssel → Benutzer zu | T1, 27.12. |
| E13 | **Arbeitsteilung (B) kommt einfach in v1**: nur ausdrücklich freigegebene Funktionen, Recht aus dem Token. Wer den Node auswählt: E14 | T2, 27.12. |
| E14 | **Zuteilung nach Pub/Sub-Art:** Ein Prozess **meldet eine Funktion zur Ausführung an** und legt ihre Reichweite fest: `lokal` (dieser Rechner), `netzwerk` (lokales Netz) oder `global` (nur verbundene, vertraute Nodes). Anders als bei Pub/Sub führt genau **ein** angemeldeter Prozess eine Aufgabe aus | Z1, 27.12. |
| E15 | **Ausfall:** tb_com misst je Funktion die Laufzeit (Zeittabelle). Nach **1,7 × Standardzeit** fragt es den Status ab: Lebt der Node, lebt der Prozess, wie weit ist die Aufgabe? Ein klarer Fehler kommt erst, wenn der Node nicht erreichbar oder der Prozess tot ist. **Je Funktion wählbar:** nur Fehler oder automatisch wiederholen | B3, 27.12. |
| E16 | Verbindung zwischen Rechnern: **ZMQ mit CURVE und eigenes Relay**. Das Relay vermittelt die direkte Verbindung; klappt sie nicht, leitet es Verschlüsseltes weiter. Kein iroh | B1/B2, 27.12. |
| E17 | tb_data bleibt, wie es ist: Bei Löschen gegen Ändern gewinnt das Spätere, die Änderung bleibt als Kopie | R5, 27.12. |
| E18 | **Hängt eine Funktion** (Node und Prozess leben), bekommt der Aufrufer den Status und kann abbrechen. Je Funktion ist ein Höchstlimit möglich | H1, 28.12. |
| E19 | Ohne gemessene Zeit gilt ein **Startwert von 10 s**, bei der Anmeldung änderbar | H2, 28.12. |
| E20 | **Auch der lokale Bus läuft mit CURVE.** Der Schlüssel liegt in einer Datei, die nur der eigene Benutzer lesen kann | S1, 28.12. |
| E21 | Verpasste Pub/Sub-Nachrichten **verfallen**. Nach dem Verbinden gleicht tb_data über `since` ab; tb_com speichert nichts | D1, 28.12. |

## Zielsatz (folgt aus E1–E21)

> **tb_com transportiert Daten zwischen TB-Prozessen und teilt ihnen Arbeit zu, über eine API: auf demselben Rechner über ZMQ, zwischen Rechnern Ende-zu-Ende verschlüsselt, direkt wo es geht, sonst über das eigene Relay. Kommt eine Nachricht nicht an, gibt es einen Fehler, nie Stille.**

Fertig ist v1, wenn (Zahlen in Phase 4):

1. Pub/Sub und gezielte Anfragen jeden Prozess erreichen, auch den Leader und auch nach Broker-Ausfall (F1–F3).
2. Zwei gekoppelte Rechner einen großen tb_data-Strom übertragen, nach Abbruch fortsetzen und Fremde abgewiesen werden.
3. Zwei Rechner einen gemeinsamen Zustand sehen; gleichzeitige Änderungen verlieren nichts (tb_data-Regeln).
4. Ein Node eine freigegebene Funktion auf einem anderen ausführt; nicht freigegebene werden abgelehnt, und fällt der Node aus, kommt ein klarer Fehler (E15).
5. tb_web auf tb_com läuft und D–H sowie J gelöscht sind.

## So trägt tb_com die drei Fälle

| Fall | tb_com liefert | Der Rest kommt von |
|---|---|---|
| A große Daten | Strom zu einem Node, Fortsetzen nach Abbruch | tb_data `export` / `import_` |
| B Arbeitsteilung | Zuteilung an einen Prozess oder Node (E14), Prüfung der Freigabe, Ergebnis zurück | Mod-Funktionen der App |
| C Live-Zustand | „Bereich X hat sich geändert“ per Pub/Sub, dann Delta als Strom | tb_data `watch`, `export(since)`, `import_` |

**Geprüft (zwei echte tb_data-Speicher, ohne Netz):** Ein geänderter Eintrag bei 2 000 im Bestand = 10 KB Delta, Export + Import **1,9 ms** (p50). Beide Seiten endeten in allen drei Konfliktfällen gleich, keine Änderung ging verloren. C braucht damit **keine** eigene Logik in tb_com. Für Änderungen aus einem *anderen* Prozess kommt der tb_data-Abfragetakt dazu (Default 250 ms).

## Geprüft: trägt E16?

Nachgebaut im Container: zwei Nodes hinter je einem eigenen Router (Linux-NAT, eingehend gesperrt), dazwischen ein Relay. Das Test-Relay hat 26 Zeilen. ZMQ kann selbst nicht durch NAT; ein kleiner Verbinder öffnet den Weg und reicht ihn an ZMQ weiter.

| | normales NAT | schwieriges NAT (zufällige Ports) |
|---|---|---|
| ohne Vermittlung | nicht erreichbar | nicht erreichbar |
| mit Relay-Vermittlung | ✔ **direkt** | direkt geht nicht, ✔ **über das Relay** |
| Umlauf (64 Byte) | 0,21 ms | 0,26 ms |
| Durchsatz | 870 MiB/s | 540 MiB/s |
| fremder Node-Schlüssel | ✔ abgewiesen | ✔ abgewiesen |
| falscher Server-Schlüssel | ✔ abgewiesen | ✔ abgewiesen |
| Klartext auf dem Relay | kommt dort nicht vorbei | ✔ 0 Treffer in 200 MiB |

**Was das nicht zeigt:** Alles lief auf einem Rechner; die Zeiten gelten nicht für das Internet. Echte Router, Mobilfunk und Windows sind ungeprüft. Wie oft es dort direkt klappt, zeigt erst ein Test auf zwei echten Rechnern. Der Rückfall trägt, solange beide das Relay erreichen.

**Folgen für den Entwurf:**
- Im Test kam der Rückfall erst nach gut 4 s (so lange versuchte er es direkt). Besser: sofort über das Relay starten und auf direkt wechseln, sobald es klappt.
- Den Verbinder pflegen wir selbst. Das ist der Preis gegenüber iroh.
- Das Relay sieht, wer wann mit wem spricht. Es braucht selbst einen Zugangsschutz (Block C).

## Runde 5 — offen (letzte vor den Specs)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| N1 | Wer zählt bei Reichweite `netzwerk` dazu? | In einem WLAN hängen auch Gäste und fremde Geräte | a) nur gekoppelte Nodes, die gerade im selben Netz sind (nie über das Relay) · b) jedes Gerät im Netz | **a**: Nähe ist kein Ausweis |
| N2 | Wie heißen die Ebenen? | Rohfassung: 0 = local, 1 = global, 2 = network, 3 = process. Größer heißt dort nicht weiter | a) Namen `prozess < lokal < netzwerk < global` · b) die Zahlen behalten | **a**: E14 nutzt sie schon, Zahlen verwechselt man |
| U1 | Was wird aus `tb p2p`? | 2 187 Zeilen: Chat, Voice, Datei, Relay. TCM darunter verbindet nicht (F8) | a) kleines `tb com`: einladen, Nodes zeigen, sperren, Relay starten, Status · b) Chat und Voice neu auf tb_com | **a**: Chat und Voice können später als Mod darauf aufsetzen |
| U2 | Wann fällt LiveSync? | Tot (E10), aber Account-Sync, icli-Shares und Dashboard hängen noch daran | a) Phase 8 löscht D–H und J, LiveSync danach als eigener Auftrag · b) alles in Phase 8 | **a**: Anmeldung und Sync-Umbau gehören nicht in denselben Patch wie der Bus |

**Ohne Einspruch gilt für die Specs:**
- API-Namen aus deiner Rohfassung bleiben, `get_adress` wird `get_address`. Neu dazu: Funktion anmelden, Aufgabe starten, Strom senden.
- Aufgabenstatus beantwortet tb_com selbst, nicht die laufende Funktion. Sonst wirkt ein beschäftigter Prozess tot.
- Automatisch wiederholt wird nur, was bei der Anmeldung so markiert ist. Standard ist: nur Fehler.
- Die Server-Seite des Instanz-Vertrags (`POST /instances`) ist HTTP und gehört zu tb_web. tb_com liefert die `com_address`.
- Das Relay lässt nur Nodes herein, die es kennt (Schlüssel, einzeln sperrbar).

## Danach

Phase 4: `specs.md` mit Zielwerten, Adressformat, API, Fehlertypen und Sicherheitsmodell. Vor der Freigabe in Phase 9 steht der Test auf zwei echten Rechnern mit echten Routern.
