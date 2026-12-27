# tb_com — Phase 2: Analyse

Stand: `9dc0b50` · 2026-12-27 · Grundlage: [`P1_bestand.md`](P1_bestand.md). Zweck: Fakten für Phase 3.
✔ = hier ausgeführt · ◆ = im Code gelesen

## 1. Kernaussage

Der Bus **auf einem Rechner** trägt (ZMQ, schnell, wird überall benutzt), hat aber Zustellungslücken. **Zwischen Rechnern** gibt es keinen allgemeinen Weg, der funktioniert: TCM verbindet nicht, der Daemon weist Fremde immer ab, der Rest hat keine Aufrufer. Es geht also um **einen** funktionierenden Weg statt fünf angefangener.

## 2. Befunde

### Bus (bleibt, muss repariert werden)

| # | Befund | Beleg |
|---|---|---|
| F1 | **Der Leader ist taub:** Was ein Follower veröffentlicht, erreicht Handler im Leader-Prozess nicht (außer `WORKER_*`) | ✔ A veröffentlicht an `*` → nur B empfängt; Gegenprobe Leader → A und B |
| F2 | **Nach Ausfall des Broker-Prozesses ist eine Richtung zum Browser tot.** Der WS-Worker wird Leader und bekommt kein `WS_SEND` mehr, ohne Fehlermeldung | ✔ 2 von 2 Läufen |
| F3 | RPC erreicht **immer nur den Leader**, `target` wird ignoriert: Aufruf an B, Antwort von L. Der Leader selbst kann nicht aufrufen | ✔ |
| F4 | RPC prüft `cluster_secret` nicht. Das Secret steht im Payload jeder Nachricht, wer mithört, kennt es | ✔ |
| F5 | `InterfaceRegistry.register_sub` meldet `True`, der Callback kommt **nie** an (als Filter übergeben, Zeile 159) → Minu-Task-Stream bleibt leer | ✔ 0 Treffer |
| F6 | Feste Ports 5555–5558: zwei TB-Instanzen auf einem Rechner landen ungewollt auf demselben Bus | ◆ |
| F7 | Payload nur JSON, große Daten müssten als Text hinein | ◆ `Event.to_bytes` |

### Zwischen Rechnern

| # | Befund | Beleg |
|---|---|---|
| F8 | **TCM verbindet nicht**, auch nicht auf demselben Rechner: Das Relay erreicht den Ziel-Peer nicht, Abbruch nach 10 s | ✔ gebaut, Relay + 2 Peers |
| F9 | TCM auch danach nicht nutzbar: Jeder Peer leitet den Schlüssel aus **seiner eigenen** `peer_id` ab, beide Seiten hätten also verschiedene. Und wer das Relay-Passwort kennt, kann jeden Schlüssel berechnen | ◆ `main.rs` `shared_key` |
| F10 | TCM-Rückfall über das Relay ist nicht gebaut („Fallback nicht implementiert“) | ◆ |
| F11 | `tb p2p`-Chat und -Datei schreiben nur **lokale Dateien** (`_save_message`), nichts geht ins Netz. Nur Voice öffnet einen Socket | ◆ |
| F12 | **Daemon von außen unerreichbar:** Geprüft wird schon die Verbindungsmeldung, bevor der Key gelesen ist. Auch der **richtige** Key wird abgewiesen | ✔ |
| F13 | Daemon lokal: jede Verbindung von 127.0.0.1 darf **ohne Key jede** App-Methode aufrufen, also auch andere Benutzer desselben Rechners | ✔ |
| F14 | Daemon-Antwortzeit **8–9 s** (Schleife schläft 10 s im Leerlauf). Der Bus braucht 0,3 ms | ✔ |
| F15 | `eval()` auf Verbindungsdaten und Event-Quellen im Mod EventManager | ◆ `module.py:388,402,618` |
| F16 | Obsidian-Sync: Ohne Token wird jeder Client als „authenticated“ angenommen, Bind `0.0.0.0` | ◆ `sync_service.py:409` |

## 3. Was der Auftrag braucht und was da ist

| Wunsch | Bestand | Lücke |
|---|---|---|
| ZMQ + Pub/Sub halten | A | F1–F7 |
| Grundlage für tb_web | B nutzt A | tb_web braucht zugesicherte Zustellung, auch nach Failover |
| Direkte sichere Verbindung | H (Idee) | alles: Identität, Schlüssel, NAT, Rückfall |
| Große Daten teilen | tb_data liefert den verschlüsselten tar-Strom (E25), erwartet tb_com als Weg | Strom-Transport mit Fortsetzen |
| Zusammenarbeit in Echtzeit | tb_data `watch()`, `export(since)`, `import_` | nur der Weg zwischen den Rechnern (P3) |
| Arbeitsteilung | nichts (nur Queues innerhalb eines Prozesses) | alles |
| Rechner kennen einander | `tb_manifest.instances` | Server-Seite, Pairing |

**Grenze, die keine Technik löst:** Verschlüsselung schützt Daten **unterwegs und auf dem Relay**. Ein Node, der mit den Daten **rechnet**, sieht sie im Klartext. „Privat“ auf fremden Nodes heißt deshalb: Er speichert oder leitet nur Verschlüsseltes weiter, oder man vertraut ihm, oder man schickt ihm nur unkritische Teile.

## 4. Kandidaten für die Verbindung zwischen Rechnern

Gemessen hier, ein Rechner, zwei Prozesse, loopback. Das sind Vergleichswerte, keine Netzwerte.

| Kandidat | Umlauf (p50) | Durchsatz | Hinter NAT | Identität | Aufwand / Risiko |
|---|---|---|---|---|---|
| ZMQ ohne Schutz (heute) | 0,08 ms | 3 809 MiB/s | nein | keine | nur auf einem Rechner |
| **ZMQ + CURVE** | 0,11 ms | 1 136 MiB/s | nein, Port muss offen sein | Schlüsselpaar | schon in `pyzmq`, 0 neue Abhängigkeiten |
| **iroh 2.0** (QUIC) | 0,35 ms | 426 MiB/s | laut Projekt ja, mit Relay-Rückfall; hier **nicht** geprüft | Adresse = öffentlicher Schlüssel; falsche ID ✔ abgelehnt | Wheel für Win/Mac/Linux, 19 MB Bibliothek; Paket sagt „Alpha“, 1.0 → 2.0 in 6 Monaten |
| TCM reparieren | – | – | selbst bauen | selbst bauen | Krypto + NAT selbst pflegen, eigenes Rust-Binary je Plattform |
| WireGuard/Tailscale | – | – | ja | je Gerät | Installation außerhalb von TB, bei Tailscale Konto; nicht je Prozess |
| aiortc (WebRTC) | – | – | ja, eigener TURN nötig | Zertifikat | zieht `av` (Medien) mit, Python ≥ 3.11 |

**Lesart:** iroh deckt die TCM-Idee ab (direkt verbinden, sonst Relay, das nichts lesen kann), ohne dass wir Krypto und NAT selbst pflegen. Das Relay ist quelloffen (`iroh-relay`, MIT/Apache) und selbst betreibbar. Das Risiko ist das Tempo des Projekts; darum gehört es hinter eine kleine eigene Schnittstelle. Auswahl in Block B, vorher NAT-Test auf zwei echten Rechnern.

## 5. Was trägt, was fällt (Vorschlag)

| Bestand | Vorschlag |
|---|---|
| A `ZMQEventManager` | Kern übernehmen, F1–F7 beheben |
| B WS-Teil | bleibt tb_web, setzt auf tb_com auf |
| C `InterfaceRegistry` | geht in der Pub/Sub-API auf |
| D, E, F | ersetzen: Daemon/Proxy sprechen über den Bus |
| G, J, `ZMQEventBridge` | löschen (keine wirksamen Aufrufer) |
| H TCM + `tb p2p` | löschen; Relay-Idee lebt weiter |
| I LiveSync | tot (P3 E10), löschen. Vorher umhängen: Account-Sync (`data_api_sync`), icli-Shares, Dashboard |
| K Obsidian | nicht tb_com; F16 separat melden |

In Phase 8 können rund **6 700 Zeilen** entfallen (D–H, J), mit LiveSync zusammen rund **12 700**.

## 6. Skizze Zielbild (nicht entschieden)

```
 darüber      tb_web (HTTP/WS)    tb_data (Strom, watch)    isaa / Mods
                     \                   |                    /
 tb_com API   publish/subscribe · request(ziel) · stream(ziel) · [aufgabe verteilen]
              ── gleiche API, das Ziel entscheidet über den Weg ──
 Wege         Bus: ZMQ, ein Rechner      Link: verschlüsselt, Rechner ↔ Rechner
 Wer bin ich  tb_manifest.instances + Schlüsselpaar je Node, Pairing einmalig
```
