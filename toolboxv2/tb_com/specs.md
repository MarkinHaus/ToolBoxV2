# tb_com — Specs (Phase 4, ENTWURF, wartet auf Freigabe)

Stand: 2026-12-28 · Grundlage: `P1_bestand.md`, `P2_analyse.md`, `P3_entscheidungen.md` (E1–E25). Nach der Freigabe ist diese Datei die **Source of Truth**; Phase 5 schreibt genau dagegen Tests. Offen ist nur §14.

## 1. Auftrag in einem Satz

tb_com **transportiert** Daten zwischen TB-Prozessen und **teilt ihnen Arbeit zu**: auf einem Rechner und zwischen gekoppelten Rechnern, immer verschlüsselt, über eine API.

| Gehört zu tb_com | Gehört **nicht** zu tb_com |
|---|---|
| ZMQ-Bus, Kanäle (Pub/Sub), Ströme, Aufgaben | HTTP/WS für Browser, `POST /instances` (tb_web) |
| Nodes koppeln, sperren, Rechte je Node | Benutzer und Login (CloudM bindet später Node → Benutzer, E6) |
| direkte Verbindung und eigenes Relay | Speichern, Konfliktregeln, Löschregeln (tb_data, E11) |
| `tb com` | Chat, Voice (später als Mod, E24) |

## 2. Aufbau

```
Rechner 1                                     Rechner 2
 Prozess ─┐                                 ┌─ Prozess
 Prozess ─┼─ Vermittler ═══ Link ═══ Vermittler ─┼─ Prozess
 Prozess ─┘   (einer der Prozesse)          └─ Prozess
                    └────── Relay ──────┘   (stellt Kontakt her, Rückfall)
```

- **Ein Vermittler je `TB_HOME`**, ein ZMQ-Socket statt vier Ports. Er läuft als Thread in dem Prozess, der die Datei-Sperre `info_dir()/tb_com.lock` hält. Stirbt der Prozess, gibt das Betriebssystem die Sperre frei und der nächste übernimmt.
- Der Port ist zufällig und steht in `info_dir()/tb_com.port`. Zwei Instanzen mit eigenem `TB_HOME` stören sich dadurch nicht (F6).
- Der Vermittler führt nur flüchtige Listen (wer hört zu, wer bietet welche Funktion an). Nach einem Wechsel melden sich alle Prozesse neu an.
- **Links hält der Vermittler**, einen je Node. Ein Prozess spricht nie direkt mit einem fremden Rechner.

**Vorab geprüft** (3 Prozesse, CURVE, Loopback): hin und zurück über den Vermittler 0,31 ms (p50), Strom 523 MiB/s. Vermittler zweimal hart beendet: Nachfolger nach 5 ms, alles wieder erreichbar nach rund 110 ms. Der Vermittler sieht den Schlüssel des Absenders selbst; ein fremder Node kann sich nicht als lokaler Prozess ausgeben. Nur unter Linux geprüft.

## 3. Paket

`toolboxv2/tb_com/`, `pyproject.toml` Name `tb-com`, Version = toolboxv2, uv-Workspace-Member, Import `toolboxv2.tb_com`. Abhängigkeiten: stdlib, `pyzmq`, `toolboxv2.tb_manifest`, `toolboxv2.tb_logger`. `tb_data` nur lazy in `share.py`.

| Datei | Inhalt |
|---|---|
| `__init__.py` | Public API §4, lädt lazy |
| `hub.py` | Vermittler: Sperre, Weiterleiten, Rechte prüfen, Funktion zuteilen |
| `client.py` | Prozess-Seite: `Com`, Kanäle, Ströme, Wiederverbinden |
| `tasks.py` | Aufgaben, Zeittabelle, Status, Abbrechen (§6) |
| `nodes.py` | Schlüssel, Einladung, Rechte, `tb_com.json` (§7) |
| `link.py` | Weg zu einem Node: LAN, Relay, direkt (§8) |
| `relay.py` | der Relay-Dienst (§8) |
| `share.py` | Brücke zu tb_data für gemeinsamen Zustand (§9) |
| `settings.py`, `errors.py`, `cli.py` | §11, §10, §12 |

## 4. Public API

```python
from toolboxv2 import tb_com
com = tb_com.open(app_id)                      # verbindet, wird bei Bedarf Vermittler
com.openchannel("news", on_message)            # zuhören
com.send("news", {"text": "hallo"})            # an alle Zuhörer
com.register("render", render, reach="global") # Funktion anbieten
bild = com.run("render", {"id": 7}, reach="global").result()
```

| Aufruf | Verhalten |
|---|---|
| `open(app_id) -> Com` | einmal je Prozess und `TB_HOME`. Thread-sicher. Scheitert laut |
| `com.get_address(level="lokal")` | Adresse nach §5 |
| `com.openchannel(name, callback, *, reach="lokal", hidden=False)` | zuhören. `reach` = von wie weit Nachrichten angenommen werden. `hidden` = taucht in keiner Liste auf |
| `com.closechannel(name)` | aufhören |
| `com.send(name, data, *, to=None, reach="lokal") -> int` | an den Kanal. Rückgabe = Zahl der erreichten Prozesse; 0 ist kein Fehler. Mit `to=` an genau einen Empfänger: nicht zugestellt → `NotReachable` |
| `com.connect(address)` | Link zu einem gekoppelten Node jetzt aufbauen. Passiert sonst beim ersten Bedarf |
| `com.list_channels(address=None)`, `com.list_connections()` | ohne `hidden`. Verbindungen mit Weg: `lokal`, `lan`, `direkt`, `relay` |
| `com.register(name, fn, *, reach="lokal", expect_s=10, limit_s=None, parallel=1, retry=False)` | Funktion zur Ausführung anmelden (E14, §6) |
| `com.run(name, args=None, *, to=None, reach="lokal") -> Task` | Aufgabe starten (§6) |
| `com.send_stream(to, name, reader, *, offset=0)` / `com.on_stream(name, callback)` | große Daten in Stücken, ohne alles im RAM (§5) |
| `com.close(name=None)` | einen Kanal oder alles schließen. Alles auch per `atexit` |

`data` und `args` sind `bytes` oder JSON-Werte, nie pickle. Der Callback bekommt `Message(channel, data, sender, missed)`. `missed=True` heißt: Davor ging etwas verloren, bitte abgleichen (E21).

**Abweichung von der Rohfassung:** `openchannel` braucht kein `own_adress` mehr, denn jeder Prozess hat genau eine Adresse.

## 5. Adressen, Ebenen, Zustellung

Adresse = `tb://<node>/<prozess>`. `<node>` ist der öffentliche Schlüssel, `<prozess>` = `app_id.pid.zufall`. `tb://<node>` meint irgendeinen Prozess dort.

| Ebene | Reichweite | Weg |
|---|---|---|
| `prozess` | nur dieser Prozess | direkter Aufruf, kein ZMQ |
| `lokal` | alle Prozesse dieses `TB_HOME` | Vermittler |
| `netzwerk` | dazu gekoppelte Nodes, die im selben Netz direkt erreichbar sind | Link `lan` |
| `global` | dazu alle gekoppelten Nodes | Link `lan`, `direkt` oder `relay` |

Sender und Empfänger müssen **beide** die Ebene erlauben. Standard ist überall `lokal`: Ohne ausdrückliche Angabe verlässt nichts den Rechner.

| Art | Zusage |
|---|---|
| Kanal | höchstens einmal, je Absender in Reihenfolge. Ist ein Empfänger zu langsam (`queue`), verfällt die Nachricht für ihn und die nächste trägt `missed=True` |
| `send(to=…)` | bestätigt oder `NotReachable` |
| Strom | vollständig und in Reihenfolge, mit Prüfsumme (SHA-256). Abbruch → `StreamBroken` mit `offset` zum Fortsetzen. Stücke von 1 MiB, höchstens 8 unterwegs |
| Aufgabe | §6 |

Nachrichten über `max_message` (1 MiB) → `MessageTooLarge`, der Text verweist auf `send_stream`.

## 6. Aufgaben (E13–E15, E18, E19)

**Zuteilung:** Der Vermittler gibt die Aufgabe an **genau einen** angemeldeten Prozess: den mit den wenigsten laufenden Aufgaben, bei Gleichstand den näheren (`lokal` vor `netzwerk` vor `global`). Mit `to=` wählt der Aufrufer selbst. `parallel` begrenzt, wie viele gleichzeitig laufen; der Rest wartet beim ausführenden Prozess.

**Ablauf:** `wartet → läuft → fertig | fehler | abgebrochen`

| Lage | Was passiert |
|---|---|
| dauert länger als 1,7 × Standardzeit | tb_com holt den Status: Node da? Prozess da? Fortschritt? Steht in `task.status`, optional `task.on_status(cb)`. Danach nach jedem weiteren 1,7-fachen erneut. **Kein Fehler** |
| Prozess tot | `ProcessLost` |
| Node `dead_s` (10 s) nicht erreichbar | `NodeLost`: Ausgang unbekannt. Kommt der Node zurück, liefert `com.task(id)` das Ergebnis noch 10 min lang |
| `limit_s` überschritten | `TaskTimeout`, Aufgabe wird abgebrochen |
| Funktion wirft | `TaskFailed` mit Typ und Text, ohne Pfade und Traceback für fremde Nodes |
| niemand bietet sie an | `NoWorker`, sofort |
| `retry=True` und Prozess oder Node verloren | **einmal** automatisch neu, auf einem anderen, falls vorhanden. Nur für Funktionen, die man gefahrlos doppelt ausführen kann |

- **Standardzeit** = Median der letzten 20 erfolgreichen Läufe je Funktion und Node, gespeichert in `tb_com.json`. Bis zum ersten Lauf gilt `expect_s`.
- **Status kommt von tb_com, nicht von der Funktion.** Ob ein lokaler Prozess lebt, sagt das Betriebssystem (PID). Ein Prozess, der voll rechnet, gilt so nicht als tot.
- Nimmt `fn` einen Parameter `task`, kann sie `task.progress(0.4, "Text")` melden und `task.cancelled` prüfen.
- **Grenze beim Abbrechen:** `async`-Funktionen werden wirklich abgebrochen. Eine normale Funktion lässt sich in Python nicht von außen stoppen: Der Aufrufer ist sofort frei, der Platz erst, wenn sie endet oder `task.cancelled` beachtet.
- `Task`: `id`, `status`, `result(timeout=None)`, `cancel()`, auch `await task`.

## 7. Sicherheit (E6, E7, E12, E20, E22)

| Punkt | Regel |
|---|---|
| Node-Schlüssel | CURVE-Paar in `info_dir()/tb_com.key`, nur für den Benutzer lesbar. Datei kaputt oder zu offen → `ComKeyError` mit Behebung, nie still neu erzeugen |
| Lokal | auch CURVE. Zutritt nur mit dem eigenen Node-Schlüssel, also nur eigene Prozesse (behebt F4, F13) |
| Fremde Nodes | Zutritt nur mit bekanntem, nicht gesperrtem Schlüssel. Jede Nachricht wird im **empfangenden** Vermittler gegen die Rechte geprüft |
| Rechte je Node | `run` (Funktionsnamen), `channel` (Kanäle), `stream` (Strom-Namen); Muster mit `*` am Ende. Standard: **nichts** |
| Einladung | Text `tbc1-…`: Schlüssel und Adressen des Einladenden, Relay, Einmal-Geheimnis (32 Byte). Gilt 10 min, genau einmal. Rechte stehen beim Einladenden, nicht im Text, und sind so nicht fälschbar |
| Koppeln | `tb com join <text>`. Die Rechte gelten zuerst nur in eine Richtung: Der Einladende erlaubt dem Neuen etwas. Umgekehrt nur mit `--allow` beim Beitritt |
| Sperren | `tb com block <node>`: Link sofort zu, laufende Aufgaben abgebrochen, Schlüssel bleibt gesperrt |
| Blinde Nodes (E7) | bekommen tb_data-Pakete **ohne** Paket-Schlüssel, also nur Chiffretext. Rechnen dürfen nur Nodes, denen man Aufgaben schickt; die sehen die Argumente im Klartext |
| Protokoll | koppeln, sperren, abgewiesene Schlüssel und Rechte → Audit in tb_logger. Nie Inhalte, nie Geheimnisse |

`info_dir()/tb_com.json` (nur für den Benutzer lesbar): Nodes, Namen, Rechte, letzte Adressen, Zeittabelle. Nur der Vermittler schreibt.

## 8. Verbindung zwischen Rechnern (E16)

1. **LAN:** letzte bekannte Adresse direkt. Klappt nur, wenn die Gegenseite `listen: lan` gesetzt hat.
2. **Relay:** sofort benutzen, damit niemand wartet.
3. **Direkt:** im Hintergrund versuchen. Das Relay nennt beiden Seiten ihre öffentliche Adresse, beide öffnen gleichzeitig. Klappt es, läuft Neues direkt; begonnene Ströme gehen auf dem alten Weg zu Ende.

CURVE läuft auf allen drei Wegen zwischen den Nodes. Reißt der Link, wird mit wachsendem Abstand (1–30 s) neu verbunden; Aufrufer bekommen nach `dead_s` einen Fehler.

**Relay** (`tb com relay`): eigener kleiner Dienst, ein Port, ohne Datenhaltung außer der Liste erlaubter Schlüssel. Es lässt nur diese herein. Der erste Node wird am Relay freigegeben (`tb com relay allow <node>`); wer koppelt, meldet den neuen Node dort an. Es sieht, **wer wann mit wem und wie viel** spricht, nie den Inhalt.

## 9. So laufen die drei Fälle

| Fall | Ablauf |
|---|---|
| A große Daten | `store.export()` → `send_stream` → `store.import_()`. Paket-Schlüssel getrennt als Nachricht, nur an vertraute Nodes |
| B Arbeitsteilung | `register` auf dem einen, `run` auf dem anderen |
| C gemeinsamer Zustand | `tb_com.share(com, store, namespace, nodes)`: tb_data meldet eine Änderung → Kanal → Gegenseite holt `export(since)` → `import_`. Eigene Importe lösen keine neue Runde aus. Nach `missed` oder Wiederverbinden wird immer abgeglichen |

`share` ist nur Verdrahtung. Welche Fassung gewinnt, entscheidet allein tb_data (E11).

## 10. Fehlertypen

Alle erben von `ComError` und nennen die Behebung: `NotReachable`, `NodeLost`, `ProcessLost`, `NoWorker`, `TaskFailed`, `TaskTimeout`, `TaskCancelled`, `NotAllowed`, `InviteError`, `MessageTooLarge`, `StreamBroken`, `ComKeyError`, `ComClosed`.

Fehler in einem Callback → tb_logger, der Bus läuft weiter.

## 11. Manifest-Block `com:`

| Feld | Default | Bedeutung |
|---|---|---|
| `listen` | `local` | `lan` öffnet den Vermittler im eigenen Netz |
| `port` | `0` | 0 = zufällig. Feste Zahl für Firewall-Freigaben |
| `relay` | leer | `host:port` des eigenen Relays. Leer = kein Relay |
| `dead_s` | `10` | ab wann ein Node als nicht erreichbar gilt |
| `max_message` | `1 MiB` | größte Nachricht |
| `queue` | `1000` | Nachrichten je Empfänger, bevor sie verfallen |

`workers.zmq` (vier Ports, `cluster_secret`) entfällt in Phase 8. Alte Werte werden mit einer Warnung ignoriert, der Start scheitert daran nicht.

## 12. CLI `tb com`

`status` · `hub` · `invite [--run …] [--channel …] [--stream …]` · `join <text> [--allow …]` · `nodes` · `block <node>` · `relay [--port] | relay allow <node>`

`tb com` ohne Befehl öffnet im Terminal die Auswahlliste (`pick` aus `tb_core/localCLI/menu.py`): Nodes sehen, einladen, sperren. Im `tb`-Menü steht dafür der Eintrag „Nodes“. Die Seite liegt in `tb_core/localCLI`, damit tb_com nicht von tb_core abhängt.

## 13. Umstellung (Phase 8)

| Bestand | Ziel |
|---|---|
| `ZMQEventManager` | löschen; `server_worker`, `ws_worker`, `fast_tb*`, `tauri_integration`, Runner nutzen `Com` direkt |
| `ws_bridge`, `EventType.WS_*` | bleiben tb_web, laufen über Kanäle |
| Leader-Status, `SYS_RELINQUISH`, Topologie | Leader = Vermittler: `com.is_hub`, `com.release_hub()`, `com.status()` |
| `InterfaceRegistry` | Kanäle `ui.*`, F5 damit behoben |
| Daemon, Proxy, `SocketManager` | `register` / `run` |
| Mod `EventManager`, `brodcast`, `P2PRPC*`, `WebSocketManager`, `ZMQEventBridge` | löschen. `WhatsAppTb` vorher umhängen |
| `tcm/`, `tb p2p` | löschen, dafür `tb com` |
| `com_address` in `tb_manifest` | `com.get_address("global")` |
| LiveSync, Obsidian-Sync | unverändert (E25; F16 separat) |

Zu löschen sind rund 6 700 Zeilen (P2 §5), dazu der alte Bus.

## 14. Offen vor der Freigabe

| # | Frage | Empfehlung |
|---|---|---|
| Q1 | Wo läuft der Vermittler? a) Thread im ersten TB-Prozess · b) immer eigener Prozess | **a**: nichts Zusätzliches zu starten. Preis: Rechnet dieser Prozess ohne Pause, werden alle langsamer. Dafür gibt es `tb com hub` als eigenen Prozess, falls es stört |
| Q2 | Rechte beim Koppeln: a) nur in eine Richtung, zurück mit `--allow` · b) gleich für beide | **a**: Niemand gibt aus Versehen etwas frei |
| Q3 | Zielwerte §15 so richtig? | ja, sie sind lockerer als die Messungen aus §2, damit langsamere Rechner und Windows Luft haben |

## 15. Abnahme v1 (gemessen in Phase 7 und 9)

| Wert | Ziel |
|---|---|
| Nachricht hin und zurück, zwei Prozesse, ein Rechner | p50 ≤ 1 ms, p99 ≤ 5 ms |
| Strom 1 GiB, ein Rechner | ≥ 200 MiB/s, Speicherzuwachs ≤ 64 MiB |
| Vermittler hart beendet | alle wieder erreichbar ≤ 2 s, in **beide** Richtungen (F2) |
| 10 000 Nachrichten, 3 Prozesse, auch der Vermittler hört zu (F1) | alle an, in Reihenfolge |
| Strom im Link nach 50 % unterbrochen | setzt fort, Prüfsumme stimmt |
| Änderung in geteiltem Namensraum | sichtbar ≤ 1 s, ein Rechner mit zwei Nodes |
| zwei echte Rechner, echte Router | verbinden sich, sonst über das Relay (Phase 9, mit dir) |

## 16. Tests (Phase 5, `tb_com/tests/`, über `tb --test com`)

Echte Prozesse und Sockets, jede Prüfung mit Gegenprobe. Doubles nur für die Uhr.

| Datei | prüft |
|---|---|
| `test_hub.py` | F1–F3, Failover, zwei `TB_HOME`, Reihenfolge, `missed` |
| `test_channels.py` | §4/§5: Ebenen, `hidden`, `to=`, Größen, 0 Empfänger |
| `test_streams.py` | Prüfsumme, Fortsetzen, Speicher |
| `test_tasks.py` | jede Zeile aus §6, darunter: rechnender Prozess gilt nicht als tot |
| `test_security.py` | jede Zeile aus §7, darunter: fremder Schlüssel, fehlendes Recht, Einladung zweimal, abgelaufen |
| `test_link.py` | LAN, Relay, Wechsel auf direkt, Relay sieht keinen Klartext. NAT-Nachbau nur unter Linux mit Rechten, sonst sichtbar übersprungen |
| `test_share.py` | Fall C mit zwei tb_data-Speichern, Konflikt, Offline-Abgleich |
| `test_cli.py`, `test_settings.py`, `test_isolation.py` | §12, §11, §3 |
