# Start-Prompt: tb_com

> In eine neue Session kopieren. Ab „---“ ist das der Prompt. Sinnvoll erst nach tb_logger, weil tb_com dessen Logging nutzt.

---

Wir bauen `tb_com` als internes Paket der ToolBox, nach dem TB-Weg. Bevor du eine Zeile Code schreibst oder kopierst, lies:

1. `docs/devdocs/tb_way/AGENTS.md` und `README.md`: Ablauf, Gates, Regeln
2. `docs/devdocs/testing_guide.md`
3. `docs/devdocs/tb_way/tb_manifest/*`, vor allem die Instanzen (`com_address`, Leader/Follower, Remote-Vertrag)
4. die tb_way-Doku von `tb_logger`, sobald sie existiert

Führe mich erst durch die Entwicklung, bevor gebaut wird. Aufgabenbereiche, Funktionen und Vorgehen werden genau festgehalten, in einer Source of Truth (`tb_com/specs.md`).

## Ziel

`tb_com` ist ein eigenes uv-Paket in `toolboxv2/tb_com/`, aufgebaut wie `tb_manifest`:
- eigene `pyproject.toml`, gleiche Version wie toolboxv2
- uv-Workspace-Member, im toolboxv2-Wheel enthalten
- Import `toolboxv2.tb_com`
- Tests in `tb_com/tests/`

## Meine Rohfassung (`toolboxv2/tb_com/README.MD`, Grundlage für OODA 1)

> Eine Adresse, ein Relay, und sofortige Kommunikation: in-process, cross-process, im Netzwerk. Immer low latency.
>
> API: `get_adress(level=)` (0–3: 0=local 1=global 2=network 3=process) · `openchannel(own_adress, name, callback, hidden=bool)` · `closechannel(name)` · `connect(adress)` · `list_channels(adress)` · `list_connections()` · `send(name, data)` · `close(name or all)`

## Aufgabenbereich

| Gehört zu tb_com | Gehört **nicht** zu tb_com |
|---|---|
| Adressen, Kanäle, Verbindungen, Senden/Empfangen über alle Ebenen (Prozess, Rechner, Netz, global) | HTTP/WS-Server für Browser, nginx, FastTB (tb_web) |
| Relay für Teilnehmer, die sich nicht direkt erreichen | Datenhaltung, Sync, Verschlüsselung ruhender Daten (tb_data) |
| `com_address` für `tb_manifest.register_instance` liefern; Leader/Follower-Kommunikation | App-Objekt, Lebenszyklus der Mods (tb_core) |
| Server-Seite des Instanz-Vertrags aus `tb_manifest` (`POST /instances`, `DELETE /instances/{id}`), falls wir das in OODA 2 so entscheiden | Logging-Logik (nutzt tb_logger) |

## Pflicht: Kommunikation ist sicher

Jeder Punkt wird in OODA 2 entschieden und in OODA 3 getestet:

- Netzwerk und global nur verschlüsselt und authentisiert. Wie genau, entscheidet OODA 2 (Geräteschlüssel, Access-Code aus dem Manifest, mTLS …).
- Lokal und im Prozess ohne unnötigen Overhead, aber nur für berechtigte Teilnehmer.
- `hidden`-Kanäle tauchen in keiner Liste auf.
- Ist eine Gegenstelle nicht erreichbar, gibt es einen eigenen Fehlertyp. Nichts wird still verschluckt, es gibt keine Endlos-Retries.
- Latenz wird gemessen, nicht behauptet: Zielwerte je Ebene stehen in den Specs, OODA 5 misst sie.

## Bestand, den OODA 1 vollständig lesen muss

- `utils/workers/`: `event_manager.py` (ZMQ), `toolbox_integration.py` (`ZMQEventBridge`), `ws_bridge.py`, `ws_worker.py`, `interface_registry.py`, `server_worker.py`
- `utils/clis/tcm_p2p_cli.py`, `docs/devdocs/p2p_cli.md`
- `tb_manifest/instances.py` + `remote.py` (Client-Seite des Instanz-Vertrags)
- die Stubs `tb_com`, `tb_core`, `tb_web`, `tb_data` (Abgrenzung)

## Ablauf (OODA, jeder Schritt mit meiner Freigabe)

1. **OODA 1 – Analyse:** Ist-Zustand aller Kommunikationswege, Ports, Protokolle, Aufrufer, Dopplungen. Fragen an mich mit Optionen und Empfehlung. Mindestens diese:
   - Wie sind die Ebenen nummeriert und abgegrenzt? In der Rohfassung steht 3=process nach 2=network.
   - Welcher Transport gilt je Ebene?
   - Wer betreibt das Relay?
   - Was passiert mit ZMQ, P2P und `ws_bridge`?
   - Liefert tb_com die Server-Seite des Instanz-Vertrags?
2. **OODA 2 – Specs:** gemeinsam entscheiden. Ergebnis: `specs.md` mit Adressformat, API, Fehlertypen, Sicherheitsmodell, Lebenszyklus (Kanal öffnen → senden → schließen; Abbau beim App-Ende).
3. **OODA 3 – Tests** nach Testing-Guide, im Ordner `tb_com/tests/`:
   - echte Prozesse und Sockets auf freien Ports
   - Ideen übernehmen, **nicht abschreiben**
   - jede Prüfung mit Gegenprobe
   - Nach meiner Freigabe sind die Tests eingefroren. Ändern nur mit meinem ausdrücklichen OK.
4. **OODA 4 – Implementierung:** bis die Tests grün sind. Aufrufer umstellen, Altes löschen. Baseline-Vergleich: neu rot = 0.
5. **OODA 5 – Betrieb:**
   - Wheel, Installer, Docker
   - zwei Rechner bzw. Container über das Netz
   - Relay, gemessene Latenz
   - Bestandsnutzer
   - Zum Schluss die tb_way-Doku für tb_com (Aufbau, Entwickeln & Testen, Verwendung + Lebenszyklus) und Eintrag in `tb_way/README.md` + `AGENTS.md`.

## Arbeitsregeln

- Jeder Text, den ich prüfe, ist in 2–6 Minuten lesbar, auf den Punkt.
- Nach jedem OODA-Schritt bekomme ich eine anwendbare `.patch`-Datei. Prüfe sie vorher im sauberen Worktree.
- Validiere an jedem Zwischenpunkt, ohne Abkürzungen. Jede Prüfung bekommt eine Gegenprobe.
- Frag mich bei Unklarheiten, statt zu raten.
- Funde außerhalb des Auftrags meldest du, statt sie still zu beheben.
