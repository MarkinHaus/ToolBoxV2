# tb_web — Phase 2: Analyse

Stand: `e9b4c80` · 2026-12-28 · Grundlage: [`P1_bestand.md`](P1_bestand.md). Zweck: Fakten für Phase 3. Kein Produktcode geändert.
✔ = hier ausgeführt · ◆ = im Code gelesen

**Phasen:** 1 Bestand · **▶ 2 Analyse** · 3 Entscheidungen (mit Owner) · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren

## 1. Kernaussage

Das Importverbot (V2) und tb_com (V3) lassen sich **zusammen** erfüllen: Der Web-Prozess hält nur Browser-Verbindungen und Anmeldung, die Mods laufen im App-Prozess, dazwischen liegt tb_com. Das ist hier mit einer echten Mod-Funktion gelaufen. Die Brücke ist nicht der Engpass, und mehrere Fehler aus Phase 1 (B2, B5, B6) entfallen durch den Aufbau. FastTB braucht den Umweg nicht: Es läuft in der App, die es benutzt.

## 2. Woher kommt das App-Objekt?

| Weg | So geht es | Dafür | Dagegen |
|---|---|---|---|
| **A** über tb_com | App-Prozess bietet `web.*` an, tb_web ruft auf | V2 und V3 erfüllt; Web-Prozess lädt keine Mods; ein Absturz trifft nur eine Seite; Zahl der Web-Prozesse frei | ein kleines Gegenstück muss im App-Prozess liegen, außerhalb von tb_web; +2,5 ms je Aufruf |
| **B** hineinreichen | `tb_web.serve(app)`; Typen nur als Protokoll | wenig Umbau; FastTB macht es schon (`app_instance`) | jeder HTTP-Worker lädt weiter alle Mods; `Result`/`RequestData` müssen nachgebildet oder mitgereicht werden; tb_com bliebe Nebensache |
| **C** erst `tb_core` | App, `Result`, `RequestData` ziehen nach `tb_core` | sauberste Endform, `tb_core/README` sieht es so vor | rund 6 850 Zeilen Kern und rund 260 importierende Dateien vor dem ersten Schritt an tb_web; `tb_core` nutzt selbst FastTB, also Kreisgefahr |

**Empfehlung: A für http_worker und ws_worker, B für FastTB.** C bleibt offen: Zieht der Kern später um, wechselt nur das Gegenstück seinen Ort.

## 3. Trägt tb_com die Last? ✔

4 Kerne, Loopback, Prozesse auf demselben Rechner. Einzelwerte ohne Wiederholung über Tage, also Größenordnungen.

| Messung | Ergebnis | Bedeutung |
|---|---|---|
| Aufgabe hin und zurück, leere Funktion | Mitte 2,5 ms, 99 % unter 3,9 ms | unauffällig neben dem Netz |
| Durchsatz, 8 Aufrufer | rund 600/s | HTTP-Worker heute mit `CloudM/openVersion`: **321/s** |
| Echte Mod-Funktion über Weg A | Mitte 7,9 ms | heute direkt 1,7 ms (mit HTTP, anderer Aufbau) |
| 40 Aufgaben zu 1 s, `parallel=64` | 1,1 s | Langsame blockieren andere nicht. Standard ist aber `parallel=1` |
| App-Prozess hart beendet | `ProcessLost` nach 1,5 s, danach `NoWorker` sofort | wird zu 502 / 503 statt Hängen |
| Zwei App-Prozesse | 40 gleichzeitige: 20 / 20; nacheinander: alle beim selben; `to=` hält fest | Lastverteilung und feste Zuordnung vorhanden |
| Abbrechen einer `async`-Aufgabe | kommt im App-Prozess an | Browser schließt SSE → Generator endet |
| Nachrichten in Reihe | Kanal 1 400–1 800/s, direkt (`to=`) 620–720/s, Reihenfolge stimmt | reicht für KI-Textströme |
| 8 Ströme zugleich, direkt | je 190–280/s | Grenze bei sehr vielen Zuschauern, siehe G3 |
| `send_stream` 64 MiB | 0,3 s | Weg für Dateien |

**Grenzen, die die Specs regeln müssen:**

| # | Grenze | Folge |
|---|---|---|
| G1 | Antworten über 1 MiB werden abgewiesen (`MessageTooLarge`) ✔ | große Antworten und Uploads über `send_stream` |
| G2 | `bytes` gehen nur als ganze Nachricht, nicht in einem `dict` ✔ | Kopf und Inhalt getrennt oder ein eigenes Format |
| G3 | Jedes `send` wartet auf Bestätigung | Rundruf = **ein** `send`, das Verteilen an Browser macht der ws_worker |
| G4 | `dict` wird zu benannten Argumenten ✔ | Anfrage immer als ein Feld senden, sonst bestimmt der Browser Parameternamen |
| G5 | Der App-Prozess glaubt, was tb_web über Nutzer und Level sagt | `web.*` nur mit `reach="lokal"`; nie einem fremden Node freigeben |

## 4. Fehler aus Phase 1: bleibt oder entfällt?

| # | Ursache | Mit Weg A |
|---|---|---|
| B1 Kanal-Broadcast | Handler nicht angemeldet | neu bauen, Test |
| B2 doppelte Bearbeitung | Bus schickt an alle Worker | **entfällt**: `run` führt genau einmal aus |
| B3, B4 `?session_token=` | Pfad wird samt Parametern verglichen; Token schlägt Cookie | neu bauen. Regel nötig, was gilt, wenn beides da ist |
| B5 Platzhalter in WS-Routen, B6 `/sse/` 404 | HTTP, WS und FastTB suchen Routen je selbst | **entfällt**, wenn alle **eine** Routentabelle nutzen |
| B7 Server startet beim Import | `as_wsgi_app(enable_ws=True)` im Modulkopf | Start nur noch auf ausdrücklichen Aufruf; die zwei Mods in Phase 8 |
| B8 `/metrics` offen | keine Prüfung | Regel in den Specs |

## 5. Neu gefunden: nginx und tbjs

Erzeugte Datei mit echtem nginx 1.24 geprüft; dahinter Attrappen statt der Worker.

| # | Befund | Beleg |
|---|---|---|
| N1 | **Auf einem frischen nginx startet die erzeugte Datei nicht:** Die Zonen `tb_limit` und `tb_auth_limit` fehlen. Sie stehen nur in der `nginx.conf` im Repo-Wurzelordner; das automatische Einrichten ergänzt nur die `include`-Zeile | ✔ `zero size shared memory zone`; Einrichten ◆ |
| N2 | Ohne `limit_req_status` bekommt ein gebremster Browser **503** statt 429 | ✔ 38 von 60 |
| N3 | **Mehrere WS-Worker helfen kaum:** Verteilt wird nach der Adresse, alle Nutzer desselben Handlers landen auf demselben Worker | ✔ 20 von 20; verschiedene Pfade 8 / 12 |
| N4 | **Statische Seiten kommen ohne Sicherheits-Kopfzeilen.** Ein eigenes `add_header` im inneren Block schaltet die äußeren ab | ✔ 0 bei `/`, `.html` und `.js` |
| N5 | Skripte heißen immer gleich, sind aber 1 h `immutable` | ✔ Kopfzeile. Nach einem Update kann bis zu 1 h altes JS laufen |
| N6 | **Client-IP ist fälschbar:** nginx hängt an `X-Forwarded-For` an, der Worker nimmt den ersten Eintrag | ✔ Kopfzeile, ◆ `server_worker.py:308`. Betrifft Protokolle und `/api/ip`, keine Zugriffsentscheidung |
| N7 | `/live`, `/metrics`, `/auth/custom/…` und alle FastTB-Routen landen hinter nginx auf der Startseite, statt 404 zu geben | ✔ |
| N8 | **`npm run build` baut tbjs als Entwicklungsfassung**, trotz `--mode production`: Die Einstellung liest nur `NODE_ENV` | ✔ 2,3 MB, gepackt 552 KB. Mit `NODE_ENV=production` 412 KB, gepackt **82 KB** |
| N9 | Der Web-Build liest entsprechend `TB_ENV` oder `NODE_ENV`; die Workflows setzen keins von beiden | ◆ Also vermutlich auch in Releases die Entwicklungsfassung |

## 6. Anmeldung und Rechte

- Cookie und Token prüfen kann tb_web allein. Gerätevertrauen und Konto kommen aus `CloudM`; mit Weg A fragt tb_web sie über tb_com ab, **ohne** Import aus `mods`.
- Ob eine Funktion von außen erreichbar ist (`api=True`), weiß nur der Mod; das nötige Level kommt aus der Konfiguration und dem Funktionsnamen. Beides gehört **in den App-Prozess**. tb_web prüft, *wer* jemand ist, die App, *was* er darf.
- Der Konto-Sync läuft heute im HTTP-Worker und hat mit Web nichts zu tun. Er gehört in den App-Prozess.

## 7. Grenze von V2 ✔

`from toolboxv2 import tb_com` lädt über `toolboxv2/__init__.py` schon **28** Module aus `utils` und `mods`. Der Web-Prozess belegt damit 64 MiB, die App mit nur CloudM 87 MiB. V2 lässt sich also im **Quelltext** von tb_web einhalten und per Test sichern. Ein Prozess ganz ohne `utils` ginge erst, wenn `__init__.py` nichts mehr vorab lädt; das ist nicht Teil dieses Auftrags.

## 8. Was trägt, was fällt (Vorschlag)

| Bestand (P1) | Vorschlag |
|---|---|
| A http_worker | HTTP-Teil, Login, CORS/CSRF übernehmen; Mod-Aufrufe über tb_com; `/live` (rund 870 Zeilen HTML) heraus |
| B ws_worker, ws_bridge | Verbindungsteil übernehmen; `app.ws_send` und `ws_broadcast` bleiben für Mods gleich, darunter Kanäle |
| C FastTB | Routen übernehmen, API für Mods unverändert; eigener WS-Start entfällt |
| D FastTB-Zubehör | Port-Datei nach tb_web; alte lokale UI löschen; Tray und Wizard gehören zu `tb_core.localUI` |
| E Sitzung | nach tb_web, ohne CloudM-Importe |
| F Konfiguration | entfällt, tb_web liest das Manifest direkt |
| G Verwaltung | nginx-Teil nach tb_web (N1–N7); Prozesse starten und Verwaltungs-API: Frage 3 |
| H Starter | bleiben, wo sie sind, und rufen tb_web auf (sonst Kreis mit `tb_core`) |
| I Nebenteile | Uploads nach tb_web; zweite Zugriffsprüfung löschen (keine Aufrufer); `interface_registry` durch Kanäle `ui.*` ersetzen |
| J tbjs | behalten; `TB.ws` und `TB.sse` reparieren, N8 beheben |
| `event_manager.py` | löschen in Phase 8 |

**Wer tbjs heute nutzt** (Vorkommen in Mods und Web): `TB.ui` am häufigsten, dann `TB.utils`, `TB.api`, `TB.user`. Diese Namen bleiben stabil.

## 9. Skizze Zielbild (nicht entschieden)

```
 Browser (tbjs) ── nginx: dist, TLS, Bremse ──┐
                                             ▼
 tb_web            http_worker (n)      ws_worker (n)      wer ist das? · CORS/CSRF · Verbindungen
                        └──── tb_com, nur dieser Rechner ────┘
                          Aufgaben web.*  ·  Kanäle  ·  Ströme
 App-Prozess (1…m)  kleines Gegenstück → Mods              was darf er? · ausführen
 FastTB-App         eigener Prozess, tb_web.FastTB direkt eingebaut
```

## 10. Fragen für Phase 3

| # | Frage | Empfehlung |
|---|---|---|
| 1 | Weg A, B oder C? | A für die Worker, B für FastTB |
| 2 | Wo liegt das Gegenstück im App-Prozess? | `tb_core`, dort gehört das App-Objekt laut README hin |
| 3 | Zieht die Prozess-Verwaltung (`tb workers`, 9010) mit um? | nein, nur der nginx-Teil; sonst verdoppelt sich der Umfang |
| 4 | Ein App-Prozess oder mehrere? | einer als Standard. Mods wie Minu halten Zustand im Speicher; mehrere erst mit fester Zuordnung |
| 5 | Zieht der tbjs-Quellcode nach `tb_web/`? | ja, aber erst in Phase 8: `index.js`, Webpack und FastTB verweisen auf den Pfad |
| 6 | Cookie und Token gleichzeitig: was gilt? | gültiges Cookie zuerst; Token nicht mehr in der Adresse |
| 7 | N1, N4 und N8 schon jetzt am alten Code beheben? | ja, als eigener kleiner Auftrag: drei Stellen, wirken sofort |

Nicht geprüft: Weg A mit vielen Browsern, Uploads und Anmeldung zusammen; Desktop, Docker, Windows; TLS in nginx.
