# tb_web — Specs (freigegeben 2026-12-28)

Stand: 2026-12-28 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md), [`P3_entscheidungen.md`](P3_entscheidungen.md) (E1–E22, mit Karte), Freigabe E23–E27 in §18. Diese Datei ist die **Source of Truth**; die Tests aus Phase 5 prüfen genau sie. ✔ = hier ausgeführt · ◆ = im Code gelesen

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren · **✔ fertig**

## 1. Auftrag in einem Satz

tb_web bringt die ToolBox in den Browser: **ein** Worker für HTTP, WS und SSE, darauf FastTB für eigene Apps, dazu bg-Worker für alles, was lange dauert.

| Gehört zu tb_web | Gehört **nicht** zu tb_web |
|---|---|
| Web-Worker, bg-Worker, Laufliste, FastTB, tbjs, nginx-Datei | Prozesse starten und beenden (`tb workers`, E19) |
| Wer ist das, darf er das (heutige Regeln, E20) | Konten und Login selbst (CloudM) |
| Sitzung, Uploads, Port-Datei der lokalen UI | localUI, Tray, Wizard (`tb_core`), Konto-Sync (CloudM) |

## 2. Kopieren, dann anpassen (E22)

| Neu in `tb_web/` | Kopie aus `utils/workers/` | Was sich ändert |
|---|---|---|
| `fasttb.py` | `fast_tb.py` | `serve()` auf aiohttp, `background`, `service`, `runs` dazu |
| `fasttb_handler.py` | `fast_tb_handler.py` | WS-Start über ZMQ entfällt, Auth nach §5 |
| `fasttb_pages.py` | `fast_tb_defaults.py` | Importpfade |
| `request.py` | `server_worker.py` 76–395 | fälschbare Client-IP (N6) |
| `access.py` | ebd. 402–510, 1570–1610 | §5 |
| `auth.py` | ebd. 516–1005 | – |
| `api.py` | ebd. 1008–1257 | – |
| `ws.py` | ebd. 1260–1520, `ws_worker.py` 88–228, `ws_bridge.py` 280–387 | Pfad ohne Parameter, Platzhalter, Kanäle über tb_com |
| `live.py` | ebd. 2104–3137 (`/live`) | – |
| `session.py` | `session.py`, `session_custom.py` | gemeinsamer Teil nach tb_data |
| `uploads.py`, `endpoint.py` | `upload_manager.py`, `fast/endpoint.py` | – |
| `nginx.py` | `NginxManager` aus `cli_worker_manager.py` | N1–N7 |
| `server.py`, `runs.py`, `bg.py`, `settings.py`, `errors.py`, `__main__.py` | **neu** | klein halten |

Nicht kopiert: `event_manager.py`, `ws_bridge`-Transport, `config.py`, `toolbox_integration.py`, `interface_registry.py`, `fast/local_ui.py`.

Das Original ist seit Phase 8 gelöscht.

**Vorab geprüft ✔** (echte FastTB-App, unveränderter alter Code, 50 Zeilen Adapter auf aiohttp): Routen, Fehler, CSRF, Mod-Aufrufe und SSE Stück für Stück laufen. WS läuft auf demselben Port, auch mit Platzhalter und mit `?session_token=`. 1 056 Anfragen/s, dieselbe App mit waitress 970/s.

## 3. Paket und Importe (E2–E5)

`pyproject.toml` Name `tb-web`, Version = toolboxv2, Workspace-Member, Import `toolboxv2.tb_web`. Abhängig von stdlib, `aiohttp`, `multipart`, `tb_com`, `tb_data`, `tb_logger`, `tb_manifest`. Kein Import aus `utils`, `mods` oder `tb_core`, auch nicht lazy; ein Test sichert das.

**So kommt die App hinein:** `toolboxv2/__init__.py` ruft einmal `tb_web.wire(get_app=…, request_type=RequestData)` auf. Eine App lässt sich auch direkt übergeben (`FastTB(app_instance=…)`), sie geht vor. Fehlt beides → `NotWired` mit Behebung.

## 4. Web-Worker (E6, E21)

| Punkt | Regel |
|---|---|
| Port | HTTP, WS und SSE auf **einem** |
| Reihenfolge | FastTB-Route → eingebaute Pfade (`/health`, `/auth/…`, `/api/<Mod>/<Funktion>`) → statische Datei → 404. Eine Suche für HTTP, WS und SSE |
| Handler | laufen im vorhandenen `_LoopPool`, nie in der Schleife des Servers. Ein blockierender Handler hält keine WS-Verbindung auf |
| Zeitlimit | FastTB-Routen 15 s wie heute, `/api/<Mod>/…` nach `workers.http.timeout` (30 s); der Fehlertext verweist auf `background`. SSE und WS sind ausgenommen |
| SSE | `@app.sse` wie heute, dazu `/sse/<Mod>/<Funktion>` (B6). Schließt der Browser, endet der Generator |
| WS-Nachrichten | je Verbindung der Reihe nach, genau einmal bearbeitet (B2) |
| WS senden | `app.ws_send`, `ws_broadcast`, `ws_broadcast_all`, `ws_join_channel`, `ws_leave_channel` bleiben gleich. Eigene Verbindung direkt, fremde über tb_com-Kanal `web.push`, über 1 MiB als Strom ([tb_web_push](../../../docs/devdocs/tb_way/tb_web_push/specs.md)). Geht auch aus dem bg-Worker |
| Import | öffnet nie einen Port. Nur `serve()` startet etwas (B7) |
| `as_wsgi_app()` | bleibt für heutige Aufrufer, ohne WS. `enable_ws=True` → klarer Fehler mit Verweis auf `serve()` |
| Port belegt | Rollen wie heute (Besitzer, beitreten, warten, nächster Port) |
| Beenden | neue Anfragen ablehnen, laufende bis 5 s zu Ende bringen, WS mit Code 1001 schließen |

## 5. Anmeldung und Rechte (E14, E20)

**Wer ist das?** Reihenfolge wie heute: API-Schlüssel, Bearer, Cookie, Gerätevertrauen, sonst anonym. Ein Token in der Adresse zählt nicht mehr. tbjs schickt es bei WS als Subprotokoll, wenn es kein Cookie gibt (Desktop-App).

**localhost** heißt wie heute beim Gerätevertrauen: Gegenstelle ist Loopback, der Host-Name auch, und kein Proxy-Header. Hinter nginx ist also niemand localhost.

| Ziel | Öffentlich, wenn |
|---|---|
| Mod-Funktion (`/api`, `/sse`, `/ws`) | Name beginnt mit `open`, Mod steht in `open_modules` oder CloudM-Login-Funktion. Sonst gilt das nötige Level (unten). `api=True` bleibt Pflicht |
| FastTB-Route mit `auth=True/False` | die Angabe an der Route gilt |
| FastTB-App mit `app.auth=True/False` | die Angabe an der App gilt |
| **FastTB ohne Angabe (neu)** | Aufruf von localhost, oder der Name der Funktion beginnt mit `open`. Sonst Anmeldung |
| Login-Seite und ihre Dateien, `/health` | immer |
| `/metrics`, `/live` | nur localhost oder Admin |

**Nötiges Level einer Mod-Funktion (E25)**, der erste Treffer zählt:

1. CloudM-Login-Funktion → öffentlich
2. `level_requirements["Mod.funktion"]`, auch wenn der Name mit `open` beginnt
3. Name beginnt mit `open` → öffentlich
4. Mod in `admin_modules` → nur Admin
5. `level_requirements["Mod"]`
6. Mod in `open_modules` → öffentlich, nie bei `CloudM.*` (E27)
7. sonst Level 1 (angemeldet)

Admin (−1) darf immer. Zu wenig Rechte: 403, nicht angemeldet: 401. Gilt gleich für `/api`, `/sse` und `/ws`.

- Ohne Anmeldung: Browser → Login-Seite mit Rücksprung, sonst 401. WS → Schließen mit Code 1008.
- CSRF- und Origin-Prüfung gelten für HTTP **und** WS mit denselben Regeln.
- Proxy-Header zählen nur, wenn nginx im Manifest an ist und die Gegenstelle Loopback ist.

## 6. FastTB (E10)

Alles, was heute geht, bleibt mit gleichen Namen. Neu:

```python
@app.background("bericht", parallel=2, limit_s=None)   # im bg-Worker, lokal im selben Prozess
async def bericht(run, thema):
    stand = run.state or {"kapitel": 0}                 # nach Absturz oder Pause: letzter Stand
    await run.save({"kapitel": 1})
    run.progress(0.4, "Kapitel 1 fertig")
    return text

@app.service("waechter")                                # 24/7, genau einmal je TB_HOME
async def waechter(run): ...

run = await app.runs.start("bericht", thema="Wetter")   # kommt sofort zurück
```

`tb_web.runs.register(name, fn, …)` ist dasselbe ohne FastTB-App, für Mods wie isaa.

## 7. Läufe (E11, E16, E17)

**Ablauf:** `wartet → läuft → fertig | fehler | abgebrochen`, dazu `pausiert`. Alles liegt in tb_data, Namensraum `web.runs`.

| Aufruf | Verhalten |
|---|---|
| `runs.start(name, **args) -> Run` | Argumente sind JSON. Unbekannter Name → `UnknownRun` |
| `runs.get(id)`, `runs.list(user=None, name=None)` | aus **jedem** Prozess, auch nach Neustart. Unbekannt → `KeyError` |
| `run.id`, `status`, `progress`, `text`, `state`, `result`, `error`, `user` | `user` = wer gestartet hat. Ob ein anderer ihn sehen darf, entscheidet die App |
| `async for e in run.events()` | erst der aktuelle Stand, dann live. Lücken werden aus tb_data gefüllt |
| `await run.wait(timeout)` | Ergebnis oder Fehler |
| `run.cancel()`, `run.pause()`, `run.resume()` | Pause wirkt beim nächsten `save()`: Stand ist gesichert, der Platz frei |
| `runs.adopt(name, state) -> Run` | **laufende Arbeit abgeben:** ein bg-Worker setzt am übergebenen Stand fort |

| Lage | Was passiert |
|---|---|
| bg-Worker weg, Stand gesichert | ein anderer macht am letzten `save()` weiter, höchstens 3 Versuche |
| bg-Worker weg, kein Stand | `fehler`: `WorkerLost`. Nie still von vorn |
| Worker nur kurz nicht sichtbar | „weg“ gilt erst nach 5 s |
| Alter Worker kommt zurück | sein `save()` wird abgewiesen (`RunLost`), er hört auf. So schreibt nie mehr als einer |
| Funktion wirft | `fehler` mit Typ und Text, Traceback nur im Log |
| `limit_s` überschritten | `fehler`: `RunTimeout` |
| Dienst (`service`) stürzt ab | Neustart nach 1, 2, 4 … 60 s |
| fertige Läufe | nach `keep_days` gelöscht |

**Grenze:** Eine beliebige laufende Python-Funktion kann nicht umziehen, nur Arbeit mit Zwischenstand. Zwischen zwei `save()` kann ein Schritt nach einem Absturz doppelt laufen.

## 8. bg-Worker und Anzahl (E8, E19)

- Start: `python -m toolboxv2.tb_web bg <modul>:<app>`; Web-Worker entsprechend mit `web`.
- Lokal übernimmt der Prozess der App die Läufe selbst (`serve(background=True)`, Standard). Auf dem Server startet die Verwaltung mit `background=False`.
- `tb_web.bg.desired(...)` nennt die nötige Zahl: +1, wenn 2 s lang etwas wartet; −1 nach 60 s Leerlauf; immer zwischen `min` und `max`. Beendet wird nur ein Worker ohne Lauf.

## 9. Zustand auf dem Server (E9)

Was mehrere Web-Worker sehen müssen, liegt in tb_data: offene Sitzungs-Änderungen, API-Schlüssel, Läufe. Im Speicher bleiben nur Verbindungen und Zwischenspeicher. Fällt ein Web-Worker aus, übernimmt ein anderer ohne Verlust.

## 10. nginx (E12, E15)

Erzeugte Datei mit **einer** Worker-Gruppe. Sie startet auf einem frischen nginx (N1), bremst mit 429 (N2), verteilt WS nach Last (N3), setzt Sicherheits-Kopfzeilen auf jede Antwort (N4), lässt Browser Skripte nach einem Update neu laden (N5), setzt `X-Forwarded-For` selbst (N6) und gibt für unbekannte Serverpfade 404 (N7).

## 11. tbjs

Liegt seit Phase 8 in `tb_web/tbjs` (E13). `TB.ui`, `TB.utils`, `TB.api`, `TB.user`, `TB.ws`, `TB.sse` behalten ihre Namen. Neu nur: Token als Subprotokoll (§5). `npm run build` liefert die kleine Fassung (N8).

## 12. Manifest

Vorhandene Blöcke bleiben: `workers.http`, `nginx`, `auth.session`. tb_web liest sie direkt, `config.yaml` entfällt.

| Neu | Default | Bedeutung |
|---|---|---|
| `mods.admin_modules` | `[ToolBox]` | nur für Admins |
| `mods.level_requirements` | leer | `"Mod"` oder `"Mod.funktion"` → Level |
| `workers.app` | `toolboxv2.tb_web.default_app:app` | App, die die Worker ausliefern |
| `workers.background.min` / `max` | `1` / `4` | Grenzen für §8 |
| `workers.background.keep_days` | `7` | fertige Läufe behalten |

`workers.websocket`, `nginx.max_ws_workers` und `services.zmq` gibt es im Schema nicht mehr. Stehen sie noch in einer Datei, werden sie mit Hinweis ignoriert.

## 13. Fehlertypen

Alle erben von `WebError` und nennen die Behebung: `NotWired`, `UnknownRun`, `WorkerLost`, `RunLost`, `RunTimeout`, `RunCancelled`.

## 14. Schritte in Phase 6

Jeder Schritt endet mit grünen Tests für seinen Teil und einem eigenen Commit.

1. Dateien nach §2 kopieren, nur Importpfade ändern
2. `utils`-Importe durch `tb_*` und `wire` ersetzen
3. HTTP und SSE auf aiohttp
4. WS in denselben Worker, `web.push`
5. Auth nach §5
6. Läufe und bg-Worker
7. nginx und Manifest

## 15. Phase 8 (Umstellen)

Aufrufer auf tb_web umhängen (33 Python-Dateien ohne Tests), Kopien in `utils/workers` und den alten Bus löschen, `Kurse` und `llama_lab` nicht mehr beim Import starten, Minu-Sitzungen nach tb_data, isaa-Läufe über `runs`, tbjs-Umzug, `tb workers` auf eine Worker-Art plus bg.

## 16. Abnahme v1

| Wert | Ziel |
|---|---|
| FastTB-Route, 8 Aufrufer | mindestens so schnell wie heute mit waitress, im selben Lauf gemessen |
| 1 000 offene WS, dabei 8 blockierende HTTP-Aufrufe | Echo an alle ≤ 1 s |
| Rundruf über 2 Web-Worker | alle genau einmal |
| `runs.start` | zurück in ≤ 50 ms |
| bg-Worker hart beendet, 8 Läufe mit Stand | 8 fertig, Übernahme ≤ 10 s |
| bestehende Tests `web`, `localui` | neu rot: 0 |

## 17. Tests (Phase 5, `tb_web/tests/`, Bereich `web`)

| Datei | prüft |
|---|---|
| `test_isolation.py` | §3: keine verbotenen Importe, Import öffnet keinen Port |
| `test_server.py`, `test_ws.py`, `test_sse.py` | §4 |
| `test_access.py` | jede Zeile aus §5, von localhost, aus dem Netz und hinter Proxy |
| `test_fasttb.py` | bisheriges Verhalten bleibt, §6 |
| `test_runs.py`, `test_bg.py` | jede Zeile aus §7 und §8, mit echten Prozessen |
| `test_state.py` | §9 mit zwei Web-Workern |
| `test_nginx.py` | §10 mit echtem nginx, sonst sichtbar übersprungen |
| `test_settings.py` | §12 |

## 18. Entschieden bei der Freigabe (2026-12-28)

| # | Entscheidung |
|---|---|
| E23 | Die isaa UI verliert in Phase 8 ihr `auth = False`; dann gilt die neue Regel (S1) |
| E24 | `Kurse` und `llama_lab` verlangen aus dem Netz eine Anmeldung. Öffentliche Seiten bekommen `auth=False` oder `open`, ebenso `/v1/…` von `llama_lab`, das eigene Schlüssel prüft (S2) |
| E25 | **`admin_modules` und `level_requirements` werden scharf geschaltet und getestet** (S3). Die alte Vorgabe enthielt `CloudM.Auth`; das hätte normale Nutzer ausgesperrt, denn die Seite ruft dort `get_user_data`, `update_user_data` und `logout` auf ✔. Deshalb steht dort nur noch `ToolBox` |
| E26 | Namen `background`, `service`, `runs` wie in §6; Bedeutung dem Owner erklärt (S4) |
| E27 | `mods.open_modules` wirkt wieder, aber nie für `CloudM.*`. Der Standardwert wird in Phase 8 leer (S5) |

## 19. Präzisiert beim Entwurf (Phase 5)

Beim Bauen des Entwurfs waren diese Punkte offen. Sie ändern keine Entscheidung.

| Zu | Genau heißt das |
|---|---|
| §3 | `wire()` nimmt zusätzlich `device_owner=` (Gerätevertrauen, liegt in CloudM) und `needs_account=` (localUI). Hilfsdatei `_wire.py` |
| §4 | `/ws` ohne Namen ist eine allgemeine Verbindung: Sie empfängt Rundrufe, `handler` in der Nachricht ruft einen Mod-Handler, nach denselben Rechten. Jeder andere unbekannte WS-Pfad → 404 |
| §4 | Platzhalter des WS-Pfads stehen in `session["params"]`. Bei WS zählt für `open*` das letzte Stück des Pfads **im Code**, nie ein Wert, den der Client einsetzt |
| §4 | `run_cpu`: Rechenprozesse enden mit ihrem Worker, ein abgestürzter wird ersetzt |
| §5 | Subprotokoll: der Client bietet `["tb", "tb.token.<Token>"]` an, der Server antwortet mit `tb` |
| §5 | `/live` geht nur noch von localhost oder als Admin; der frühere Schlüssel `LIVE_DASHBOARD_KEY` entfällt |
| §7 | `start` und `adopt` geben sofort einen `Run`; `await` davor ist erlaubt, nicht nötig. Wartende Läufe starten der Reihe nach |
| §7 | `events()` liefert `{n, status, progress, text}`. `save()` wirkt sofort, auch in normalen (nicht `async`) Funktionen |
| §7 | `wait()`: wirft die Funktion, kommt `WebError("<Typ>: <Text>")`; läuft nur das eigene Warten ab, kommt `TimeoutError` und der Lauf geht weiter |
| §7 | Ob ein Worker lebt, zeigt sein Herzschlag in tb_data (jede Sekunde). tb_com weckt nur auf: Antwortet es nicht, läuft alles weiter, nur langsamer |
| §7 | Aufgeräumt wird beim Start eines bg-Workers und dann stündlich. Offene Läufe bleiben immer |
| §8 | `bg.load()` → `workers, waiting_s, idle_s, free` (PIDs ohne Lauf); `bg.desired(workers, waiting_s, idle_s, min, max)`. Geordnetes Ende zählt nicht als Fehlversuch |
| §8 | Befehl `web`: Port belegt → Fehler statt Ausweichen, denn nginx kennt feste Ports |
| §9 | Fehlt `auth.session.cookie_secret`, wird einmal je `TB_HOME` ein zufälliges erzeugt und in tb_data gehalten |
| §10 | Die Datei erlaubt Uploads bis 1536 MB; ohne Angabe wies nginx alles über 1 MB ab |

## 20. Präzisiert beim Validieren (Phase 7)

| Zu | Genau heißt das |
|---|---|
| §4 | Ein WS-Handler läuft immer auf derselben Loop, auch über mehrere Verbindungen. Queue, Lock und Task darin bleiben gültig |
| §4 | Obergrenzen: 64 MB je Anfrage, mit `multipart/form-data` 1536 MB. Ab 32 MB Rückstand wird ein WS-Client getrennt, der 10 s lang gar nichts abnimmt; langsames Lesen ist erlaubt. Ein Handler, der schneller sendet, wartet. Ab 10 000 Verbindungen: Code 1013 |
| §4 | Hochgeladene Dateien verschwinden nach der Antwort. Wer sie behalten will, verschiebt sie (`save_to`) |
| §4 | Antwortet tb_com beim Start nicht, läuft der Web-Worker trotzdem und versucht es alle 5 s neu. Stirbt der Vermittler, wird ein Rundruf wiederholt; jeder bearbeitet ihn einmal |
| §5 | Eingehängte Apps bringen ihre `auth`-Angabe mit, auch für WS und Dateien |
| §5 | Eine Route der App behält ihr Schloss, auch wenn ihr Pfad wie eine Login-Datei aussieht. `..` im Pfad → 404 |
| §5 | Mod-Funktionen über `/api` und `/sse` laufen nicht, wenn eine fremde Seite sie auslöst, auch nicht per GET. Öffentliche sind ausgenommen |
| §5 | Direkt auf diesem Rechner gilt nur ein localhost-Name als eigene Herkunft (Schutz vor DNS-Rebinding) |
| §5 | Nach dem Abmelden gilt das alte Cookie auf keinem Worker mehr, offene WS schließen mit 1008. Tokens gehen nur an bekannte Adressen (`redirect_after`) |
| §5 | Fehlertexte sehen nur localhost und Admins, alle anderen eine Nummer für das Log. `/health` nennt den Prozess nur auf localhost |
| §7 | `limit_s` gilt je Übernahme: Nach Pause oder Worker-Ausfall beginnt die Zeit neu |
| §7 | Bricht eine Funktion sich selbst ab, ist das ein Fehler und kein Neustart. Ein Dienst startet immer wieder, auch wenn er normal endet |
| §7 | `parallel` zählt je Prozess, für alle seine Apps zusammen. Von einem Lauf bleiben die letzten 1 000 Ereignisse |
| §10 | nginx schreibt Adressen ohne den Teil nach `?` ins Log und bremst auch `/sse/` und `/ws` |

## 21. Präzisiert beim Umstellen (Phase 8)

| Zu | Genau heißt das |
|---|---|
| §1 | Die Hauptseite ist selbst eine FastTB-App: `tb_web/default_app.py`. Sie liefert `dist/`, `/api`, Login und die WS der Mods |
| §4 | `standby=True` wartet auf den Port und übernimmt, wenn der Besitzer endet. So laufen zwei localUI-Prozesse, von denen einer antwortet |
| §4 | Die Stillstandsuhr einer WS-Verbindung beginnt mit der ersten Prüfung. Ein kurz beschäftigter Server trennt niemanden |
| §5 | Aus einem gültigen Token folgt immer dieselbe Sitzungs-ID; jeder Worker erkennt den Nutzer wieder |
| §5 | Fehlt `Origin`, zählt der `Referer`. Seiten mit `no-referrer` schützt über HTTP im LAN nur `Sec-Fetch-Site`, das Browser dort nicht senden |
| §7 | Ein isaa-Agentenlauf ist ein Lauf `isaa_agent` (`mods/isaa/agent_run.py`). Sein Stand ist der Checkpoint der Engine vor jedem Schritt. `hand_over` gibt einen laufenden ab, `take_back` holt einen pausierten zurück |
| §7 | `run.args` nennt die Argumente des Laufs |
| §8 | `--with-parent`: Der Worker endet, wenn stdin schließt. So überlebt keiner die Verwaltung |
| §8 | Ohne nginx startet `tb workers` für die Hauptseite keine Web-Worker, localUI antwortet und arbeitet selbst |
| §9 | Zustand von Minu-Ansichten liegt in tb_data. Eine Ansicht bekommt nur, wem die Sitzung gehört |
| §9 | `tb workers` legt vor dem ersten Worker ein Geheimnis in `<TB_HOME>/.env` an, falls keines da ist. Login und Cookie benutzen dasselbe |
| §11 | Neue tbjs brauchen einen Server mit tb_web: Er muss das Subprotokoll bestätigen |
| §1 | Der Konto-Abgleich mit dem Gerät läuft in localUI (`tb_core/localUI/account_sync.py`), nicht mehr im Web-Worker |

## 22. Präzisiert beim Validieren (Phase 9)

| Zu | Genau heißt das |
|---|---|
| §5 | Eine App benutzt `open…` im WS-Pfad nicht aus Versehen: Wer jeden hereinlassen will, schreibt `auth=False`. Agentenläufe liegen auf `/ws/live_obs`, Chats auf `/ws/chat` |
| §5 | `/tray/command` nimmt nur dieser Rechner an, auch keinen Admin aus dem Netz: Es importiert und startet Programme |
| §7 | Agentenläufe einer Sitzung laufen im Worker nacheinander. Ein Lauf sichert und beendet nur seine eigene Ausführung |
| §7 | Meldet der Agent `success: false`, ist der Lauf `fehler`, nicht `fertig` |
| §7 | `hand_over` gelingt nur, wenn die Antwort wirklich angehalten hat. War sie schon fertig: 409 |
| §8 | Update: Nach jedem Web-Worker 5,5 s Pause, weil nginx einen toten Port 5 s meidet. Ein einzelner Worker bekommt zuerst einen Nachfolger auf einem freien Port. localUI wird auch erneuert |
| §10 | Eine nginx-Datei von früher (mit `toolbox_ws`) bleibt stehen, `tb workers` meldet sie als Fehler |
| §9 | Minu hält höchstens 5000 Sitzungen im Speicher, die übrigen kommen aus tb_data |
| §10 | Eigene App: nginx liefert keine Dateien selbst aus, denn ihre Adressen kommen zuerst (§4). Passt eine vorhandene Datei nicht zur App, meldet `tb workers` es als Fehler |
| §7 | Ein mit `cancel()` beendeter Dienst bleibt aus, auch nach `keep_days` und nach einem Neustart |
| §5 | Minu: `public=None` ist die Vorgabe und heißt „wie FastTB“ (localhost oder Anmeldung). `True`: jeder. `False`: immer Anmeldung. `ws_public` gilt genauso für den WS |
| §20 | Fehlertexte aus Minu sehen wie die von FastTB nur dieser Rechner und Admins |
| §6 | Hot-Reload ist aus, wenn `app.environment` im Manifest `production` ist. `TB_ENV` geht vor |
| §6 | Formularwerte werden wie Pfad und Query in `int`, `float` oder `bool` umgewandelt |
| §16 | „Nicht langsamer als waitress“ gilt für offen gehaltene Verbindungen, so arbeitet nginx. Mit einer neuen Verbindung je Anfrage ist waitress schneller. nginx hält deshalb bis zu 256 Verbindungen je Prozess zu den Workern offen |
