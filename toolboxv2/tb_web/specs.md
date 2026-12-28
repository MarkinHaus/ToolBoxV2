# tb_web — Specs (Entwurf, wartet auf Freigabe)

Stand: 2026-12-28 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md), [`P3_entscheidungen.md`](P3_entscheidungen.md) (E1–E22, mit Karte). Nach der Freigabe ist diese Datei die **Source of Truth**. ✔ = hier ausgeführt · ◆ = im Code gelesen

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · **▶ 4 Specs** · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren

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

Das Original bleibt bis Phase 8 unverändert in Betrieb.

**Vorab geprüft ✔** (echte FastTB-App, unveränderter alter Code, 50 Zeilen Adapter auf aiohttp): Routen, Fehler, CSRF, Mod-Aufrufe und SSE Stück für Stück laufen. WS läuft auf demselben Port, auch mit Platzhalter und mit `?session_token=`. 1 056 Anfragen/s, dieselbe App mit waitress 970/s.

## 3. Paket und Importe (E2–E5)

`pyproject.toml` Name `tb-web`, Version = toolboxv2, Workspace-Member, Import `toolboxv2.tb_web`. Abhängig von stdlib, `aiohttp`, `tb_com`, `tb_data`, `tb_logger`, `tb_manifest`. Kein Import aus `utils`, `mods` oder `tb_core`, auch nicht lazy; ein Test sichert das.

**So kommt die App hinein:** `toolboxv2/__init__.py` ruft einmal `tb_web.wire(get_app=…, request_type=RequestData)` auf. Eine App lässt sich auch direkt übergeben (`FastTB(app_instance=…)`), sie geht vor. Fehlt beides → `NotWired` mit Behebung.

## 4. Web-Worker (E6, E21)

| Punkt | Regel |
|---|---|
| Port | HTTP, WS und SSE auf **einem** |
| Reihenfolge | FastTB-Route → eingebaute Pfade (`/health`, `/auth/…`, `/api/<Mod>/<Funktion>`) → statische Datei → 404. Eine Suche für HTTP, WS und SSE |
| Handler | laufen im vorhandenen `_LoopPool`, nie in der Schleife des Servers. Ein blockierender Handler hält keine WS-Verbindung auf |
| Zeitlimit | 15 s wie heute; der Fehlertext verweist auf `background`. SSE und WS sind ausgenommen |
| SSE | `@app.sse` wie heute, dazu `/sse/<Mod>/<Funktion>` (B6). Schließt der Browser, endet der Generator |
| WS-Nachrichten | je Verbindung der Reihe nach, genau einmal bearbeitet (B2) |
| WS senden | `app.ws_send`, `ws_broadcast`, `ws_broadcast_all`, `ws_join_channel`, `ws_leave_channel` bleiben gleich. Eigene Verbindung direkt, fremde über tb_com-Kanal `web.push`. Geht auch aus dem bg-Worker |
| Import | öffnet nie einen Port. Nur `serve()` startet etwas (B7) |
| `as_wsgi_app()` | bleibt für heutige Aufrufer, ohne WS. `enable_ws=True` → klarer Fehler mit Verweis auf `serve()` |
| Port belegt | Rollen wie heute (Besitzer, beitreten, warten, nächster Port) |
| Beenden | neue Anfragen ablehnen, laufende bis 5 s zu Ende bringen, WS mit Code 1001 schließen |

## 5. Anmeldung und Rechte (E14, E20)

**Wer ist das?** Reihenfolge wie heute: API-Schlüssel, Bearer, Cookie, Gerätevertrauen, sonst anonym. Ein Token in der Adresse zählt nicht mehr. tbjs schickt es bei WS als Subprotokoll, wenn es kein Cookie gibt (Desktop-App).

**localhost** heißt wie heute beim Gerätevertrauen: Gegenstelle ist Loopback, der Host-Name auch, und kein Proxy-Header. Hinter nginx ist also niemand localhost.

| Ziel | Öffentlich, wenn |
|---|---|
| Mod-Funktion (`/api`, `/sse`, `/ws`) | Name beginnt mit `open`, Mod ist als offen eingetragen (S5) oder CloudM-Login-Funktion. Sonst Level wie heute. `api=True` bleibt Pflicht |
| FastTB-Route mit `auth=True/False` | die Angabe an der Route gilt |
| FastTB-App mit `app.auth=True/False` | die Angabe an der App gilt |
| **FastTB ohne Angabe (neu)** | Aufruf von localhost, oder der Name der Funktion beginnt mit `open`. Sonst Anmeldung |
| Login-Seite und ihre Dateien, `/health` | immer |
| `/metrics`, `/live` | nur localhost oder Admin |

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

Zieht in Phase 8 um (E13). `TB.ui`, `TB.utils`, `TB.api`, `TB.user`, `TB.ws`, `TB.sse` behalten ihre Namen. Neu nur: Token als Subprotokoll (§5). `npm run build` liefert die kleine Fassung (N8).

## 12. Manifest

Vorhandene Blöcke bleiben: `workers.http`, `nginx`, `auth.session`. tb_web liest sie direkt, `config.yaml` entfällt.

| Neu | Default | Bedeutung |
|---|---|---|
| `workers.background.min` / `max` | `1` / `4` | Grenzen für §8 |
| `workers.background.keep_days` | `7` | fertige Läufe behalten |

`workers.websocket` und `nginx.max_ws_workers` werden gelesen, aber mit Hinweis ignoriert, bis Phase 8 sie entfernt.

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

## 17. Tests (Phase 5, `tb_web/tests/`, Bereich `web2`, ab Phase 8 `web`)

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

## 18. Bitte bei der Freigabe entscheiden

| # | Frage | Empfehlung |
|---|---|---|
| S1 | Die **isaa UI** setzt heute `auth = False`. Damit wäre sie im internen Netz weiter ohne Anmeldung offen | die Zeile in Phase 8 entfernen, dann gilt die neue Regel |
| S2 | `Kurse`, `llama_lab` und der Doc-Server hören ohne Angabe auf allen Netzwerk-Schnittstellen. Kurse und `llama_lab` verlangen dann eine Anmeldung; der Doc-Server tut das schon | so lassen. Öffentliche Seiten bekommen `auth=False` oder `open`, ebenso `/v1/…` von `llama_lab`: Es prüft eigene Schlüssel |
| S3 | `admin_modules` und `level_requirements` stehen in der Konfiguration, **werden heute aber nicht geprüft** | in v1 so lassen und getrennt entscheiden, sonst sperren wir ungewollt laufende Seiten |
| S4 | Namen `background`, `service`, `runs` | so übernehmen |
| S5 | `mods.open_modules` im Manifest ist **heute wirkungslos** ✔ (landet unter falschem Namen in `config.yaml`). Der Standardwert enthält `CloudM.Auth`. Liest tb_web das Feld einfach direkt, fiele dort die äußere Anmelde-Prüfung für **alle** API-Funktionen weg. Die gelesenen (Profil, Sync-Schlüssel, Geräte-Einladung) prüfen den Nutzer zusätzlich selbst ◆ | Das Feld wirkt wieder, aber `CloudM.*` wird darin nie beachtet; die Login-Funktionen sind ohnehin einzeln freigegeben. Der Standardwert wird in Phase 8 leer |
