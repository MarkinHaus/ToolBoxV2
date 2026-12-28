# tb_web — Phase 3: Karte und Entscheidungen (offen)

Stand: 2026-12-28 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md). Jede Antwort bekommt eine E-Nummer und kommt in Phase 4 in `specs.md`.
✔ = hier ausgeführt · ◆ = im Code gelesen

**Phasen:** 1 Bestand · 2 Analyse · **▶ 3 Entscheidungen (mit Owner)** · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren

## 1. Zielsatz

> **tb_web ist das, was heute in `utils/workers` liegt, nur sauber, einfacher und einheitlich. FastTB wird damit ein starkes und einfaches internes Framework: lokal zum schnellen Debuggen, auf dem Server für viele Nutzer.**

## 2. Karte

![Karte tb_web](karte.svg)

| Teil | Aufgabe | Lokal | Server |
|---|---|---|---|
| nginx | TLS, `dist` und tbjs ausliefern, bremsen, verteilen | – | ja |
| **Typ 1** Web-Worker | HTTP, WS und SSE auf einem Port; kurz und schnell | 1, im Prozess der App | n |
| **Typ 2** bg-Worker | lange Läufe und 24/7-Dienste | im selben Prozess, auf Wunsch eigener | m, unabhängig von n |
| tb_com | Aufträge, Fortschritt, Rundruf | ja | ja |
| tb_data | Zustand, Laufliste, Zwischenstände, Ergebnisse | ja | ja |

## 3. Entschieden

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Umfang: tbjs, http_worker, ws_worker, FastTB | Owner, 28.12. |
| E2 | tb_web importiert nichts aus `utils`, nur aus anderen `tb_*` | Owner, 28.12. |
| E3 | tb_web benutzt tb_com | Owner, 28.12. |
| E4 | **Die App kommt aus `get_app` und wird hineingereicht.** Ersetzt meine Empfehlung „App in eigenem Prozess“ (P2 §2, Weg A) | Owner, 28.12. |
| E5 | Der Umzug der App nach `tb_core` ist wichtig, aber nicht Teil dieses Auftrags | Owner, 28.12. |
| E6 | **HTTP und WS laufen in einem Worker** | Owner, 28.12. |
| E7 | **Zwei Umgebungen:** lokal (localhost, kleines internes Netz) und Server hinter nginx | Owner, 28.12. |
| E8 | **Zwei Worker-Typen:** direkt antworten und lange arbeiten. Beide wachsen getrennt | Owner, 28.12. |
| E9 | Zustand je Anfrage kommt aus tb_data; Änderungen und Aufgaben laufen über tb_com | Owner, 28.12. |
| E10 | FastTB baut darauf auf, seine Schnittstelle **bleibt gleich**. Dazu kommen bg-Aufgaben und 24/7-Dienste | Owner, 28.12. |
| E11 | Eine laufende Aufgabe, etwa ein Agentenlauf, lässt sich an einen bg-Worker geben und wieder holen | Owner, 28.12. |
| E12 | Von der Verwaltung zieht nur der nginx-Teil um | P2 Frage 3, angenommen |
| E13 | Der tbjs-Quellcode zieht in Phase 8 nach `tb_web/` | P2 Frage 5, angenommen |
| E14 | Gültiges Cookie zuerst; kein Token mehr in der Adresse | P2 Frage 6, angenommen |
| E15 | nginx-Start (N1), Kopfzeilen (N4), tbjs-Build (N8) vorab als eigener kleiner Auftrag | P2 Frage 7, angenommen; noch nicht begonnen |

Durch E4 überholt: P2-Fragen 2 (Gegenstück in `tb_core`) und 4 (ein App-Prozess).

## 4. Was dadurch einfacher wird

- **Die Brücke zwischen HTTP und WS entfällt.** Der Worker, der die Verbindung hält, bearbeitet auch die Nachricht. Damit fallen `ws_bridge`, der alte Bus und der Fehler „jede Nachricht doppelt“ (B2) weg.
- tb_com wird zwischen Web-Workern nur noch für den Rundruf gebraucht.
- Eine Routentabelle für HTTP, WS, SSE und FastTB (B5, B6).
- nginx kennt nur noch eine Gruppe von Workern statt zwei.

**Der Preis:** Zustand im Speicher eines Mods gilt nur in einem Worker. Auf dem Server muss er nach tb_data, sonst sieht der nächste Klick einen anderen Stand. Minu hält heute Sitzungen im Speicher; das gehört in Phase 8.

## 5. Geprüft ✔

| Frage | Ergebnis |
|---|---|
| Geht HTTP + WS auf einem Port? | ja. 300 WS-Verbindungen antworten in rund 90 ms, während 8 HTTP-Aufrufe blockieren |
| Wie schnell? (leere Antwort, ein Prozess) | `aiohttp` 3 120/s, `uvicorn` 2 331/s, heute `waitress` 1 717/s ohne WS |
| Läuft ein Lauf weiter, wenn der Auftraggeber stirbt? | ja, 10 von 10 Schritten; andere Prozesse sehen den Fortschritt |
| Kann ein **anderer** Prozess das Ergebnis über tb_com abholen? | **nein**, `KeyError`: Nur der Auftraggeber darf es |
| Hilft ein nachgestarteter bg-Worker bei voller Schlange? | **nein**: tb_com teilt sofort fest zu, der neue Worker bekam keine der 6 Aufgaben |
| Dasselbe mit einer **Laufliste in tb_data** | ja: Der zweite Worker half sofort mit. Nach hartem Beenden des ersten übernahm er dessen Lauf am Zwischenstand; 8 von 8 fertig, jeder Schritt genau einmal |
| Kann ein Agentenlauf umziehen? | Bausteine sind in `isaa` da: `pause`, `to_checkpoint`, `from_checkpoint`, `resume_from_disk` ◆. Der Umzug zwischen Prozessen ist nicht ausprobiert |

## 6. Skizze: FastTB mit bg-Aufgaben (Namen offen)

```python
app = FastTB("Berichte")

@app.background("bericht")                 # läuft im bg-Worker
async def bericht(run, thema):
    run.progress(0.4, "lese Quellen")
    await run.save({"kapitel": 2})         # Zwischenstand, ab hier geht es nach Absturz weiter
    return text

@app.service("wächter")                    # 24/7, wird bei Absturz neu gestartet
async def waechter(run): ...

@app.post("/bericht")
async def start(thema: str):
    run = await app.runs.start("bericht", thema=thema)
    return {"run": run.id}                 # später: app.runs.get(id) → Stand, Fortschritt, Ergebnis
```

Lokal läuft das ohne Einstellung im selben Prozess, auf dem Server im bg-Worker. Der Code bleibt gleich.

## 7. Offene Fragen

| # | Frage | Empfehlung |
|---|---|---|
| K1 | **Wo warten die Läufe?** In der Laufliste (tb_data) oder in tb_com? | Laufliste. tb_com weckt die Worker und überträgt Fortschritt und Abbruch. So kann jeder Worker holen, und nichts geht beim Absturz verloren |
| K2 | **bg-Worker stirbt mitten im Lauf:** Fehler oder weitermachen? | Mit Zwischenstand macht ein anderer weiter, ohne kommt ein klarer Fehler. Sonst könnte etwas unbemerkt doppelt passieren |
| K3 | **Ein Server oder mehrere?** | v1: ein Server. tb_data ist eine Datei je Rechner; mehrere Server brauchen erst eine Regel, wer den Zustand führt |
| K4 | **Wer startet mehr bg-Worker?** | die vorhandene Verwaltung (`tb workers`), mit Unter- und Obergrenze im Manifest. tb_web meldet nur, wie viele Läufe warten |
| K5 | **Internes Netz ohne nginx:** Anmeldung nötig? | localhost ohne, sobald andere Rechner zugreifen können mit |
| K6 | **Server-Basis:** `aiohttp` oder `uvicorn`? | `aiohttp`: schon Abhängigkeit, kann beides, hier am schnellsten |

Nicht geprüft: TLS, Desktop, Docker, Windows, echte Mod-Aufrufe im gemeinsamen Worker.
