# tb_web — Phase 7 (Validieren): Bericht

Stand 2026-12-28 · geprüft gegen [`specs.md`](specs.md) · vorher: [`P6_bericht.md`](P6_bericht.md)

**Ergebnis:** Drei Prüfer mit frischem Kontext haben tb_web untersucht: Sicherheit, Code, Specs. Alle Funde mit Folgen sind behoben und haben einen Test. tb_web ist schneller als heute, im übrigen System ist **neu rot 0**. Das bestehende System benutzt tb_web noch nicht, das ist Phase 8.

## 1. Zahlen

| Prüfung | Ergebnis |
|---|---|
| `tb_web`-Tests | 187 grün (vorher 142) |
| Übrige Bereiche, vorher/nachher | **neu rot 0**, 2 neu grün. Hauptlauf 268 → 266 rot |
| Gegenprobe | jeder der 45 neuen Tests ist im Stand vor Phase 7 rot |

**Abnahmewerte (§16)**, alter und neuer Server im selben Lauf, je 4 Runden:

| Wert | Ziel | Gemessen |
|---|---|---|
| FastTB-Route, 8 Aufrufer | mindestens wie waitress | **1 331–1 341** Anfragen/s gegen 976–1 034. Median 5,9 statt 7,3 ms, p99 9,8 statt 17,9 ms |
| 1 000 offene WS, dabei 8 blockierende Aufrufe | Echo ≤ 1 s | 0,25 s |
| Rundruf über mehrere Worker | genau einmal | ja, auch wenn der Vermittler stirbt |
| `runs.start` ≤ 50 ms, Übernahme ≤ 10 s | | ja (Tests) |

## 2. Sicherheit: 22 Funde, alle bearbeitet

| Schwere | Was ging | Jetzt |
|---|---|---|
| hoch | `/ws/raum/{name}` mit dem Namen `open1` war ohne Anmeldung offen | der Name im Code entscheidet |
| hoch | Routen unter `/web/…` und `/main-…` verloren `auth=True` ¹ | Schloss bleibt |
| hoch | `/web/../datei` umging die Anmeldung | 404 |
| hoch | Eingehängte App mit `auth=True` war offen ¹ | bringt ihr Schloss mit |
| hoch | `redirect_after=https://fremd` bekam nach dem Login die Tokens ¹ | nur bekannte Adressen |
| hoch | Fremde konnten die Platte mit Uploads füllen ¹ | Datei weg nach der Antwort |
| mittel | Link auf fremder Seite löst eine Mod-Funktion aus, DNS-Rebinding, Cookie nach dem Abmelden gültig, 700-MB-JSON im Speicher, WS-Client liest nicht, Lauf ohne Nutzer, nginx mit eigenem Port sperrt sich aus, Skript im Nutzernamen, Tokens im nginx-Log | behoben |
| niedrig | Link aus dem Ordner heraus, Fehlertexte und Version sichtbar, Browser-Logs fälschbar, `localhost:1.evil.test` erlaubt | behoben |

¹ steckt auch im heutigen `utils/workers`, das noch läuft.

## 3. Code und Specs

| Fund | Jetzt |
|---|---|
| Ein Lauf, der sich selbst abbricht, startete endlos neu | `fehler` mit Text |
| Ein Dienst, der normal endet, startete nie wieder | startet neu |
| WS-Handler liefen auf wechselnden Loops, Queue und Lock brachen | eine Loop je Handler |
| `run_cpu` hing bei vielen Aufträgen für immer ¹ | alle werden fertig |
| Rundruf ging bei gleichzeitigem Beitritt oder nach Worker-Ausfall verloren | kommt genau einmal |
| Ereignisse eines Dienstes wuchsen ohne Grenze | letzte 1 000 |
| Beenden dauerte mit trägen WS-Clients bis 30 s | unter 6 s |
| bg-Worker wartete beim Beenden auf blockierende Threads | endet sofort nach seiner Frist |
| Ohne tb_com startete der Server halb | läuft, verbindet sich später |
| Lange Mod-Funktionen brachen nach 15 s ab | Grenze aus dem Manifest, bei `/sse` keine |
| Kleineres: Rücksprung verlor `?…`, `ws_port` falsch, Hot-Reload tot, falsche Manifest-Hinweise, `/live` zeigte alles als veraltet | behoben |

**Einfacher:** rund 450 Zeilen ohne Aufrufer sind weg, darunter `session_custom.py` und der ASGI-Weg, der eine nie eingetragene Bibliothek brauchte.

**Bewusst anders gelöst:** `limit_s` zählt je Übernahme (specs §20). Eine geteilte Restzeit müsste jeder Worker laufend mitschreiben.

## 4. Offen und ehrlich gesagt

- Ohne eigenen Test: Beitreten während eines Rundrufs (nur unter Dauerlast sichtbar), Ende des Vertrauens-Threads, Felder von `/live`, Python 3.10.
- Die Umwandlung von Antworten steht noch doppelt, für FastTB und für `/api` (rund 90 Zeilen).
- Nicht geprüft: Windows, macOS, Python 3.10, echte Anmeldung bei Discord oder Google.
- Das Paket (Wheel) habe ich vor den Korrekturen geprüft. Dabei fehlte `tbjs.css`, FastTB startete daraus nicht; das ist behoben. Nach dem Umzug in Phase 8 prüfe ich es erneut.

## 5. Außerhalb von tb_web

| Ort | Fund | Stand |
|---|---|---|
| `tb_data/store.py` | Starten mehrere Prozesse gleichzeitig auf einem frischen `TB_HOME`, scheiterte etwa jeder vierte Start mit `database is locked` | **behoben**, ohne das startet der Server mit mehreren Workern nicht sicher |
| `tests/_helpers.py`, `test_sse.py` | `code()` liest jetzt den Code aus der Schließ-Nachricht; der Test zum Browser-Ende hing von der Reihenfolge ab | angepasst |
| `tb_com` | ein eingefrorener Vermittler wird nicht ersetzt | gemeldet, nicht geändert |
| `mods/CloudM/auth/api_oauth.py` | `login_discord` nimmt eine Antwort ohne `state` an | gemeldet |
| Manifest | `cookie_secure` steht ab Werk auf `false` | gemeldet, auf dem Server einschalten |
