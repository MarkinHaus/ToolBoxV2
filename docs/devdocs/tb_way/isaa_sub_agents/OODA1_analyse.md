# OODA 1 — Ist-Analyse: ISAA Sub-Agents

Stand: `e3a0863`. Code: `toolboxv2/mods/isaa/base/Agent`. Echter Main-Agent, echte Werkzeuge, LLM aus dem `MockRouter`.
**Am Produktcode ist nichts geändert.** Messbericht: `baseline_report.html`.

**Kernbefund:** Den internen Schalter gibt es schon (`_sub_engine_kind()`, `ISAA_SUB_AGENT_ENGINE=v3`, Standard `page`).
Umlegen allein reicht nicht: Unter V3 ist die Schreib-Isolation offen, Resume tut nichts, und der Speicher läuft voll.

## 1. Warum Sub-Agents kein Ergebnis liefern

| # | Befund | Page | V3 | Beleg |
|---|---|---|---|---|
| B1 | Ab Schritt 11 steht die Aufgabe nicht mehr im Prompt | **ja** | nein (auch nach 4 Komprimierungen nicht) | Lauf |
| B2 | Resume nach `max_iterations` macht 0 LLM-Aufrufe und meldet trotzdem „✅ erfolgreich fortgesetzt“ | nein | **ja** | Lauf |
| B3 | `wait_for`-Timeout (300 s) bricht den Sub-Agent ab. Der Text sagt „still running“, Resume findet ihn nicht | ja | ja | Lauf |
| B4 | Ein einziger API-Fehler (503) beendet den Sub-Agent, kein Resume | ja | ja, und der Grund fehlt | Lauf |
| B5 | `final_answer(success=False)`: Das Teilergebnis kommt nicht beim Main-Agent an | ja | ja | Lauf |
| B6 | `wait_for` liefert nur Dateipfade, nie den Antworttext | ja | ja | Lauf |
| B7 | `files_written` nennt geschriebene Dateien nicht: Der Code liest `"files"`, das VFS liefert `"contents"` | ja | ja | Lauf |
| B8 | Leere LLM-Antworten | „completed“ mit leerem Ergebnis | alle 20 Iterationen verbraucht, dann „failed: None“ | Lauf |
| B9 | Main-Agent kommt nicht an Kontext und Verlauf | nein | **ja** | Lauf |

B1 ist sehr wahrscheinlich eine Hauptursache der Unzuverlässigkeit. Mit einem echten LLM ist das nicht geprüft.

## 2. Trennung und Aufräumen

| # | Befund | Page | V3 | Beleg |
|---|---|---|---|---|
| B10 | Sub-Agent kann außerhalb von `output_dir` schreiben (`/evil.txt`) | nein | **ja** | Lauf |
| B11 | Startet ein zweiter Chat Sub-Agents, hängen sie an der Session des ersten Chats | gemeinsamer Code | ja | Lauf |
| B12 | Sessions fertiger Sub-Agents werden nie geschlossen | ja | ja | Lauf |
| B13 | Stream-Puffer ohne Grenze, bei `wait=False` liest ihn niemand | 35 KiB je 30 Aktionen | 94 KiB je 30 Aktionen | Lauf |
| B14 | Token-Zahl je Sub-Agent ist die Summe des ganzen Agenten | nein | **ja** | Lauf |
| B15 | Texte nennen `/sub/…`, der echte Pfad ist `/global/sub/…` | ja | ja | Code gelesen |

## 3. Last

| Sub-Agents | Page: Aktionen/s | V3: Aktionen/s | Page: RSS MB | V3: RSS MB |
|---|---|---|---|---|
| 2 | 42 | 37 | 195 | 260 |
| 50 | 245 | 121 | 374 | 852 |
| 500 | 36 | 57 | 737 | 828 |
| 10 000 bestellt | 39, nur 800 gestartet | 29, nur 1 000 gestartet | 1 633 | 2 202 |
| 2 im Dauerlauf | 45 (183 s) | 14 (274 s) | 350 | **5 006** |

| # | Bremse | Beleg |
|---|---|---|
| L1 | V3: Protokollierung hält alle Schritte samt Nachrichten im RAM, wächst quadratisch | Gegenprobe 2 × 1 000 Aktionen, mit → ohne: 2 321 → 195 MB, 35 → 16 ms/Aktion, längster Stillstand 12 → 0,1 s |
| L2 | V3 je Aktion: Kontext laden ~20 %, Modell-Limit ohne Cache ~14 %, VFS-Baum ~10 %, Narrator ~9 % (obwohl aus), Protokoll ~9 % | Profil, 20 Sub-Agents |
| L3 | Start: Vault-Manifest wird je Session neu geparst (~48 ms), Mount-Poll O(N²), VFS-Baum über ganz `/global` | Profil, 400 Sub-Agents |
| L4 | Page: etwa ein Thread je Sub-Agent | 910 Threads gemessen |

**Grenze:** 10 000 × 200 sind 2 Mio. Aktionen. Ein Python-Prozess braucht dafür bei 1 ms CPU je Aktion etwa 33 min, bei 10 ms 5,6 h.
Heute sind es unter V3 bei kleinen Stufen 8–13 ms.

## 4. Gefunden, nicht geändert

| Fund | Stelle |
|---|---|
| 20 Tests sind schon vorher rot (78 grün, 2 übersprungen). Liste: `messung/tests_vorher_rot.txt` | `tb --test isaa --fast`, Auswahl Sub-Agent/Engine |
| `compress_partial` gibt je nach Zweig 2 oder 3 Werte zurück; der Aufrufer erwartet 3. 8 der 20 roten Tests erwarten 2 | `execution_engine.py` |
| `DEFAULT_MAX_HISTORY_LENGTH` wird als Text gelesen → `commit_run_slow failed` in jedem Lauf | `flow_agent.py:508` |
| Cloud-Embedding schlägt immer fehl: `smart_embed()` kennt `api_base` nicht | `extras/adapter.py:139` |
| `page/tests` fehlt, die Page-Tests überspringen sich still | `test_page/` |

## 5. Fragen an den Owner

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| Q1 | Wann ist „10k“ erreicht? | a) 10k gleichzeitig aktiv in einem Prozess, RAM begrenzt, alle Ergebnisse korrekt; Dauer hängt an der CPU · b) zusätzlich auf mehrere Prozesse verteilen | a |
| Q2 | Was wird aus Page für Sub-Agents? | a) V3 ist Standard, Page bleibt per Schalter · b) Page-Pfad entfernen | a |
| Q3 | Was macht ein `wait_for`-Timeout? | a) nur das Warten endet, der Sub-Agent läuft weiter · b) Sub-Agent pausiert, Resume möglich | a |
| Q4 | Was passiert bei einem API-Fehler? | a) 3 Versuche mit wachsender Pause, danach pausiert und per Resume fortsetzbar · b) sofort pausiert | a |
| Q5 | Wie liest der Main-Agent den Sub-Kontext? | a) nur lesbare Dateien im VFS (Zusammenfassung, Verlauf), Pfad steht im Status · b) neues Werkzeug `sub_agent_context` | a: kein neues Werkzeug, wie bei Page |
| Q6 | Protokoll der Sub-Agents? | a) alle Schritte auf Platte, nur die letzten im RAM · b) für Sub-Agents aus | a |
| Q7 | Freigaben für Specs, Tests und Bauen? | a) einzeln · b) gebündelt, ein Commit je Schritt | b, wie bei `isaa_bench` |

## 6. Nicht geprüft

Echtes LLM (Anbieter aus der Umgebung nicht erreichbar), Narrator, Docker und LSP (waren aus), volle ISAA-Testsuite.
Page und V3 liefen je Stufe gleichzeitig auf 4 Kernen. Resume nach dem Zeitlimit des Sub-Agents selbst (1 800 s) ist nur im Code gelesen.
