# OODA 5 – Betrieb: Messung nach den Fixes

Gleiche Stufen, gleiche Zeitfenster, gleicher Rechner wie in OODA 1. Diagramme: `baseline_report.html`.

## 1. Lohnt sich V3?

**Ja.** Die 5 GB waren ein Leck, das jetzt behoben ist. Beim Speicher liegen V3 und page im Dauerlauf fast gleichauf. page bleibt sparsamer bei der CPU und ist per Schalter da.

| 2 Subs, mindestens 3 min und 1.000 Aktionen | page vorher | page jetzt | V3 vorher | V3 jetzt |
|---|---|---|---|---|
| RAM Spitze | 350 MB | 200 MB | **5.008 MB** | **214 MB** |
| Aktionen | 8.305 | 8.218 | 3.786 | 4.072 |
| CPU je Aktion | 3,9 ms | 3,9 ms | 66 ms | 36 ms |
| Längster Stillstand | 2,5 s | 0,3 s | 46 s | 0,6 s |
| Geschrieben | 360 MB | 325 MB | 3.553 MB | 441 MB |

## 2. Viele Sub-Agents

| Subs | page Aktionen/s vorher → jetzt | page MB | V3 Aktionen/s vorher → jetzt | V3 MB |
|---|---|---|---|---|
| 2 | 42 → 42 | 195 → 174 | 37 → 44 | 260 → 177 |
| 50 | 245 → 386 | 374 → 225 | 121 → 160 | 852 → 237 |
| 500 | 36 → 387 | 737 → 436 | 57 → 209 | 828 → 726 |
| 1.000 | 32 → 340, jetzt alle gestartet | 799 → 626 | 23 → 178, jetzt alle gestartet | 1.038 → 1.185 |
| 10.000 bestellt | 39 → 271, gestartet 800 → 2.000 | 1.633 → 1.092 | 29 → 131, gestartet 1.000 → 2.300 | 2.202 → 2.202 |

Ab 1.000 ist V3 nicht kleiner, weil jetzt mehr Subs gleichzeitig laufen. Je laufendem Sub sind es etwa 1 MB.

## 3. Grenzen

| Grenze | Bedeutung |
|---|---|
| 10.000 gleichzeitig sind nicht erreicht | In 120 s starten rund 2.000–2.300. Ein Python-Prozess nutzt nur einen Kern |
| V3-CPU steigt mit der Länge eines Laufs | rund 10 ms je Aktion am Anfang, über 100 ms nach etwa 1.800 Schritten. Der Verlauf bleibt voll erhalten, das habe ich nicht eingeschränkt |
| Gemessen mit MockRouter | Echte LLM-Anbieter, Wheel, Installer, Tauri und Docker sind **nicht geprüft** |

## 4. Patches

Reihenfolge `patches/OODA1` bis `OODA5_isaa_sub_agents.patch`, oder alles in einem: `patches/OODA_gesamt_isaa_sub_agents.patch`. Basis ist `master` auf `e3a0863`.

## 5. Nachtrag: getrennte Agenten

Je Agent eine eigene `FlowAgent`-Instanz, kein Main-Agent darüber, alle in einem Prozess (`bench_sub_agents.py --raw`). Diagramme: `baseline_report.html`, Abschnitt „Getrennte Agenten“.

| LLM-Antwort nach 2–8 s | V3 vorher | V3 jetzt | page jetzt |
|---|---|---|---|
| 1.000 Agenten, alle gestartet nach | nicht in 120 s (885) | 49 s | 61 s |
| CPU am Ende | 95 % | 63 % | 87 % |
| RAM | 1.142 MB | 1.094 MB | 1.588 MB |
| 1.500 Agenten | nicht gemessen | alle laufen, CPU 88 %, 1.578 MB | nicht gemessen |
| 2.000 Agenten | nicht gemessen | 1.770 in 180 s | Abbruch bei Agent 1.533, zu viele offene Dateien |

Grenzen, gefunden (die ersten beiden sind mit `OODA7_bericht.md` behoben):

| Grenze | Beleg | Stelle |
|---|---|---|
| Offene Dateien: 7 je V3-Agent, 13 je page-Agent | Bei `ulimit -n 1024` bricht V3 bei Agent 141 ab, page spätestens bei Agent 100. Ohne Limit laufen dieselben 200 V3-Agenten fehlerfrei | `hybrid_memory.py` hält je Agent 2–3 SQLite-Datenbanken offen |
| Gemeinsames `/global` bremst quadratisch | 250 Agenten: 242 Aktionen/s mit eigenen Dateien, 12 mit `/global`. Geschrieben 386 gegen 5.132 MB | `vfs_memory_bridge.py`, `backfill`: jeder neue Agent liest alle `/global`-Dateien erneut in sein eigenes Gedächtnis ein |
| page: ein Thread je Agent | 1.014 Threads bei 1.000 Agenten, V3 14 | page-Engine, nur bei getrennten Agenten, nicht bei Sub-Agents |
