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
