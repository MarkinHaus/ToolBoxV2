# code_review — Phase 3: Entscheidungen

Stand: 2026-12-30 · Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md). Lesezeit: 3 Minuten.
Phasenplan: 1 Bestand · 2 Analyse · **▶ 3 Entscheidungen (wartet auf Owner)** · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.

## 1. Entschieden

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Eigener Flow neben `auto_git_commit` | Owner, 30.12. |
| E2 | Eigener Agent in einer Sandbox, er darf Code ausführen und testen | Owner, 30.12. |
| E3 | Geprüft wird: Spec, Verlust/Downgrade, TB-Regeln, unfertige Arbeit, Sicherheit | Owner, 30.12. |
| E4 | Die Analyse-Tools der ToolBox stehen dem Agent zur Verfügung und werden genutzt | Owner, 30.12. |
| E5 | Vorgehen in 9 Phasen, Design zuerst | Owner, 30.12. |

## 2. Fragen an dich

„Alles wie empfohlen“ reicht als Antwort. Sonst nur die Nummern, die anders sein sollen.

| # | Frage | Empfehlung |
|---|---|---|
| Q1 | **Versteckte Fehler:** (a) wie P2 §5: Wegwerf-Kopie, nur Stufe „voll“, je Lauf bestanden/nicht bestanden · (b) nur der feste Testsatz, nicht im Lauf · (c) Idee verwerfen | **a**. b spart Zeit, sagt aber nichts über den einzelnen Lauf |
| Q2 | **Was darf der Reviewer aufhalten?** (a) nichts, nur Bericht · (b) Commit geht immer, der **automatische Push** stoppt bei 🔴 oder „nicht verlässlich“ · (c) auch der Commit | **b**. Lokale Arbeit geht nie verloren, Kaputtes geht nicht raus. `--force-push` übergeht es sichtbar |
| Q3 | **Welche Sandbox?** (a) die vom isaa bench: kein Netz, ToolBox-Pakete sind drin · (b) die AIO-Sandbox wie im isaa loop: Browser und Netz, Pakete müssten erst hinein | **a**, dazu die Kopier-Logik vom isaa loop. b später für Prüfungen im Browser |
| Q4 | **Ohne Docker:** (a) nur Fakten und Lesen, ohne Ausführen, steht so im Bericht · (b) Abbruch · (c) lokal ausführen | **a**. c nur mit ausdrücklichem `--sandbox local` |
| Q5 | **Woher kommt der Auftrag**, gegen den „unfertig“ geprüft wird? | `--task "…"` oder Datei, sonst die `specs.md` des Bausteins und der Phasenbericht. Fehlt alles, steht „Auftrag unbekannt, nicht geprüft“ da |
| Q6 | **Findet er etwas, wer behebt es?** (a) niemand, nur Bericht · (b) isaa auf Knopfdruck | **a** für v1. Das JSON ist so gebaut, dass b später geht |
| Q7 | **Modelle:** A und B mit `$COMPLEXMODEL`, C mit einem anderen? | Ja, per `--model`, `--seed-model` änderbar. Gibt es nur eins, geht es trotzdem und der Bericht nennt es |
| Q8 | **Wo wohnt es?** (a) Paket `mods/isaa/base/review/`, dazu dünner Flow `flows/isaa/code_review.py` · (b) eigener Mod wie `IsaaLoop` | **a**, wie der Bench, dessen Sandbox es nutzt |
| Q9 | **`tb analyze` reparieren** (stiller Ausfall, P1 §2) und um „alt gegen neu“ erweitern, im selben Auftrag? | Ja, sonst sind die Fakten nicht verlässlich |
| Q10 | **Fehler in `auto_git_commit`** (P1 §3) mitbeheben? | Ja, in Phase 8, wenn der Flow ohnehin angeschlossen wird. Löschungen fehlen heute im Commit |

## 3. Bedienung (Entwurf)

Der Flow heißt `code_review`. Der kurze Befehl `tb review` ist neu, weil `tb flow` keine eigenen Schalter durchreicht.

```
tb review                       offene Änderungen, Stufe automatisch
tb review --range master..HEAD  Commits
tb review --full --task "…"     volle Prüfung gegen einen Auftrag
```

```
Code-Review · 14 Dateien · voll · 9 min · Prüfung VERLÄSSLICH (3/3 versteckte Fehler gefunden)

🔴 Verlust    tb_data/cli.py:88     `tb data export --json` ist weg, vorher vorhanden
              Beleg: alt Exit 0, neu Exit 2
🟡 Sicherheit mods/X/api.py:41      Dateiname aus der Anfrage ungeprüft im Pfad
Geprüft: Spec (12 Regeln) · Tests data, manifest: neu rot 0 · Analyse: 2 neu
Nicht geprüft: Windows · 3 alte Fehler, 2 weitere Hinweise im JSON
```

(Beispiel, keine echten Funde.)

## 4. Plan bis Phase 9

| Phase | Ergebnis | Fertig, wenn |
|---|---|---|
| **4 Specs** | `specs.md` aus deinen Antworten | du gibst sie frei |
| **5 Tests** | rot, solange nichts gebaut ist. LLM und `docker` ersetzt, Git und Dateien echt | freigegeben, dann eingefroren |
| **6 Bauen** | a) `tb analyze` alt/neu und laut · b) Kopie und Fakten · c) Agent A und B, Bericht · d) versteckte Fehler | Tests grün. Schon nach b) nutzbar, ganz ohne LLM |
| **7 Validieren** | fester Testsatz mit echten Modellen: Trefferquote, Fehlalarme, Dauer, Tokens | Zahlen liegen vor. Die Ziele aus P2 §4.3 werden bestätigt oder geändert |
| **8 Umstellen** | an `auto_git_commit` angeschlossen, localUI und localCLI (Regel 14), Deutsch und Englisch | der Push stoppt nachweislich bei 🔴 |
| **9 Validieren** | Windows und Linux, 10 echte Commits von dir | du sagst je Fund „stimmt“ oder „Unsinn“. Vorschlag: mindestens 80 % stimmen |

**Abbruchregel für Q1:** Bringt der versteckte Fehler in Phase 7 über 25 % Mehrzeit oder erkennt er schlechte Prüfungen nicht besser als der feste Testsatz, fliegt er aus dem Lauf.
