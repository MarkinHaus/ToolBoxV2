# code_review — Phase 3: Entscheidungen

Stand: 2026-12-30 · **Abgeschlossen**, der Owner hat Q1–Q10 beantwortet. Weiter in [`specs.md`](specs.md). Lesezeit: 2 Minuten.
Phasenplan: 1 Bestand · 2 Analyse · **▶ 3 Entscheidungen** · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Eigener Flow neben `auto_git_commit` | Owner |
| E2 | Eigener Agent in einer Sandbox, er darf Code ausführen und testen | Owner |
| E3 | Geprüft wird: Spec, Verlust/Downgrade, TB-Regeln, unfertige Arbeit, Sicherheit | Owner |
| E4 | Die Analyse-Tools der ToolBox stehen dem Agent zur Verfügung und werden genutzt | Owner |
| E5 | Vorgehen in 9 Phasen, Design zuerst | Owner |
| E6 | **Kein eigener Befehl.** Start über `tb -m review` | Owner, ersetzt den Entwurf `tb review` |
| E7 | Versteckte Fehler in der Wegwerf-Kopie, nur Stufe „voll“, je Lauf bestanden oder nicht | Q1 a |
| E8 | Der Reviewer prüft und macht **Verbesserungsvorschläge**. Er committet nichts und pusht nichts, auch nicht über `auto_git_commit` | Q2 |
| E9 | Sandbox vom isaa loop, also die von isaa selbst | Q3 |
| E10 | Ohne Docker wird nichts ausgeführt. Nur mit ausdrücklichem `local` läuft es auf dem Rechner, in einem **eigenen Ordner**. Dort darf der Agent auch ändern und Fehler einbauen, um zu sehen, ob die Tests sie finden | Q4 |
| E11 | Ohne Auftrag gilt die Standardprüfung: vorhandene Tests, Regeln, `specs.md` | Q5 |
| E12 | Beheben kann ein **gezielt gebauter Agent** mit allen Infos zum Fund, nie der `self`-Agent | Q6 b |
| E13 | Modelle aus dem Manifest. Abweichen per `model`, `fast`, `complex` oder in den Einstellungen. Es wird **nicht** bei jedem Lauf gefragt | Q7 |
| E14 | Code in `flows/isaa/code_review.py`, was nicht hineinpasst in `mods/isaa/extras/review/` | Q8 |
| E15 | `tb analyze` wird umfänglich repariert und erweitert, durch einen parallelen Subagenten | Q9 |
| E16 | `auto_git_commit`: Löschungen beheben (erledigt). Unversionierte Dateien bleiben draußen. Übrige Fehler als Liste: [P1 §3](P1_bestand.md) | Q10 |
