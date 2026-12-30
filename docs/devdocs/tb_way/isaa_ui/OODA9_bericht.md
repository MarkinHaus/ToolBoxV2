# OODA 9 – Isaa-UI: Agent sehen und steuern

Entscheidungen und Schnittstelle: [`specs.md`](specs.md). Basis: Master `3d023a1` (enthält OODA 8).

## 1. Die drei Fehler

| Fehler | Ursache | Jetzt |
|---|---|---|
| Antworten der Sub-Agents landen im Chat und beenden den Lauf | die Bridge behandelte ihre Meldungen wie die des Hauptagenten | sie erscheinen nur noch rechts unter „Sub-Agents“ |
| Rollback ließ Dateien und Gedächtnis stehen | es wurde nur der Chat gekürzt | Dateien, Verlauf, Langzeitgedächtnis und Sub-Agents gehen mit zurück |
| Jobs: „NaN min“, falsche Art | Zeit kam als Text, Art war falsch gesetzt | Dauer und Art stimmen |

## 2. Neu in der UI

| Wunsch | Umsetzung |
|---|---|
| Aufgaben, Notizen, Sub-Agents, Jobs neben dem Chat | einklappbare Leiste rechts; Sub-Agents und Notizen sind anklickbare Karten |
| Pausieren, Fortsetzen, „Weiter“ nach dem Schrittlimit | Leiste über der Eingabe, auch nach einem Neustart |
| Hinweis an den laufenden Agenten | einfach schreiben und senden, der nächste Schritt liest ihn |
| Gedanke, Phase, Schritt, Kontext-Füllstand | dieselbe Leiste |
| Einzelnen Sub-Agent stoppen | Knopf auf der Karte; fortsetzen ebenso |
| Grund, wenn offene Notizen den Abschluss verhindern | eigener Kasten im Chat mit den offenen Punkten |
| Engine-Einstellungen | alle Felder aus `isaa.engine`, auch `sub_agent_engine`; eine Env, die den Wert überstimmt, wird genannt |

Alle neuen Texte gibt es auf Deutsch und Englisch. Sie stehen in `ui/static/i18n.js` und in den Dateien der UI, nicht in `en.json`; der Wächter `test_language.py` prüft sie deshalb nicht.

## 3. Unterwegs behoben

| Fund | Wirkung |
|---|---|
| `DEFAULT_MAX_HISTORY_LENGTH` als Text statt Zahl | die Zusammenfassung eines Laufs wurde nie gespeichert |
| Zwei Prozesse mit derselben `jobs.json` | Jobs liefen doppelt oder überschrieben sich; jetzt feuert einer, der andere übernimmt |
| Mehrere Chats an einem Agenten | das Notiz-Gate konnte die Notizen eines anderen Chats prüfen |
| Datei anhängen | schlug immer still fehl; ein zweiter Anhang mit gleichem Namen bekommt jetzt einen eigenen Namen |
| Fehlgeschlagener Job | stand als „erfolgreich“ da |
| Absturz eines Laufs | war im Chat unsichtbar |
| Tabellenköpfe im hellen Design | waren unlesbar |

## 4. Prüfungen

Zu jeder Prüfung gehört eine Gegenprobe gegen den alten Stand.

| Prüfung | Ergebnis |
|---|---|
| isaa-Tests im Vergleich zum Master `3d023a1` | neu rot: **0** (Gedächtnis/VFS/Session 1420 bestanden, übriges 2064, Engine-Tests 90) |
| Schon auf dem Master rot | 11 + 172, dieselben Namen |
| Neue Tests der UI-Routen, der Laufsteuerung und der Jobs | alle grün; auf dem alten Code rot |
| Fester Beispiellauf vorher und nachher | alle 56 Modellaufrufe zeichengleich |
| Oberfläche im Browser | Laufsteuerung und Chat 153 von 153, Seitenleiste 151 von 151 |
| Agent-Lauf im Worker (`test_agent_runs.py`) | 7 von 7, vor dem Zusammenführen mit dem Master |
| Validierung durch einen eigenen Agenten am echten Server | erste Runde 14 Funde, alle behoben; zweite Runde: nichts Blockierendes |
| Zustand abrufen bei 10.000 Sub-Agents | 37 ms und 82 KB statt 188 ms und 4,7 MB |

Der Validator hat Server, Browser, Neustart, SIGKILL und zwei gleichzeitige Prozesse echt benutzt. Das Sprachmodell war ein Skript, kein echter Anbieter. Pause und „Weiter“ über einen Neustart hinweg wiederholten keinen Schritt.

Übrig sind diese kleinen Punkte:

| Fund | |
|---|---|
| Rollback mitten in einem Zug | auch davor gestartete Sub-Agents dieses Zugs verlieren „Fortsetzen“ |
| Absturz eines Laufs, danach Server-Neustart | Fehler bleibt sichtbar, „Weiter“ fehlt |
| Sub-Agent mit dauerhaftem Anbieterfehler | steht als „Pausiert“ statt „Fehlgeschlagen“ |
| Abbrechen, während das Modell antwortet | kann etwa 5 s dauern |
| Statuszeile des Erzählers | meist englisch, sie kommt vom Modell |

## 5. Grenzen

- Sub-Agents lassen sich nach einem Neustart nicht fortsetzen, ihr Kontext liegt im Arbeitsspeicher.
- Nach einem Neustart nimmt ein Rollback die Dateien nicht zurück. Die UI sagt das.
- Ein Rollback nimmt auch eigene Änderungen im Editor zurück, die nach dieser Stelle kamen.
- Hinweise, die ein pausierter Lauf noch nicht gelesen hat, gehen bei einem Neustart verloren.
- Mit der Page-Engine als Hauptagent gibt es kein „Weiter“; ein Hinweis wird dort zur nächsten Nachricht.
- Jobs starten in der UI mit der ersten geöffneten Seite.

## 6. Gemeldet, nicht geändert

| Fund | |
|---|---|
| `tb_web/tbjs/dist/tbjs.css` fehlt im Repo (`dist/` ist ignoriert) | aus einem frischen Klon startet der UI-Server nicht |
| `adviser_mode` | wird nirgends gelesen, der Schalter wirkt nicht; die UI sagt es |
| Env aus Einrichtung und Vorlage (`MAX_DYNAMIC_TOOLS`, `ISAA_TASKMAP_PREINJECT`) | überstimmt das Manifest; die UI zeigt es an |
| `notes_gate`, `taskmap_preinject` | wirken erst nach einem Neustart |
| Neuer Intervall-Job feuert sofort; neuer Cron-Job ebenso, wenn seine Zeit heute schon war | |
| Ohne `croniter` feuern Cron-Jobs nie | die UI lehnt sie mit Grund ab |
| `vfs_v2.revert_delta` | löscht Dateien, deren alter Inhalt nie geladen war; der Rollback umgeht das |
| `self`: Job- und Code-Werkzeuge | lassen sich nicht dauerhaft abschalten |
