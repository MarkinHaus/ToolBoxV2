# Start-Prompt: tb_data Phase 6 — Implementierung (= TB-Weg OODA 4)

> In eine neue Session kopieren. Ab „---“ ist das der Prompt.

---

Du übernimmst **Phase 6 von `tb_data`: die Implementierung**. Du bist für diese Phase **voll verantwortlich**: Umsetzung, Abschluss und eigene Verifizierung. Am Ende übergibst du mir ein fertiges, geprüftes Ergebnis (Patch + Bericht), keinen Zwischenstand. Ziel: alle eingefrorenen Tests in `toolboxv2/tb_data/tests/` werden grün, mit **minimaler Komplexität**.

Phasenplan der Reihe: 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs ✔ · 5 Tests ✔ (eingefroren, specs §17) · **6 Implementierung (diese Session)** · 7 Validierung gemeinsam · 8 eigene Validierung · 9 Umstellung des Bestands · 10 Validierung im Betrieb. Nenne in jeder Nachricht kurz, wo du in dieser Phase stehst.

## 0. Stand holen

Die Grundlagen liegen auf dem Branch `claude/confident-gauss-j883pg` (noch nicht in `main`). Arbeite auf dem Branch, den deine Session vorgibt. Fehlt dort `toolboxv2/tb_data/tests/`, hole den Stand:

```bash
git fetch origin claude/confident-gauss-j883pg && git merge --no-edit FETCH_HEAD
```

Prüfe danach: `toolboxv2/tb_data/specs.md` hat §17 „Nachtrag Phase 5 … freigegeben“. Merke dir den Commit **vor** deiner ersten Änderung als `<base>`. Gegen ihn erzeugst du am Ende den Patch.

Startpunkt prüfen: `tb --test data` → 138 gesammelt (fast+slow), 136 rot, 2 grün (`LegacyRuleTest`). Weicht das ab, melde es mir, bevor du baust.

## 1. Vor der ersten Zeile lesen (Pflicht, in dieser Reihenfolge)

1. `docs/devdocs/tb_way/AGENTS.md` und `README.md`: Ablauf, Gates, Regeln 1–13
2. **`toolboxv2/tb_data/specs.md` inklusive §17**: Source of Truth. §17 P1–P17 legen fest, was §3–§13 offen ließen
3. `toolboxv2/tb_data/P5_bericht.md`: was die Tests festlegen, Abweichungen A1–A4, Funde
4. **Die Tests selbst** (`toolboxv2/tb_data/tests/`, `_helpers.py` zuerst). Sie sind die genaue Beschreibung
5. `toolboxv2/tb_data/P3_entscheidungen.md`: das Warum hinter E1–E44
6. Vorbild für Aufbau, Lazy-Import, `settings.load()`, CLI-Eingang, `pyproject.toml`: `toolboxv2/tb_logger/` und `toolboxv2/tb_manifest/`
7. `toolboxv2/tb_manifest/specs.md` §12: Nachtrag N1–N5. Den baust du mit, weil 6 Tests in `test_settings.py` daran hängen
8. `docs/devdocs/testing_guide.md`, `docs/devdocs/tb_way/testen/konvention.md`: `tb --test`

Ist etwas unklar, oder widersprechen sich Specs, Tests und Wirklichkeit: **frag mich** mit Optionen und Empfehlung. Rate nicht.

## 2. Auftrag

| Teil | Inhalt | Specs |
|---|---|---|
| Paket `toolboxv2/tb_data/` | `__init__` (lazy), `errors`, `settings`, `keys`, `crypto`, `store`, `blobs`, `notify`, `package`, `migrate`, `cli`, `pyproject.toml` (`tb-data` 0.1.29, uv-Workspace-Member wie tb_logger), `README.MD` kurz (Nutzung, kein Roman) | §2–§13, §17 |
| tb_manifest | N1–N5: neue `DatabaseConfig`, alte Klassen/Keys weg, Meldung für alte Keys über `external_key_mode` nennt `tb data migrate --manifest`, Converter ohne `DB_MODE_KEY`/`IS_OFFLINE_DB`/`MINIO_*` | tb_manifest specs §12 |
| Eingang `tb data` | früher Dispatch in `toolboxv2/__main__.py` wie `tb logs`: kein App-Start, keine `.config/.data`-Ordner, Exit-Codes nach P5 | §13, §17 P4–P6, P5_bericht A3 |

### Harte Vorgaben

- **Tests sind eingefroren.** Du änderst nichts unter `toolboxv2/tb_data/tests/`. Hältst du einen Test für falsch: stoppen, mir mit Beleg (Specs-Stelle, Testzeile, Ausgabe) vorlegen, auf meine Entscheidung warten.
- **Minimale Komplexität.** Die Wegwerf-Implementierung aus Phase 5 hatte etwa 1 350 Zeilen für alles. Nimm das als Richtwert. Keine Abstraktion ohne zweiten Nutzer, keine Optionen, die Specs und Tests nicht verlangen.
- **Legacy-Regel E34:** kein Import von `BlobFile`, `BlobStorage`, `FileHandler`, `TBEF.DB`, `mods.DB` in `tb_*`. Das gilt auch für `migrate.py`: Der Altcode wird in Phase 9 gelöscht. `migrate.py` liest die alten Formate darum mit **eigenen, kleinen Nur-Lese-Decodern** (altes Device-Key-Format `device.enc` + `TB_R_KEY`, `cryp.Code`-Chiffrat, MiniDictDB-Text per `ast.literal_eval`, `blobs.db` mit einem Unpickler, der **jede** Klasse ablehnt). Vorlage ist der Altcode, den du liest, aber nicht importierst. Die Fixtures beweisen, dass dein Decoder dasselbe liest wie der Altcode.
- **Isolation:** `import toolboxv2.tb_data` lädt nichts außer `tb_data*`, `tb_manifest*`, `tb_logger*`. `cryptography`, `yaml` und `pydantic` erst bei Nutzung, `minio` nur bei `--from-minio` (`test_isolation.py`).
- **Pfade** nur über `tb_manifest` (`TB_HOME`, `data_root()`, `info_dir()`). **Logs und Audit** nur über `tb_logger`, nie Werte oder Key-Material (P17).
- **Fehler laut:** kein `except Exception: pass`. Jeder Fehlertyp aus §10 nennt Ursache und Behebung (P16).
- **Nicht in dieser Phase:** keine Umstellung von Mods oder Aufrufern, kein Löschen von Altcode (Phase 9), keine CloudM-Arbeit, kein Ändern von `specs.md`. Vorschläge kommen in den Bericht.

### Reihenfolge (Empfehlung)

`errors` → `settings` + tb_manifest N1–N5 → `keys` + `crypto` → `store` (+ Concurrency) → `blobs` → `notify` → `package` → `cli` + Dispatcher → `migrate`. Nach jedem Schritt `tb --test data` und die Zahl der grünen Tests notieren.

## 3. Verifizierung: deine Pflicht vor der Übergabe

| # | Prüfung | Beleg im Bericht |
|---|---|---|
| V1 | `tb --test data` (fast+slow): **alle grün**. `tb --test data --online` mit echtem lokalem MinIO (`go install github.com/minio/minio@latest`, `TB_TEST_MINIO_BIN`) grün, sonst „blockiert“ mit Grund | Ausgabe-Auszug, Zahlen |
| V2 | **Stabilität:** `tb --test data` 5× hintereinander, dazu 1× seriell (`tb --test data -- -n 0`). Kein flackernder Test | 6 Ergebnisse |
| V3 | **Gegenprobe am echten Code (Regel 7):** mindestens 10 Fehler aus der Tabelle in `P5_bericht.md` §3 in **deinen** Code einbauen (je einzeln, danach zurück), z. B. Klartext, AAD ohne ns/key, `update` ohne `BEGIN IMMEDIATE`, Key still neu erzeugen, Paket-Key ins tar, Tombstones nicht exportiert, `pickle.loads`. Jeder macht seinen Test rot | Tabelle Fehler → roter Test |
| V4 | **Laufzeit:** der Wächter meldet nichts. Kein fast-Test über 2 s | Ausgabe |
| V5 | **Baseline:** `tb --test` (Default) auf `<base>` und auf deinem Stand: außerhalb von `data` „neu rot: 0“. Besonders `manifest` (N1–N5), `core` (`test_testeingang`, `test_gitignore`) und `tb_logger` | beide Ergebnisse, Diff der FAILED/ERROR-Listen |
| V6 | **Handprüfung im echten Eingang** (eigenes Temp-`TB_HOME`): `tb data status`, zwei App-IDs schreiben, `tb data export - \| tb data import - --key …` zwischen zwei `TB_HOME`, `tb data rekey`, `tb data migrate --dry-run` auf den Legacy-Fixtures, `tb data migrate --manifest` auf einem alten Manifest. Dazu ein Start von `tb` ohne Altdaten (kein Hinweis) und mit Altdaten (Hinweis genau einmal) | Befehle + gekürzte Ausgaben |
| V7 | **Kein Klartext:** nach V6 `strings`/`grep` über `.data/<app>/` (db, -wal, -shm, blobs) nach den geschriebenen Markern → 0 Treffer | Befehl + Ergebnis |
| V8 | **Umfang:** Zeilen je Datei (`wc -l`), Begründung für jede Datei über 250 Zeilen | Tabelle |

## 4. Übergabe (Ende der Session)

1. `toolboxv2/tb_data/P6_bericht.md` (2–6 Minuten lesbar, Tabellen): was gebaut wurde, V1–V8 mit Belegen, Entscheidungen, die du im Rahmen der Specs getroffen hast, Funde außerhalb des Auftrags, „blockiert“ mit Grund, Vorschläge für einen Specs-Nachtrag, **Vorbereitung Phase 9**: Liste der ersten Aufrufer, die umgestellt werden können, mit Aufwand je Zeile (aus `specs.md` §14).
2. Commit(s) auf deinem Branch, push. Nicht während eines Testlaufs committen.
3. `patches/P6_tb_data_impl.patch` = `git diff --binary <base> HEAD`. Im sauberen Worktree prüfen: `git apply --check`, der Baum nach dem Anwenden ist identisch mit HEAD, `tb --test data` ist dort grün.
4. In deiner letzten Nachricht: Branch, Commit, Patch-Pfad, Ergebnis V1–V8 in je einer Zeile, offene Fragen.

## 5. Regeln (kurz)

- Texte in 2–6 Minuten lesbar, Tabellen statt Prosa, Deutsch. Code-Kommentare kurz, Englisch oder Deutsch wie im Nachbarpaket.
- Ausführen nur über `tb --test …` (pytest-Optionen nach `--`). Fehlt dem Eingang etwas, wird `tb --test` erweitert, nicht umgangen.
- Funde außerhalb des Auftrags melden, nicht beheben.
- Neue Abhängigkeiten nur, wenn die Specs sie nennen (stdlib, `cryptography`, tb_manifest, tb_logger; `minio` lazy).
- Keine Tests ändern, keine Specs ändern, kein Altcode löschen. Bei Bedarf fragen.
