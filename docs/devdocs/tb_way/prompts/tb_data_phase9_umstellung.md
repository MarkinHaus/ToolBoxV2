# Start-Prompt: tb_data Phase 9 — Umstellung des Bestands (= TB-Weg OODA 4, zweiter Teil)

> In eine neue Session kopieren. Ab „---“ ist das der Prompt.

---

Du übernimmst **Phase 9 von `tb_data`: die Umstellung des Bestands**. Du bist für diese Phase **voll verantwortlich**: Umsetzung, Abschluss und eigene Verifizierung. Am Ende übergibst du mir ein fertiges, geprüftes Ergebnis (Patch + Bericht), keinen Zwischenstand. Ziel: Alle internen Daten laufen über `tb_data`, der Altcode aus `specs.md` §14 ist gelöscht oder ein dünner Adapter, nichts bricht.

Phasenplan der Reihe: 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs ✔ · 5 Tests ✔ · 6 Implementierung ✔ · 7 Validierung gemeinsam ✔ · 8 eigene Validierung ✔ · **9 Umstellung (diese Session)** · 10 Validierung im Betrieb (mit mir). Nenne in jeder Nachricht kurz, wo du in dieser Phase stehst.

## 0. Stand holen

Die Grundlagen liegen auf dem Branch `claude/confident-gauss-j883pg` (noch nicht in `main`). Arbeite auf dem Branch, den deine Session vorgibt. Fehlt dort `toolboxv2/tb_data/P8_bericht.md`, hole den Stand:

```bash
git fetch origin claude/confident-gauss-j883pg && git merge --no-edit FETCH_HEAD
```

Prüfe danach: `toolboxv2/tb_data/specs.md` hat §18 mit E45. Merke dir den Commit **vor** deiner ersten Änderung als `<base>`.

Startpunkt messen, bevor du etwas änderst:
- `tb --test data` → 150 grün.
- `tb --test` (alle Bereiche, Default) → FAILED/ERROR-Liste als Datei sichern. Das ist deine Baseline für V5. Bekannt flackernd: `test_job_session_isolation::test_b7_job_create_default_is_not_chat_session`.

## 1. Vor der ersten Zeile lesen (Pflicht, in dieser Reihenfolge)

1. `docs/devdocs/tb_way/AGENTS.md` und `README.md`: Ablauf, Gates, Regeln 1–13
2. **`toolboxv2/tb_data/specs.md`**, vor allem §3 (API), §12 (Migration), **§14 (Umstellungstabelle)**, §17 P1 (Präfix → Namensraum), §18 (V6, V7, E45). Source of Truth
3. `toolboxv2/tb_data/P8_bericht.md` §5–§6 und `P6_bericht.md` §7: Reihenfolge, Fundstellen, Aufwand. Wo dort „Phase 8“ steht, ist diese Phase gemeint
4. `toolboxv2/tb_data/P1_bestand.md` (File-Map aller Aufrufer) und `P2_analyse.md` (Befunde F1–F22, viele verschwinden mit dieser Phase)
5. `toolboxv2/tb_data/README.MD` und `__init__.py`: so wird tb_data benutzt
6. `toolboxv2/tb_manifest/specs.md` §12 (N1–N6)
7. `docs/devdocs/testing_guide.md`, `docs/devdocs/tb_way/testen/konvention.md`

Ist etwas unklar, oder widersprechen sich Specs, Code und Tests: **frag mich** mit Optionen und Empfehlung. Rate nicht.

## 2. Auftrag (Reihenfolge = Empfehlung, jeder Schritt einzeln grün)

| # | Schritt | Inhalt |
|---|---|---|
| 1 | **Ein Präfix-Router** | Die Präfix → Namensraum-Zuordnung aus §17 P1 gibt es genau einmal (heute in `tb_data/migrate.py`). Migration, Adapter und Aufrufer nutzen dieselbe Funktion. Kein zweiter Nachbau |
| 2 | **Pilot** | `utils/clis/user_manager.py`, `utils/clis/db_cli_manager.py` (ohne MinIO-Teil), `mods/CodeVerification.py` (`codeverification`), `utils/workers/fast/tray_api.py` (`tray_api`) → tb_data direkt. Danach kurz innehalten: Muster gut? Dann weiter |
| 3 | Interne Mods | `mods/ContainerManager` (`containermanager`), `CloudM/AdminDashboard.py` und `DashboardAPI.py` (`cloudm.dashboard`), `CloudM/UserInstances.py` (`cloudm.userinstances`), `email_services`, zuletzt `CloudM/auth/*` (`cloudm.auth`; Login-Pfad, besonders gründlich) |
| 4 | **Mod `DB` → Adapter (E45)** | Gleiche API und gleiche Rückgabewerte wie heute (die bestehenden Tests der Mod und ihrer Aufrufer sind der Vertrag). Speicher nur tb_data, Namensraum über den Präfix-Router (Rest `legacy.db`). Gelöscht: `MiniDictDB` (`local_instance.py`), `reddis_instance.py`, `blob_instance.py`, Modus-Umschaltung (`edit_cli`/`edit_programmable`/`DatabaseModes`) |
| 5 | `BlobFile`, `FileHandler` | Dünne Adapter auf tb_data (E34): `FileHandler` → `fh.<mod klein>.config`/`.data`, `BlobFile` → `blob.<blob_id klein>` (§17 P2/P3). `read_pickle`/`write_pickle` entfallen. Die übrigen `BlobStorage`-Nutzer (§14 Zeile 4) → tb_data direkt. `session.py` mit eigenem BlobFile-Key (P8 G3): Lösung vorschlagen, nicht raten |
| 6 | Löschen | §14 Zeile „löschen“: `mobile_db.py`, `minio_manager.py`, `minio_helper.py` (utils), MinIO-Teil `db_cli_manager`, Compose-Profil `minio`, Installer-/Tauri-MinIO, CI-Anteile. **Bleiben:** `auth/minio_policy.py`, LiveSync, Abhängigkeit `minio` (E30), `scoped_storage.py` (UserDataAPI, `UserDashboard`, isaa `hybrid_memory` nutzen es; geht mit dem CloudM-Umbau). Braucht `scoped_storage.py` etwas, das du löschst (z. B. `minio_manager`), meldest du das, bevor du löschst. Vorher je Datei: `grep` nach Aufrufern, Ergebnis im Bericht |
| 7 | `database.mode`-Leser, N2/N5 vollständig | Leser entfernen (`toolbox.py`, `file_handler.py`, `init_onboarding.py`, `manifest_service_manager.py`, `user_dashboard.py`, `toolbox_admin.py`, `manifest_cli.py`, ContainerManager `web_ui`; Liste aus `P6_bericht.md` §7 Punkt 8 selbst nachprüfen), danach die Übergangsfelder aus dem Schema (§18 V6). Die Meldung für alte Keys bleibt (N4) |
| 8 | Release-Hinweis | `toolboxv2/tb_data/UPGRADE.md`, kurz: nach dem Update `tb data migrate --manifest`, dann `tb data migrate`; was sich ändert; was bei Fehlern zu tun ist (§18 V7) |

### Harte Vorgaben

- **Nicht in dieser Phase:** UserDataAPI und die Nutzerdaten-Mods (WidgetsProvider, Kurse, Minu, UltimateTTT, TruthSeeker, CounterTracker, Canvas, CloudM/extras) bleiben auf Mod `DB` (über den Adapter). Kein CloudM-Umbau, kein LiveSync-Umbau.
- **tb_data selbst ist fertig.** Keine Änderung an `toolboxv2/tb_data/` außer dem Herauslösen des Präfix-Routers (Schritt 1), ohne Verhaltensänderung. Die Tests unter `tb_data/tests/` und `tb_manifest/tests/` sind eingefroren. Brauchst du dort etwas: stoppen, mich fragen.
- **Bestehende Tests anderer Bereiche** prüfen das alte Verhalten. Passt ein Test nach der Umstellung nicht mehr, weil das Verhalten gewollt entfällt (z. B. LC/CB-Modus), darfst du ihn anpassen oder entfernen. Jede Änderung steht im Bericht mit Grund. Ein Test, der ein noch gewolltes Verhalten prüft, wird nicht angepasst, sondern der Code repariert.
- **Tests zuerst (Regel 3):** Für jeden umgestellten Aufrufer ohne passenden Test schreibst du vorher einen Test über den echten Weg: Wert über die Mod-API schreiben, liegt verschlüsselt in tb_data im richtigen Namensraum, ist nach Neustart (neuer Prozess) lesbar. Er ist vor der Umstellung rot. Doubles nur an Prozessgrenzen.
- **Migrierte Daten müssen gefunden werden:** Was `tb data migrate` aus den Altdateien geholt hat, liest der umgestellte Code am selben Ort (gleicher Namensraum, gleicher Key). Das prüft ein Test je Schritt mit den Legacy-Fixtures (`tb_data/tests/fixtures/legacy/`): migrieren, dann über die neue API lesen.
- **Legacy-Regel E34:** neuer Code nutzt `tb_data` direkt, nie `BlobFile`, `BlobStorage`, `FileHandler`, `TBEF.DB`. Die Adapter sind nur für noch nicht umgestellten Altcode.
- **Minimale Komplexität.** Kein Kompatibilitäts-Gerüst über die Adapter hinaus, keine Doppelschreib-Phase. Pfade nur über `tb_manifest`, Logs nur über `tb_logger`, kein `except Exception: pass`.
- Funde außerhalb des Auftrags melden, nicht beheben.

## 3. Verifizierung: deine Pflicht vor der Übergabe

| # | Prüfung | Beleg im Bericht |
|---|---|---|
| V1 | `tb --test data` und `tb --test manifest` unverändert grün; jeder neue Test war vor seiner Umstellung rot | Zahlen, Liste neuer Tests mit „rot vorher“ |
| V2 | **Baseline:** `tb --test` vorher (Abschnitt 0) und nachher, gleiche Bedingungen. Neu rot: 0; jeder geänderte oder entfernte Test einzeln begründet | Diff der FAILED/ERROR-Listen, Tabelle Teständerungen |
| V3 | **Gegenprobe (Regel 7):** mindestens 6 Fehler einbauen (je einzeln, danach zurück), z. B. Adapter schreibt in falschen Namensraum, Router ohne `User::Instance::`, `FileHandler`-Adapter verliert `.data`, auth liest aus `legacy.db`, BlobFile-Adapter ignoriert `blob_id`. Jeder macht einen Test rot | Tabelle Fehler → roter Test |
| V4 | **Kein Altcode mehr:** `grep` über das Repo nach `MiniDictDB`, `MinIOManager`, `minio_helper`, `MobileDB`, `DatabaseModes`, `DB_MODE_KEY`, `IS_OFFLINE_DB`, `database.mode` (außer Migration, Meldung N4, Tests der Migration, Release-Hinweis); `TBEF.DB` nur noch in den Nutzerdaten-Mods | Befehl + Trefferliste mit Begründung je Rest |
| V5 | **Echter Upgrade-Lauf** wie `P8_bericht.md` §3: Altsystem mit dem Code von `<base>` erzeugen (Login-Nutzer anlegen, Container-Eintrag, Tray-Mount, FileHandler-Config, BlobFile), dann neuer Code: `tb data migrate --manifest`, `tb data migrate`, App starten, Nutzer kann sich anmelden bzw. ist über die Auth-API lesbar, Container-Eintrag und Tray-Mount sind da | Befehle + gekürzte Ausgaben |
| V6 | **Frisches System:** neues `TB_HOME`, `tb` starten, Onboarding, ein Nutzer anlegen, Neustart, Daten da. Kein `.data/<app>/MiniDictDB.json`, kein `blobs.db` mehr angelegt | Ausgabe, `find` über `TB_HOME` |
| V7 | **Klartext:** nach V5/V6 `grep -a` über `TB_HOME` nach bekannten Werten (Nutzername, E-Mail, Container-Port) → nur in Altdateien und Logs, die es vorher schon gab, nie in `.data/<app>/tb_data.db*` oder `blobs/` | Befehl + Ergebnis |
| V8 | **Umfang:** gelöschte gegen neue Zeilen (`git diff --stat <base>`), Größe der Adapter | Zahlen |

## 4. Übergabe (Ende der Session)

1. `toolboxv2/tb_data/P9_bericht.md` (2–6 Minuten lesbar, Tabellen): umgestellte Aufrufer (Datei → Namensraum), gelöschte Dateien, Adapter, Teständerungen mit Grund, V1–V8 mit Belegen, Funde, „blockiert“ mit Grund, offene Fragen, **Vorbereitung Phase 10**: was im Betrieb zu beobachten ist (Logs, Befehle) und eine kurze Checkliste für mich.
2. `toolboxv2/tb_data/UPGRADE.md`.
3. Commit(s) auf deinem Branch, je Schritt aus §2 mindestens einer, push. Nicht während eines Testlaufs committen.
4. `patches/P9_tb_data_umstellung.patch` = `git diff --binary <base> HEAD -- . ':(exclude)patches/P9_tb_data_umstellung.patch'`. Im sauberen Worktree prüfen: `git apply --check`, Baum nach dem Anwenden identisch mit HEAD, `tb --test data manifest` dort grün.
5. In deiner letzten Nachricht: Branch, Commit, Patch-Pfad, Ergebnis V1–V8 in je einer Zeile, offene Fragen.

## 5. Regeln (kurz)

- Texte in 2–6 Minuten lesbar, Tabellen statt Prosa, Deutsch.
- Ausführen nur über `tb --test …` (pytest-Optionen nach `--`). Fehlt dem Eingang etwas, wird `tb --test` erweitert, nicht umgangen.
- Testläufe nie im Repo-Wurzelordner Dateien anlegen lassen; vor jedem Commit `git status` prüfen (P8 G1: `test_cache.db.db`).
- Keine Specs ändern; Vorschläge in den Bericht. Bei Unklarheit fragen, mit Optionen und Empfehlung.
