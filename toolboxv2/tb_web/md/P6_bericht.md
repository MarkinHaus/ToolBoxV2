# tb_web — Phase 6 (Bauen): Bericht

Stand 2026-12-28 · gebaut nach [`specs.md`](specs.md) · Bedienung: [`README.MD`](../README.MD)

**Ergebnis:** tb_web läuft für sich allein: ein Worker für HTTP, WS und SSE, dazu Läufe und bg-Worker. Die 135 Tests aus Phase 5 sind unverändert grün. Das bestehende System benutzt tb_web noch **nicht**, das ist Phase 8.

## 1. Gebaut

| Commit | Inhalt |
|---|---|
| 1/3 | 14 Dateien aus `utils/workers` kopiert, nur Importpfade geändert |
| 2/3 | angepasst nach specs §14, neue Dateien `server`, `runs`, `bg`, `settings`, `errors`, `nginx`, `_wire`, `__main__` |
| 3/3 | dieser Bericht |

So ist im Verlauf Zeile für Zeile sichtbar, was gegenüber heute anders ist: 2 285 Zeilen dazu, 1 379 weg.

**Außerhalb des Pakets:** `toolboxv2/__init__.py` reicht App und Gerätevertrauen hinein (`_wire_web`), `tb_manifest/schema.py` hat die Felder aus §12, `pyproject.toml` das Workspace-Mitglied.

## 2. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| `tb --test web2` | 142 grün (135 + 7 neue), 63 s |
| `tb --test manifest` | 147 grün |
| Alle übrigen Bereiche, vorher/nachher | **neu rot 0**. Hauptlauf 268 → 266 rot, 5 595 → 5 597 grün |
| Gegenprobe | 70 von 70 eingebauten Fehlern rot (Phase 5, derselbe Code) |

- Die 266 roten Tests waren vorher schon rot. Meist fehlen hier Pakete oder Netz, etwa `torch`, `crontab` und gesperrte Adressen.
- `test_list_of_tools_with_their_level` war im Sammellauf einmal rot und einzeln 4 von 4 grün. Dasselbe Verhalten steht schon im Bericht zu tb_com, Phase 6.
- Ein erster Vergleichslauf war unbrauchbar: Ohne den Eingang `tb --test` stören sich die Bereiche gegenseitig. Die Zahlen oben stammen aus dem richtigen Eingang.

**Neue Tests:** `test_login.py` prüft die Anmelde-Endpunkte. Sie waren in Phase 5 nicht abgedeckt, und genau dort steckte ein Fehler (Tabelle unten, erste Zeile).

## 3. Beim Bauen gefunden

| Fund | Lösung |
|---|---|
| Anmelde-Endpunkte antworteten mit 500: beim Aufteilen der Datei fehlte ein Import | ergänzt, `test_login.py` |
| **Auch im alten Code:** API-Schlüssel im Kopf `X-API-Key` wurden nie erkannt | in tb_web behoben |
| **Auch im alten Code:** bei großen Uploads war `temp_path` eine Zahl statt eines Pfads | in tb_web behoben |
| Rechenprozesse überlebten ihren Worker | sie enden jetzt mit ihm |
| Weckruf an bg-Worker kam nie an, Läufe starteten erst beim nächsten Nachsehen | behoben, eigener Test |

## 4. Offen

- **tb_com:** Friert der Prozess ein, der gerade vermittelt, übernimmt niemand; Rundrufe scheitern dann nach rund 8 s. tb_web umgeht das für Läufe mit einem Herzschlag in tb_data. Behoben werden muss es in tb_com.
- **Wheel, Messwerte aus §16 und Prüfung durch frische Augen** folgen in Phase 7.
