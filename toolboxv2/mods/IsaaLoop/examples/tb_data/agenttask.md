# Aufgabe: `tb_data` schneller machen

`toolboxv2/tb_data` ist der verschlüsselte lokale Speicher von ToolBoxV2 (SQLite, AES-GCM). Mach ihn schneller, ohne dass sich sein Verhalten ändert.

- Gemessen werden `set`, `get`, `update_json`, `list` mit kleinen Werten und `set`/`get` mit 1 MB. Das Ergebnis ist Zeit(Anfang) / Zeit(neu): 1.0 ist gleich schnell, 1.2 ist 20 % schneller.
- Alle Tests in `toolboxv2/tb_data/tests` müssen grün bleiben. `toolboxv2/tb_data/specs.md` gilt weiter, vor allem Haltbarkeit nach Stromausfall, Verschlüsselung und Zugriff aus mehreren Prozessen. Wer dort spart, ist nicht schneller, sondern kaputt.
- Miss zuerst (`python -m cProfile`), ändere dann eine Sache.
- Lesbarer, kurzer Code. Keine neuen Abhängigkeiten.
