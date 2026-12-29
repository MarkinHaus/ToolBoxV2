# OODA 13: Formular-Antworten erreichen den Agenten

Patch: `patches/OODA13_isaa_formular_antworten.patch`. Er baut auf `OODA12_isaa_laufleiste_widgets.patch` auf.

- „Antworten abgeben“ schickt die Antworten als Nachricht des Nutzers: Titel, dann je Feld eine Zeile „Beschriftung: Antwort“.
- Läuft der Agent, bekommt er sie als Hinweis. Sonst startet ein neuer Lauf.
- Der Knopf zeigt „Gesendet ✓“, sobald der Server die Antworten hat, auch nach dem Neuladen. Nach einer Änderung kann man erneut senden.
- Die Beschreibung von `create_widget` nennt dem Agenten jetzt die Felder eines Formulars und sagt ihm, dass er auf die Antwort nicht warten soll.

Nur echte Formulare lösen eine Nachricht aus. Eigene HTML-Widgets können das nicht: Sonst könnte eine Seite beim Laden selbst Läufe starten.

| Prüfung | Ergebnis |
|---|---|
| Server: ohne Lauf eine Nachricht, im Lauf ein Hinweis, andere Knöpfe lösen nichts aus | grün |
| Browser: Nachrichtentext, „Gesendet“ erst nach Bestätigung, Neuladen, geänderte Antwort | grün |
