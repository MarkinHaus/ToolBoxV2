# OODA 12: Laufleiste im Widget-Modus

Patch: `patches/OODA12_isaa_laufleiste_widgets.patch`. Er baut auf `OODA11_isaa_widgets.patch` auf und ändert nur CSS (`isaa.css`, `activity.css`).

- Läuft der Agent, steht unten dieselbe Leiste wie im Chat: Phase, Gedanke, Schritt, Kontext-Füllstand, Zeit. Nach Pause oder Schrittlimit steht dort „Weiter“.
- Das Eingabefeld samt Pause- und Stopp-Knopf bleibt im Widget-Modus ausgeblendet. Ohne Lauf ist unten nichts zu sehen.
- Die Widgets halten Abstand zur Leiste, auch wenn der Gedanke aufgeklappt ist.

| Prüfung | Ergebnis |
|---|---|
| Browserprüfung bei 1440 und 390 px: sichtbar, Schritt, laufende Zeit, frei vom Widget-Knopf, Neuladen, Rückweg zum Chat | 15 von 15; ohne Patch rot |
| Vorhandene Browserprüfungen (Widgets, Chat, Aktivität) | alle grün |
