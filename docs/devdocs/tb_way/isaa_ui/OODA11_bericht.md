# OODA 11: Widgets in der Isaa-UI umschalten und behalten

Patch: `patches/OODA11_isaa_widgets.patch`. Er baut auf `OODA9_isaa_ui.patch` auf und braucht OODA10 nicht.

## 1. Ursachen

| Symptom | Ursache |
|---|---|
| „Widget-Mode umschalten“ tut nichts mehr | Kurz vor dem Widget kam der Werkzeugaufruf an und plante eine neue Chat-Anzeige ein. Sie überschrieb das Widget-Raster, das intern weiter als offen galt. Der Knopf schaltete dann auf ein Raster um, das es nicht mehr gab |
| Nach dem Neuladen ist das Widget weg | Die Seite öffnete immer den Chat und kannte Widgets nur aus dem Browser-Speicher. Den gespeicherten Chat hat sie nie gefragt; ein Chatwechsel konnte den Browser-Speicher leeren |
| Formular ohne Auswahl | Der Typ `select` war nicht gebaut, und Felder mit `id` statt `name` hatten keinen Namen |

## 2. Jetzt

- Der gespeicherte Chat bestimmt, welche Widgets es gibt. Der Browser merkt sich nur Position, Eingaben und selbst geöffnete Widgets. Deshalb kommen auch schon verschwundene Widgets alter Chats wieder.
- Nach dem Neuladen ist dieselbe Ansicht offen wie vorher, Widgets oder Chat.
- Nur der Knopf, das Schließen des letzten Widgets oder ein anderer Chat verlassen die Widget-Ansicht.
- Ein geschlossenes Widget bleibt geschlossen, auch in einem anderen Browser.
- Halb ausgefüllte Formulare überstehen Umschalten und Neuladen.
- Ist gridstack nicht ladbar, kommt eine Meldung und der nächste Klick versucht es erneut.

## 3. Prüfung

| Prüfung | Ergebnis |
|---|---|
| Neue Browserprüfung mit echtem gridstack | 43 von 43; alter Stand: 11 rot |
| Vorhandene Browserprüfungen | 153 und 151, alle grün. Eine Prüfung täuschte die Widget-Ansicht vor und wurde angepasst |
| Tests von `mods/isaa/ui` und Sprachtest | neu rot: 0. Ein Test ist im Gesamtlauf rot, auch ohne diesen Patch (Abschnitt 4) |

## 4. Offen

**Abgeschickte Formulare erreichen den Agenten nicht.** `submit` wird im Chat gespeichert, aber nichts gibt es an den Agenten weiter. Das war schon vorher so.

**Ein Test hängt von der Reihenfolge ab.** `test_a_job_shows_its_steps_and_a_failed_model_call_fails_it` ist allein grün und nach `test_run_control.py` rot, ohne den Patch genauso. Nicht verändert, nur gemeldet.
