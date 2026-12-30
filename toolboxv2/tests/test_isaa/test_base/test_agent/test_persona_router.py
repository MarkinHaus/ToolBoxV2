"""Welche Persona, und damit welches Modell (Fast oder Complex), ein Auftrag bekommt."""
import unittest
from types import SimpleNamespace

from toolboxv2.mods.isaa.base.Agent.default_personas import _BUILTIN_PERSONAS, _PERSONA_KEYWORDS
from toolboxv2.mods.isaa.base.Agent.execution_engine import PersonaRouter


class PersonaRouterTest(unittest.TestCase):
    def wahl(self, auftrag, *skills):
        persona = PersonaRouter().route(auftrag, [SimpleNamespace(name=s) for s in skills])[0]
        return persona.name, persona.model_preference

    def pruefe(self, erwartet, *auftraege):
        for auftrag in auftraege:
            with self.subTest(auftrag):
                self.assertEqual(erwartet, self.wahl(auftrag))

    def test_programmieren_bekommt_complex(self):
        self.pruefe(("developer", "complex"),
                    "Schreibe einen Mod `Merkliste` nach dem Muster der anderen Mods",
                    "bau mir nen flow für notizen",
                    "Schreibe eine Python-Funktion, die Primzahlen findet",
                    "Warum schlägt der Test in foo.py fehl?",
                    "manchmal hängt alles beim mounten, glaub das ist ein deadlock",
                    "Fix the race condition in the scheduler",
                    "Implementiere den Export")

    def test_kurze_stichworte_treffen_nur_ganze_woerter(self):
        self.pruefe(("default", "fast"),
                    "Welches Modell ist moderner?",             # mod
                    "Kein Zeichen darf verloren gehen",         # lore
                    "Verbessere meinen Workflow am Morgen",     # flow
                    "Hol die Bankdaten aus dem Ordner")         # ban

    def test_andere_personas_bleiben(self):
        self.pruefe(("moderator", "fast"), "Unser Discord-Mod soll Nutzer verwarnen", "Moderiere den Kanal", "Du sollst ihn bannen")
        self.pruefe(("communicator", "fast"), "Schreibe eine E-Mail an Frau Krüger")
        self.pruefe(("company_strategist", "complex"), "Entwickle eine Produktstrategie")
        self.pruefe(("analyst", "complex"), "Analysiere die Verkaufszahlen")

    def test_bei_gleichstand_gewinnt_das_genauere(self):
        self.pruefe(("developer", "complex"), "Schreibe ein Modul für Rechnungen")       # vor dem Lueckenfueller communicator
        self.pruefe(("player_experience_analyst", "complex"), "Wie erreiche ich den Flow State?")
        self.pruefe(("finance_controller", "fast"), "Wie ist unser Cash Flow im März?")

    def test_name_des_skills(self):
        self.assertEqual("developer", self.wahl("Mach das bitte", "ToolBox: mod")[0])
        self.assertEqual("developer", self.wahl("Mach das bitte", "CoderAgent Delegation Workflow")[0])
        self.assertEqual("default", self.wahl("Mach das bitte", "Modern Workflow")[0])

    def test_jede_persona_ist_erreichbar(self):
        self.assertEqual([], [k for k in _PERSONA_KEYWORDS if k not in _BUILTIN_PERSONAS])
        self.assertEqual([], [k for k, worte in _PERSONA_KEYWORDS.items() if not any(self.wahl(w)[0] == _BUILTIN_PERSONAS[k].name for w in worte)])
