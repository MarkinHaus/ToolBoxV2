"""tb_data §14 Zeile 4: PasswordManager speichert direkt in tb_data (Namensraum passwordmanager).

Handprüfung: Eintrag über PasswordManagerCore anlegen, Prozess beenden, im neuen Prozess
wieder lesen; das Passwort steht nicht im Klartext auf der Platte.
"""
from ._base import UmstellungCase


class PasswordManagerStoreTest(UmstellungCase):

    def test_entry_is_encrypted_in_tb_data_and_survives_restart(self):
        self.app_py("""
            from toolboxv2.mods.PasswordManager import PasswordEntry, PasswordManagerCore
            pm = PasswordManagerCore(app)
            r = pm.add_password(PasswordEntry(id="e1", url="https://example.org", username="alice",
                                              password="pw-geheim-77", title="Ex"))
            assert not r.is_error(), r.print(show=False)
        """)
        self.assertEqual(self.stored("passwordmanager", "e1")["password"], "pw-geheim-77")
        self.assert_not_plain("pw-geheim-77")
        out = self.app_py("""
            from toolboxv2.mods.PasswordManager import PasswordManagerCore
            pm = PasswordManagerCore(app)
            out = [pm.get_password("e1").get()["password"],
                   [e["username"] for e in pm.list_passwords().get()]]
        """)
        self.assertEqual(out, ["pw-geheim-77", ["alice"]])
