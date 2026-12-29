"""Unlink and link again while a sync is still going on: never two at once."""
import asyncio
import time
import unittest
from unittest import mock

from toolboxv2.tb_core.localUI import account_sync


class AccountSyncTest(unittest.TestCase):

    def test_never_two_at_once(self):
        now, most, total, linked = [0], [0], [0], [True]

        async def slow(app):
            now[0] += 1
            total[0] += 1
            most[0] = max(most[0], now[0])
            await asyncio.sleep(0.3)
            now[0] -= 1
        with mock.patch.multiple(account_sync, LOOK_S=0.01, FIRST_S=0, EVERY_S=0), \
                mock.patch.object(account_sync.AccountSync, "_linked", lambda self: linked[0]), \
                mock.patch("toolboxv2.mods.CloudM.LiveSync.data_api_sync.sync_all", slow):
            s = account_sync.AccountSync(None)
            for state in (True, False, True, False, True):
                linked[0] = state
                time.sleep(0.1)
            before = total[0]
            time.sleep(0.7)
            s.close()
            time.sleep(0.4)
        self.assertEqual(most[0], 1)
        self.assertGreater(total[0], before, "it goes on after linking again")


if __name__ == "__main__":
    unittest.main()
