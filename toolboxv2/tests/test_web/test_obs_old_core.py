"""isaa is shipped on its own: a new isaa on an older tb_web keeps the page connected (tb_web_push/OODA5_bericht.md)."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from toolboxv2.mods.isaa.extras import live_obs_server as obs


class OldCoreTest(unittest.TestCase):

    def test_page_still_connects(self):
        hub = obs.LiveObsHub.get()
        with patch.object(obs, "app", SimpleNamespace()), patch.object(hub, "attach_app"), \
                patch.object(hub, "_ensure_scanner"), self.assertLogs(obs.logger, "WARNING") as log:
            asyncio.run(obs.LiveHandler().on_connect("c1", None))
        self.assertIn("isaa", log.output[0])
