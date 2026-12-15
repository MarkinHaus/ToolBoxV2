"""specs.md §6 Leader/Follower, local master (no remote.url).

Clock: time.time() is frozen (process boundary, specs.md §6 / Regel 2).
Concurrency: two real processes write the same manifest (lock, §4).
"""
import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone

import yaml

import toolboxv2.tb_manifest as tm

from ._helpers import HomeCase, SUBPROCESS_TIMEOUT, val


def _ids(instances):
    return sorted(i.id for i in instances)


class RegisterTest(HomeCase):

    def setUp(self):
        super().setUp()
        self.fix_clock()

    def test_register_is_listed(self):
        tm.register_instance("main-pc", "192.168.0.44:9000", "leader")
        items = tm.list_instances()
        self.assertEqual(_ids(items), ["main-pc"])
        item = items[0]
        self.assertEqual(item.com_address, "192.168.0.44:9000")
        self.assertEqual(val(item.role), "leader")
        self.assertEqual(_ids(tm.get_manifest(reload=True).instances), ["main-pc"])

    def test_last_seen_is_utc_iso_from_clock(self):
        tm.register_instance("main-pc", "192.168.0.44:9000", "leader")
        # BaseLoader: keep the raw string, quoted or not (no yaml timestamp cast)
        raw = yaml.load(self.raw_text(), Loader=yaml.BaseLoader)
        stamp = raw["instances"][0]["last_seen"]
        self.assertTrue(stamp.endswith("Z"), stamp)
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        self.assertEqual(parsed, datetime.fromtimestamp(self.now, tz=timezone.utc))

    def test_reregister_updates_without_duplicate(self):
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        tm.register_instance("pc2", "10.0.0.2:2", "follower")
        items = tm.list_instances()
        self.assertEqual(_ids(items), ["pc2"])
        self.assertEqual(items[0].com_address, "10.0.0.2:2")

    def test_leader_and_followers(self):
        tm.register_instance("main-pc", "10.0.0.1:1", "leader")
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        tm.register_instance("pc3", "10.0.0.3:1", "follower")
        self.assertEqual(_ids(tm.list_instances()), ["main-pc", "pc2", "pc3"])

    def test_unregister_removes(self):
        tm.register_instance("main-pc", "10.0.0.1:1", "leader")
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        tm.unregister_instance("pc2")
        self.assertEqual(_ids(tm.list_instances(online_only=False)), ["main-pc"])
        self.assertEqual([i["id"] for i in self.raw()["instances"]], ["main-pc"])

    def test_invalid_role(self):
        with self.assertRaises(tm.ManifestError):
            tm.register_instance("x", "10.0.0.9:1", "boss")
        self.assertEqual(tm.list_instances(online_only=False), [])


class HeartbeatTest(HomeCase):

    def setUp(self):
        super().setUp()
        self.fix_clock()

    def test_online_until_three_intervals(self):
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        self.advance(90)
        self.assertEqual(_ids(tm.list_instances()), ["pc2"])
        self.advance(1)
        self.assertEqual(_ids(tm.list_instances()), [])
        self.assertEqual(_ids(tm.list_instances(online_only=False)), ["pc2"])

    def test_heartbeat_keeps_online(self):
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        self.advance(60)
        tm.heartbeat("pc2")
        self.advance(60)
        self.assertEqual(_ids(tm.list_instances()), ["pc2"])

    def test_heartbeat_interval_from_manifest(self):
        self.write_manifest("heartbeat_s: 10\n")
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        self.advance(30)
        self.assertEqual(_ids(tm.list_instances()), ["pc2"])
        self.advance(1)
        self.assertEqual(_ids(tm.list_instances()), [])


class LeaderRuleTest(HomeCase):

    def setUp(self):
        super().setUp()
        self.fix_clock()

    def test_second_online_leader_conflicts(self):
        tm.register_instance("main-pc", "10.0.0.1:1", "leader")
        with self.assertRaises(tm.InstanceConflict):
            tm.register_instance("other", "10.0.0.5:1", "leader")
        leaders = [i.id for i in tm.list_instances(online_only=False) if val(i.role) == "leader"]
        self.assertEqual(leaders, ["main-pc"])

    def test_leader_may_reregister_itself(self):
        tm.register_instance("main-pc", "10.0.0.1:1", "leader")
        tm.register_instance("main-pc", "10.0.0.1:2", "leader")
        self.assertEqual(tm.list_instances()[0].com_address, "10.0.0.1:2")

    def test_offline_leader_is_replaced(self):
        tm.register_instance("main-pc", "10.0.0.1:1", "leader")
        self.advance(91)
        tm.register_instance("new-pc", "10.0.0.7:1", "leader")
        leaders = [i.id for i in tm.list_instances(online_only=False) if val(i.role) == "leader"]
        self.assertEqual(leaders, ["new-pc"])


class FileIntegrityTest(HomeCase):
    """Instance writes touch only `instances` (specs.md §6, Präzisierung P3)."""

    def test_rest_of_file_stays_raw(self):
        self.fix_clock()
        self.write_manifest("""
            auth:
              session:
                cookie_secret: "${TBM_SECRET:}"
            zmq:
              pub: 1
        """)
        os.environ["TBM_SECRET"] = "geheim"
        tm.register_instance("main-pc", "10.0.0.1:1", "leader")
        text = self.raw_text()
        self.assertIn("${TBM_SECRET:}", text)
        self.assertNotIn("geheim", text)
        self.assertEqual(self.raw()["zmq"], {"pub": 1})

    def test_two_processes_register_concurrently(self):
        tm.get_manifest()  # create the file once
        code = (
            "import sys\n"
            "import toolboxv2.tb_manifest as tm\n"
            "for i in range(15):\n"
            "    tm.register_instance(f'{sys.argv[1]}-{i}', f'127.0.0.1:{i}', 'follower')\n"
        )
        env = self.subprocess_env()
        procs = [subprocess.Popen([sys.executable, "-c", code, name], env=env,
                                  cwd=str(self.tmp), stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
                 for name in ("p1", "p2")]
        for p in procs:
            _, err = p.communicate(timeout=SUBPROCESS_TIMEOUT)
            self.assertEqual(p.returncode, 0, err)
        ids = _ids(tm.list_instances(online_only=False))
        expected = sorted(f"{n}-{i}" for n in ("p1", "p2") for i in range(15))
        self.assertEqual(ids, expected)


if __name__ == "__main__":
    unittest.main()
