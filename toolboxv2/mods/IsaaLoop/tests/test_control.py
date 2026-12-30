"""Pause, stop, crash and going on (specs S21, S34, S37, S38)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import signal

from loop_env import LoopTest, git, submit, until, value                 # noqa: E402


class Control(LoopTest):
    def begin(self, *rounds, **kw):
        self.model = self.e.model(*rounds)
        self.project = self.e.project()
        self.p = self.e.spawn_start(self.e.package(self.project, stop={"rounds": len(rounds)}, **kw))

    def in_round(self, n):
        until(lambda: len(self.model.first) >= n or self.p.poll() is not None)
        self.assertIsNone(self.p.poll(), (self.e.root / "spawn.log").read_text()[-3000:])

    def test_stop_ends_at_once_and_keeps_the_best(self):
        self.begin([value(2), submit()], [lambda b: None])
        self.in_round(2)
        self.e.loop("stop")
        self.p.wait(30)
        s = self.e.status()
        self.assertEqual(("abgebrochen", 2, []), (s["state"], s["best"]["score"], self.e.containers()))
        self.e.loop("resume", code=1)
        self.e.loop("apply")
        self.assertEqual("2", git(self.project, "show", "loop/tempo:src/value.txt"))

    def test_pause_waits_for_the_round_and_resume_goes_on(self):
        go = []
        self.begin([value(2), lambda b: submit() if go else None], [value(3), submit()])
        self.in_round(1)
        self.e.loop("pause")
        go.append(1)
        self.assertEqual(0, self.p.wait(40))
        self.assertEqual(("pausiert", 1, []), (self.e.status()["state"], self.e.status()["round"], self.e.containers()))
        self.e.loop("resume")
        self.assertEqual([(0, "base"), (1, "keep"), (2, "keep")], self.e.decisions())
        self.assertEqual("fertig", self.e.status()["state"])

    def test_ctrl_c_pauses_at_once(self):
        self.begin([value(2), submit()], [lambda b: None], [value(4), submit()])
        self.in_round(2)
        self.p.send_signal(signal.SIGINT)
        self.assertEqual(130, self.p.wait(30))
        self.assertEqual(("pausiert", 1, []), (self.e.status()["state"], self.e.status()["round"], self.e.containers()))

    def test_after_a_crash_it_goes_on_with_the_last_finished_round(self):
        self.begin([value(2), submit("VORHER")], [lambda b: None], [value(4), submit()])
        self.in_round(2)
        self.p.kill()
        self.p.wait()
        self.assertTrue(self.e.containers())                    # nobody could clean up
        self.model.rounds[1:] = [[], [value(3), submit()], [value(4), submit()]]
        self.e.loop("resume")
        self.assertEqual([(0, "base"), (1, "keep"), (2, "keep"), (3, "keep")], self.e.decisions())
        self.assertIn("VORHER", self.model.prompt(3))
        self.assertEqual(("4", []), (self.e.at_best(), self.e.containers()))

    def test_docker_that_breaks_pauses_instead_of_discarding(self):
        broken = self.e.docker / "broken"

        def pull_the_plug(body):
            broken.touch()
            return submit()
        self.begin([value(2), submit()], [value(3), pull_the_plug])
        self.assertNotEqual(0, self.p.wait(60))
        s = self.e.status()
        self.assertEqual("pausiert", s["state"])
        self.assertIn("Cannot connect", s["reason"])
        self.assertEqual([(0, "base"), (1, "keep")], self.e.decisions())
        broken.unlink()
        self.model.rounds.append([value(3), submit()])
        self.e.loop("resume")
        self.assertEqual((2, "keep"), self.e.decisions()[-1])

    def test_a_model_that_stays_dead_pauses(self):
        self.begin([value(2), submit()], [401])
        self.model.rounds[1] = [lambda b: 401]
        self.assertNotEqual(0, self.p.wait(80))
        self.assertEqual("pausiert", self.e.status()["state"])
        self.assertIn("401", self.e.status()["reason"])
        self.assertEqual([(0, "base"), (1, "keep")], self.e.decisions())

    def test_two_runs_do_not_mix(self):
        project = self.e.project()
        for number in (5, 6):
            self.e.model([value(number), submit()])
            self.e.start(self.e.package(project, name=f"lauf-{number}"))
        out = self.e.loop("status")
        self.assertIn("lauf-5", out)
        self.assertIn("lauf-6", out)
        self.assertEqual(6, self.e.status()["best"]["score"])
        self.assertIn("gibtsnicht", self.e.loop("status", "gibtsnicht", code=1))


if __name__ == "__main__":
    unittest.main()
