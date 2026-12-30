"""What happens when the router of isaa gives up on the provider."""
import time
import types
import unittest
from unittest import mock

from toolboxv2.mods.IsaaLoop import agent as A


class Refused(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.status_code = code


class Provider(unittest.IsolatedAsyncioTestCase):
    def play(self, *steps):
        steps = list(steps)

        async def ask(**kw):
            step = steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return kw["model"]
        fake = types.SimpleNamespace(a_run_llm_completion=ask, router=types.SimpleNamespace(_rate_limiter=None))
        self.clock, self.broken = A.Clock(), []
        A.be_patient(fake, "openai/fast,openai/loop", self.clock, self.broken)
        return fake.a_run_llm_completion

    async def test_waiting_is_no_working_time(self):
        t = time.monotonic()
        self.assertEqual("x", await self.play(Refused(429), "ok")(model="x", tools=[1]))
        self.assertGreater(time.monotonic() - t, 0.9)
        self.assertLess(self.clock.used, 0.5)
        self.assertEqual([], self.broken)

    async def test_a_dead_model_is_told_at_once(self):
        with self.assertRaises(Refused):
            await self.play(Refused(401))(model=None, model_preference="complex", tools=[1])
        self.assertIn("openai/loop", str(self.broken[0]))
        self.assertIsInstance(self.broken[0], A.ModelDead)

    async def test_an_outage_that_does_not_end_is_a_dead_model(self):
        with mock.patch.object(A, "GIVE_UP_S", -1), self.assertRaises(Refused):
            await self.play(Refused(503))(model="x", tools=[1])
        self.assertIsInstance(self.broken[0], A.ModelDead)


if __name__ == "__main__":
    unittest.main()
