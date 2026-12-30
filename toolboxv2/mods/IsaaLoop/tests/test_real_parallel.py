"""Three agents in containers of a real docker, TB_LOOP_DOCKER=1. How: see test_real_docker."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import test_real_docker as real                                          # noqa: E402
from loop_env import sh, submit, value                                   # noqa: E402
from test_parallel import Team                                           # noqa: E402

PROBE = '''
import socket
own = socket.gethostbyname(socket.gethostname()).split(".")
for last in range(2, 8):
    ip = ".".join(own[:3] + [str(last)])
    if ip != ".".join(own):
        try:
            socket.create_connection((ip, 8080), 0.2).close()
            print("offen", ip)
        except OSError:
            pass
try:
    socket.create_connection((".".join(own[:2] + ["0", "1"]), 9), 1)
except ConnectionRefusedError:
    print("netz")                                           # the way out works
except OSError as e:
    print(e)
'''


class RealParallel(real.RealDocker):
    test_a_run_behind_real_borders = None                       # has its own file

    def test_three_agents_share_the_best_state(self):
        meet = threading.Barrier(3)

        def together(body):
            meet.wait(100)
            return self.reach

        self.reach = sh(f"python - <<'X' > src/nachbarn.txt\n{PROBE}\nX")
        take = [sh("cp -r .peers/best/src/. src/"), submit("uebernommen")]
        self.e.llm.models["loop"] = Team({1: [[together, value(9), submit()], [submit()]],
                                          2: [[together, value(4), submit()], take], 3: [[together, submit()], take]})
        before = set(self.docker("ps", "-aq").split())
        self.e.start(self.e.package(self.e.project(), mode={"agents": 3, "share": "all"}, stop={"rounds": 2},
                                    limits={"cpus": 1, "memory": "300m"}), timeout=300)
        rows = {(r["round"], r["agent"]): r for r in self.e.results()}
        self.assertEqual(["keep", "keep", "discard", "adopted", "adopted"],
                         [rows[x]["decision"] for x in ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3))])
        self.assertEqual([9, 9, 9], [a["score"] for a in self.e.status()["agents"]])
        self.assertEqual(before, set(self.docker("ps", "-aq").split()))
        self.assertEqual("netz", self.e.at_best("src/nachbarn.txt").strip())        # nobody next to it answers


if __name__ == "__main__":
    unittest.main()
