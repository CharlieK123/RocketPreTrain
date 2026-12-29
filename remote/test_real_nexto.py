"""Matches against the real Nexto, with a stand-in for its files. On Windows this opens the real RLViser."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "remote")]

import compare_bots  # noqa: E402
import nexto_bc  # noqa: E402
from clean_shards import BOTH, COLDER, COOL, REAL  # noqa: E402
from real_nexto import BEST, RealNexto  # noqa: E402
from test_all_improvements import NEXTO, SmallPC, played  # noqa: E402

# Its odds depend on the team, on where both cars and the ball are and on its last move, so that no mix-up stays unseen.
FILES = {"agent.py": """
import torch
from rlgym.rocket_league.action_parsers import LookupTableAction

class Actor(torch.nn.Module):
    def forward(self, x):
        q, kv, _ = x
        view = torch.cat([q.flatten(1), kv.flatten(1)], 1)
        return torch.sin(view @ torch.linspace(1, 90, 90 * view.shape[1]).reshape(view.shape[1], 90))[:, None], None

class Agent:
    actor = Actor()
    make_lookup_table = staticmethod(LookupTableAction.make_lookup_table)
""", "encoder.py": """
import numpy as np

def encode_state_v2(state):
    return np.concatenate([state.ball.position, *(car.physics.position for car in state.cars.values())])
""", "nexto_obs.py": """
import numpy as np

class NextoObsBuilder:
    def __init__(self, tick_skip):
        pass

    def batched_build_obs(self, states):
        return [(np.concatenate([np.full((len(states), 1, 1), k), states[:, None, :3] / 1000, np.zeros((len(states), 1, 8))], 2),
                 states[:, None, 3:] / 1000, np.zeros((len(states), 1))) for k in range(2)]

    def add_actions(self, seen, moves):
        for (q, _, _), move in zip(seen, moves):
            q[:, 0, 4:] = move
""", "nexto-model.pt": "", "__init__.py": ""}


def stand_in(folder):
    folder.mkdir(parents=True)
    for name, text in FILES.items():
        (folder / name).write_text(text)
    return folder


class TestRealNexto(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def test_same_moves_as_its_teacher(self):
        """In many matches at once, on either side, it does what it did when it made the training data."""
        nexto, seen = RealNexto(stand_in(Path(self.tmp) / "nexto")), []

        class Checked:
            def act_in(self, matches, cars):
                moves = nexto.act_in(matches, cars)
                alone = [nexto.teacher.table[nexto.teacher.decide(m.state, m.previous)][car] for m, car in zip(matches, cars)]
                np.testing.assert_array_equal(moves, alone)
                seen.extend(map(tuple, moves))
                return moves

        compare_bots.play(Checked(), Checked(), games=4, steps=60)
        self.assertGreater(len(set(seen)), 20)

    def test_whole_job(self):
        pc = SmallPC(self.tmp, 1)
        pc.command[1] = str(REPO / "remote/real_nexto.py")
        first = pc.root / "data/nexto_exact_v3"
        first.mkdir(parents=True)
        package = stand_in(pc.root / "somewhere/else/nexto")
        (first / "manifest.json").write_text(json.dumps({"teacher": {name: nexto_bc.digest(package / name) for name in nexto_bc.REQUIRED}}))
        self.assertIn("the shard bot is missing", pc.run("--scores", code=1))

        best = pc.inner / f"checkpoint_v4_{BEST.replace(' ', '-')}_10-mean_4.pt"
        best.write_bytes(next(pc.inner.glob("checkpoint_v4_no-spin-on-time_*_4.pt")).read_bytes())
        package.rename(pc.root / "nexto")
        before, pairs = pc.files(), [(f"{BEST} 39M rows{COOL}", REAL), (NEXTO + COOL, REAL)]
        self.assertEqual(played(pc.run("--scores")), [(ours.replace(COOL, how), REAL) for ours, _ in pairs for how in (COOL, COLDER, BOTH)])
        after = pc.files()
        self.assertEqual({k: after[k] for k in before}, before)
        self.assertNotIn("=== Matches", pc.run("--scores"))

        out = pc.run()
        self.assertIn(f"BLUE = {pairs[0][0]}    ORANGE = {REAL}\nFAIR MATCH", out)
        for n, (ours, _) in enumerate(pairs, 1):
            self.assertIn(f"{n}  {ours} (blue) vs {REAL} (orange). In 256 games blue won", out)
        self.assertEqual(pc.files(), after)

        name = f"{BEST.replace('smooth', 'with Nexto')} 39M rows"
        self.assertIn("the shard bot is missing", pc.run("--scores", "--fix", "with Nexto", code=1))
        for end in "", "-practised-1_1", "-judged-2_1":  # a third round isn't finished
            best.with_name(f"{best.stem.replace('smooth', 'with-Nexto')}{end}.pt").write_bytes(best.read_bytes())
        one = [(f"{name}{more}{COOL}", REAL) for more in ("", " practised", " practised 2 times, judged")]
        self.assertEqual(played(pc.run("--scores", "--one", "--fix", "with-Nexto")), one)
        out = pc.run("--scores", "--fix", "with-Nexto")
        self.assertEqual(played(out), [(f"{name}{more}{how}", REAL) for more in ("", " practised", " practised 2 times, judged") for how in (COOL, COLDER, BOTH)])
        self.assertIn(f"3  {name} practised 2 times, judged{COOL} (blue) vs {REAL} (orange). In 256 games blue won", pc.run("--fix", "with-Nexto"))
        self.assertNotIn("=== Matches", pc.run("--scores"))

        best.with_name("checkpoint_v4_all-improvements-with-Nexto-plain-shared-MLP-then-own-FFNs_all-mean_20.pt").write_bytes(best.read_bytes())
        self.assertIn(f"BLUE = big run bot shared MLP then own FFNs 39M rows{COOL}    ORANGE = {REAL}", pc.run("--all", "--fix", "with-Nexto-plain-shared-MLP-then-own-FFNs"))


if __name__ == "__main__":
    unittest.main()
