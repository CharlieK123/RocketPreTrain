"""python test_equal_minutes.py: how equal_minutes.py ranks the networks and judges our kernels, and all of it on a small copy of the PC."""
import contextlib
import io
import itertools
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np
import torch

import clean_shards as C
from equal_minutes import EARLIER, FOUR, near_enough, standings
from test_ffn_test import big_run_bot, small_pc
from test_retrain import REPO


class Standings(unittest.TestCase):
    def test_strengths(self):
        """The goals between bots of known strength give the differences back, whichever comes first in a match, and what one training more or less changes."""
        strong = {("a", 1): 1., ("a", 2): 1.5, ("b", 1): -.5, ("b", 2): -.25, ("c", 1): 0., ("c", 2): .75}
        played = {}
        for k, (one, other) in enumerate(itertools.combinations(strong, 2)):
            one, other = (one, other)[::(-1) ** k]
            goals = np.zeros((400, 2), int)
            goals[:, 0], more = 9, strong[other] - strong[one]
            goals[:, 1] = 9 + np.repeat([np.floor(more), np.floor(more) + 1], [round(400 * (np.floor(more) + 1 - more)), round(400 * (more - np.floor(more)))])
            played[one, other] = goals
        rank, direct, total, chance = standings(played)
        self.assertEqual(rank, ["a", "c", "b"])
        for (a, b), more in {("a", "b"): 1.625, ("b", "a"): -1.625, ("a", "c"): .875, ("c", "b"): .75}.items():
            self.assertAlmostEqual(direct[a, b], more)
        self.assertAlmostEqual(total["a"], (1.625 + .875) / 2)
        self.assertAlmostEqual(chance, ((.5 ** 2 + .25 ** 2 + .75 ** 2) / 2 / 3) ** .5)

    def test_one_training(self):
        rank, _, total, chance = standings({(("a", 1), ("b", 1)): np.array([[0, 2], [1, 1]])})
        self.assertEqual((rank, total, chance), (["b", "a"], {"a": -1, "b": 1}, None))


class Steps(unittest.TestCase):
    def judged(self, off):
        """Whether two steps are near enough, and the lines about it."""
        with contextlib.redirect_stdout(io.StringIO()) as out:
            enough = near_enough("EiT-3", off)
        return enough, out.getvalue().splitlines()

    def test_no_comparison(self):
        """If the steps can't be compared, that takes a line, and our kernels aren't refused for it."""
        def no_memory(kind):
            raise MemoryError("not enough of it\nfor these steps")
        for off in no_memory, lambda kind: ((float("nan"), .1), (.01, .02)):
            enough, lines = self.judged(off)
            self.assertTrue(enough)
            self.assertEqual(len(lines), 1)
            self.assertIn("EiT-3: two steps can't be compared with exact ones here: ", lines[0])

    def test_how_far(self):
        """Refused only if they are more than twice as far off as the usual ones, in the slopes or in the weights. In between a line says so."""
        usual, further = (.02, .1), "EiT-3: ours are further off than the usual ones, but not twice as far, so our kernels stay"
        for ours, enough, more in ((.005, .03), True, []), ((.02, .1), True, []), ((.03, .05), True, [further]), ((.01, .19), True, [further]), ((.041, .05), False, []), ((.01, .21), False, []), \
                ((float("nan"), .05), False, []), ((.01, float("inf")), False, []):
            found, lines = self.judged(lambda kind: (usual, ours))
            self.assertEqual((found, lines[1:]), (enough, more), ours)
            self.assertIn("EiT-3: two steps are off by 2.00% in the slopes and 10.00% in the weights as usual, ", lines[0])


class Job(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = small_pc(tmp)
            pc.command = [sys.executable, str(REPO / "remote/equal_minutes.py"), "--device", "cpu", "--workers", "2", "--games", "6", "--match-steps", "40", "--steps", "2"]
            self.assertIn("the big run bot is missing", pc.run(code=1))
            big_run_bot(pc)
            before = pc.files()

            def bot(kind, turn):
                return pc.inner / f"checkpoint_equal-minutes_10_{kind.replace(' + ', '-and-')}_{turn}-mean_1.pt"

            def saved(name):
                return json.loads((pc.inner / f"equal_minutes{name}.json").read_text())

            out = pc.stop_after(bot("2 + 4", 1))  # the window is closed in the first round
            for kind in FOUR:  # without a graphics card all three ways are the same
                self.assertIn(f"{kind}: two steps are off by 0.00% in the slopes and 0.00% in the weights as usual, 0.00% and 0.00% on our kernels", out)
            known = saved("_10-notes")
            self.assertEqual(known["fast"], "recorded")
            self.assertEqual({name: sorted(known[name]) for name in ("learns", "plays")}, {name: sorted(FOUR) for name in ("learns", "plays")})
            known["minutes"].pop(bot("2 + 4", 1).name, None)  # and before that was written down
            (pc.inner / "equal_minutes_10-notes.json").write_text(json.dumps(known))
            out = pc.run("--rounds", "1")
            self.assertIn("The bots of the earlier test aren't here", out)
            self.assertNotIn("Training: 1 + 3", out)
            self.assertNotIn("Do they learn the same", out)
            self.assertIn("Training: EiT-4, round 1", out)
            self.assertEqual(len(saved("-matches")), 6)
            self.assertEqual(out.count("goals a game, after"), 6)
            for kind in FOUR:
                about = torch.load(bot(kind, 1), weights_only=True)
                self.assertEqual(int(about["optimizer"]["state"][0]["step"]), 2)

            # The bots of the earlier test, whose usual matches ended in another way than the quick ones do
            old = {kind: pc.inner / f"checkpoint_five-tokens_{name}_1-mean_8.pt" for kind, name in zip(FOUR, EARLIER)}
            for kind, path in old.items():
                shutil.copy(bot(kind, 1), path)
            usual = C.Book(pc.inner / "five_tokens-matches.json", {f"{kind} 1": path for kind, path in old.items()}, "cpu", 40, 2)
            usual.played = {usual.key((f"EiT-4 1{C.COOL}", f"{kind} 1{C.COOL}"), 6): {"line": "", "goals": 3} for kind in FOUR[:3]}
            usual.path.write_text(json.dumps(usual.played))
            out = pc.run(code=1)
            self.assertIn("1 + 3 against EiT-4: +3.00 goals a game in the usual matches, +0.00 in the quick ones", out)
            self.assertIn("The quick matches don't work here: they say something else", out)
            self.assertEqual(re.findall("=== Training: (.*), round (.),", out), [(kind, "2") for kind in FOUR])
            self.assertNotIn("=== Result", out)
            self.assertFalse(torch.equal(*(torch.load(bot("EiT-3", turn), weights_only=True)["model"]["policy.fc2.weight"] for turn in (1, 2))))

            usual.path.write_text(json.dumps({key: {**match, "goals": 0} for key, match in usual.played.items()}))
            whole = bot("EiT-3", 1).read_bytes()
            torch.save({key: v for key, v in torch.load(bot("EiT-3", 1), weights_only=True).items() if key != "tanks"}, bot("EiT-3", 1))
            out = pc.run(code=1)  # a bot that can't play
            self.assertRegex(out, r"The matches stopped: ValueError: checkpoint_equal-minutes_10_EiT-3_1-mean_1.pt isn't a bot .*\(quick_matches.py:")
            self.assertNotIn("Traceback", out)
            self.assertNotIn("=== Result after round 2", out)

            bot("EiT-3", 1).write_bytes(whole)
            out = pc.run()
            self.assertNotIn("=== Training", out)
            self.assertNotIn("v EiT-4 (earlier test)", out)
            self.assertEqual(len(saved("-matches")), 3 + 28)
            table = out.split("=== Result after round 2")[1]
            for kind in FOUR:
                self.assertEqual(len(re.findall(rf"^{re.escape(kind)} ", table, re.M)), 2)
            self.assertIn("One training more or less changes a bot by about 0.00 goals", table)
            after = pc.files()
            self.assertEqual({name: after[name] for name in before}, before)
            self.assertEqual(sorted(p.name for p in pc.inner.glob("checkpoint_equal*")), sorted(bot(kind, turn).name for kind in FOUR for turn in (1, 2)))
            pc.run()  # nothing is left to do
            self.assertEqual(pc.files(), after)


if __name__ == "__main__":
    unittest.main()
