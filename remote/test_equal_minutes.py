"""python test_equal_minutes.py: how equal_minutes.py ranks the networks and judges our kernels, and all of it on a small copy of the PC, with the trainings and with
the matches alone."""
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

import torch

import clean_shards as C
from bc_loader import load_action_table
from equal_minutes import EARLIER, FOUR, near_enough, standings
from errand import ErrandNet
from many_matches import Matches
from model.entity import network
from side_by_side import NETWORKS
from test_all_improvements import SmallPC
from test_ffn_test import big_run_bot, small_pc
from test_retrain import REPO


class Standings(unittest.TestCase):
    def test_strengths(self):
        """The gaps between bots of known strength give the differences back, whichever comes first in a match, and what one training more or less changes."""
        strong = {("a", 1): 1., ("a", 2): 1.5, ("b", 1): -.5, ("b", 2): -.25, ("c", 1): 0., ("c", 2): .75}
        pairs = [pair[::(-1) ** k] for k, pair in enumerate(itertools.combinations(strong, 2))]
        rank, direct, total, chance = standings({(one, other): strong[one] - strong[other] for one, other in pairs})
        self.assertEqual(rank, ["a", "c", "b"])
        for (a, b), more in {("a", "b"): 1.625, ("b", "a"): -1.625, ("a", "c"): .875, ("c", "b"): .75}.items():
            self.assertAlmostEqual(direct[a, b], more)
        self.assertAlmostEqual(total["a"], (1.625 + .875) / 2)
        self.assertAlmostEqual(chance, ((.5 ** 2 + .25 ** 2 + .75 ** 2) / 2 / 3) ** .5)

    def test_one_training(self):
        rank, _, total, chance = standings({(("a", 1), ("b", 1)): -1})
        self.assertEqual((rank, total, chance), (["b", "a"], {"a": -1, "b": 1}, None))

    def test_rounds_apart(self):
        """If only bots of the same round met."""
        rank, direct, total, _ = standings({(("a", 1), ("b", 1)): 1, (("a", 2), ("b", 2)): 2, (("b", 1), ("c", 1)): 1, (("b", 2), ("c", 2)): 0, (("a", 1), ("c", 1)): 3, (("c", 2), ("a", 2)): 1})
        self.assertEqual((rank, direct["a", "b"], direct["c", "a"], total["a"]), (["a", "b", "c"], 1.5, -1, 1.25))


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
    def ready(self, pc):
        big_run_bot(pc)
        pc.command = [sys.executable, str(REPO / "remote/equal_minutes.py"), "--device", "cpu", "--workers", "2", "--games", "6", "--match-steps", "40", "--steps", "2"]
        self.pc, self.old = pc, {kind: pc.inner / f"checkpoint_five-tokens_{name}_1-mean_8.pt" for kind, name in zip(FOUR, EARLIER)}
        return pc

    def bot(self, kind, turn):
        return self.pc.inner / f"checkpoint_equal-minutes_10_{kind.replace(' + ', '-and-')}_{turn}-mean_1.pt"

    def saved(self, name):
        return json.loads((self.pc.inner / f"equal_minutes{name}.json").read_text())

    def note(self, **new):
        """Changes what the script knows. With None it forgets that."""
        known = {name: v for name, v in {**self.saved("_10-notes"), **new}.items() if v is not None}
        (self.pc.inner / "equal_minutes_10-notes.json").write_text(json.dumps(known))

    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc, bot, saved = self.ready(small_pc(tmp)), self.bot, self.saved
            before = pc.files()
            out = pc.stop_after(bot("2 + 4", 1))  # the window is closed in the first round
            for kind in FOUR:  # without a graphics card all three ways are the same
                self.assertIn(f"{kind}: two steps are off by 0.00% in the slopes and 0.00% in the weights as usual, 0.00% and 0.00% on our kernels", out)
            known = saved("_10-notes")
            self.assertEqual(known["fast"], "recorded")
            self.assertEqual({name: sorted(known[name]) for name in ("learns", "plays")}, {name: sorted(FOUR) for name in ("learns", "plays")})
            self.note(minutes={name: v for name, v in known["minutes"].items() if name != bot("2 + 4", 1).name})  # and before that was written down
            out = pc.run("--rounds", "1")
            self.assertIn("No bots of an earlier test are here to compare the matches with.\nThe matches are played with PyTorch.", out)
            self.assertNotIn("Training: 1 + 3", out)
            self.assertNotIn("Do they learn the same", out)
            self.assertIn("Training: EiT-4, round 1", out)
            self.assertEqual((len(saved("-repaired-matches")), out.count("0.0 in all, after")), (6, 6))
            for kind in FOUR:
                about = torch.load(bot(kind, 1), weights_only=True)
                self.assertEqual(int(about["optimizer"]["state"][0]["step"]), 2)

            out = pc.run()
            self.assertEqual(re.findall("=== Training: (.*), round (.),", out), [(kind, "2") for kind in FOUR])
            self.assertNotIn("Are quick matches right", out)
            self.assertEqual(len(saved("-repaired-matches")), 28)
            table = out.split("=== Result after round 2")[1]
            for kind in FOUR:
                self.assertEqual(len(re.findall(rf"^{re.escape(kind)} ", table, re.M)), 2)
            self.assertIn("One training more or less changes a bot by about 0.00 goals", table)
            self.assertFalse(torch.equal(*(torch.load(bot("EiT-3", turn), weights_only=True)["model"]["policy.fc2.weight"] for turn in (1, 2))))
            after = pc.files()
            self.assertEqual({name: after[name] for name in before}, before)
            self.assertEqual(sorted(p.name for p in pc.inner.glob("checkpoint_equal*")), sorted(bot(kind, turn).name for kind in FOUR for turn in (1, 2)))
            pc.run()  # nothing is left to do
            self.assertEqual(pc.files(), after)

    def test_only_matches(self):
        """All trainings are there. If earlier matches end in another way than they did, the networks play each other the usual way. If they end the same, the quick way."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc, bot, saved = SmallPC(tmp, 1), self.bot, self.saved
            pc.command = [sys.executable, str(REPO / "remote/equal_minutes.py"), "--device", "cpu"]
            self.assertIn("the big run bot is missing", pc.run(code=1))
            self.ready(pc)
            rows = torch.from_numpy(Matches(8, 0, load_action_table(), match=True).observe().reshape(-1, 234))
            bots = {bot(kind, turn): kind for kind in FOUR for turn in (1, 2)}
            for path, kind in {**bots, **{path: kind for kind, path in self.old.items()}}.items():
                torch.save({"model": network(**NETWORKS[kind]).scale_to(rows).state_dict(), "tanks": ErrandNet().state_dict()}, path)
            (pc.inner / "equal_minutes_10-notes.json").write_text("{}")
            self.note(fast="recorded", learns=dict.fromkeys(FOUR, 1e5), plays=dict.fromkeys(FOUR, [1e4, 2e4, 3e4]), losses={path.name: [[3.2, .3], [2.4, .4]] for path in bots}, minutes={})
            for name in "", "-quick":  # with the wrong kick-offs
                (pc.inner / f"equal_minutes{name}-matches.json").write_text('{"of job 055": 1}')
            usual = C.Book(pc.inner / "five_tokens-matches.json", {f"{kind} 1": path for kind, path in self.old.items()}, "cpu", 40, 2)

            def ended(goals):
                """What the earlier bots' usual matches gave."""
                usual.path.write_text(json.dumps({usual.key((f"EiT-4 1{C.COOL}", f"{kind} 1{C.COOL}"), 6): {"line": "", "goals": goals} for kind in FOUR[:3]}))
            ended(3)
            before = {file: v for file, v in pc.files().items() if not re.search("notes|five_tokens-matches", file.name)}
            out = pc.run()
            self.assertNotRegex(out, "=== (Training|Kick-offs|Do they learn)")
            self.assertIn("EiT-4 (earlier test) v 1 + 3 (earlier test): won 0, drew 6, lost 0, +0.00 goals a game, -3.00 the usual way, 0.0 in all", out)
            self.assertIn("That isn't chance.\nQuick matches with PyTorch don't count: they don't end as the usual ones did\nThe simulator of the quick matches does what the usual one does", out)
            self.assertEqual(re.findall("=== Result after round (.)", out), ["1", "2"])
            self.assertEqual((saved("_10-notes")["quick"]["way"], len(saved("-usual-matches")), len(saved("-repaired-matches"))), (None, 12, 3))
            self.assertIn("They played each other the usual way", out)
            files = pc.files()
            pc.run()  # nothing is left to do
            self.assertEqual(pc.files(), files)

            ended(0)
            self.note(quick=None)
            whole = bot("EiT-3", 1).read_bytes()
            torch.save({key: v for key, v in torch.load(bot("EiT-3", 1), weights_only=True).items() if key != "tanks"}, bot("EiT-3", 1))
            out = pc.run(code=1)  # a bot that can't play
            self.assertIn("That fits.\nThe matches are played with PyTorch.", out)
            self.assertRegex(out, r"The matches stopped: ValueError: checkpoint_equal-minutes_10_EiT-3_1-mean_1.pt isn't a bot .*\(quick_matches.py:")
            self.assertNotIn("Traceback", out)
            self.assertNotIn("=== Result after round 2", out)

            bot("EiT-3", 1).write_bytes(whole)
            out = pc.run()
            self.assertNotIn("Are quick matches right", out)
            self.assertNotIn("the usual way", out)
            self.assertEqual(len(saved("-repaired-matches")), 3 + 28)
            self.assertEqual(re.findall("=== Result after round (.)", out), ["1", "2"])
            after = pc.files()
            self.assertEqual({file: after[file] for file in before}, before)


if __name__ == "__main__":
    unittest.main()
