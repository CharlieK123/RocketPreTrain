"""python test_big_run.py: big_run.py on a small copy of the PC."""
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import torch

import all_improvements as A
import clean_shards as C
from practice import trained
from quick_matches import PLAIN
from rocket_league import name_of
from test_ffn_test import big_run_bot, small_pc
from test_retrain import REPO


class Job(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = small_pc(tmp)
            pc.command = [sys.executable, str(REPO / "remote/big_run.py"), "--network", "1 + 3", "--device", "cpu", "--workers", "2", "--games", "4", "--match-steps", "40", "--steps", "40"]
            self.assertIn("the best bot is missing", pc.run(code=1))

            # The best bot after each pass, and the two older ones
            from main import Model
            big_run_bot(pc)
            big = pc.inner / "checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt"
            about = torch.load(big, weights_only=True)
            older = [A.checkpoints(pc.inner, "all improvements with Nexto plain own FFNs", "all", 20)[n - 1] for n in (4, 8, 12, 16, 20)]
            for path, ffn in *((path, "own") for path in older), (big, "shared"), (A.checkpoints(pc.inner, "all improvements with Nexto", 10, 4)[-1], "shared"):
                weights = Model(sight=True, fine=True, ffn=ffn).state_dict()
                pc.older(path, 40 * 2048, {"model": weights, "average": weights, **about})
            self.assertIn("the final of the four networks comes first", pc.run(code=1))
            (pc.inner / "equal_minutes_10-notes.json").write_text(json.dumps({"fast": True, "learns": {"1 + 3": 1e5}, "way": PLAIN}))  # found with the wrong kick-offs
            self.assertIn("it hasn't found out yet how to play matches", pc.run(code=1))
            (pc.inner / "equal_minutes_10-notes.json").write_text(json.dumps({"fast": True, "learns": {"1 + 3": 1e5}, "quick": {"way": PLAIN, "proven": []}}))
            before = pc.files()

            def bot(n):
                return pc.inner / f"checkpoint_v4_all-improvements-with-Nexto-plain-1-and-3_all-mean_{n}.pt"

            def everything():
                return {name: torch.load(bot(20), weights_only=True)[name] for name in ("model", "average", "optimizer")}

            whole = pc.run()
            self.assertIn("40 batches of 2,048 rows. The best bot learned from 40.", whole)
            self.assertEqual(re.findall("(.*) quarters of a pass", whole), [f"{n} of 20" for n in range(1, 21)])
            self.assertEqual(re.findall(r"=== (Pass|After pass|Result)\W? ?(.)", whole), [(what, str(n)) for n in range(1, 6) for what in ("Pass", "After pass")] + [("Result", "1")])
            table = whole.split("=== Result: 1 + 3 after")[1]
            for n in range(1, 6):
                self.assertRegex(table, rf"1 \+ 3 after pass {n} v the best bot after pass {n}: won \d, drew \d, lost \d, [+-]\d\.\d\d goals a game")
            self.assertIn("1 + 3 after pass 5 v the big run bot", table)
            self.assertIn("1 + 3 after pass 5 v the best ten-shard bot", table)
            self.assertEqual(table.count("The best bot's after this pass"), 5)
            self.assertEqual(len(json.loads((pc.inner / "big_run-matches.json").read_text())), 7)
            self.assertEqual(sorted(pc.inner.glob("checkpoint_v4*1-and-3*")), sorted(bot(n) for n in (4, 8, 12, 16, 20)))
            after, right = pc.files(), everything()
            self.assertEqual({name: after[name] for name in before}, before)
            self.assertEqual((right["optimizer"]["state"][0]["step"], right["optimizer"]["param_groups"][0]["lr"] < .1 * A.RATE), (40, True))
            self.assertNotIn("=== Pass", pc.run())  # nothing is left to do
            self.assertEqual(pc.files(), after)

            # The window is closed in the middle of the second pass, and once more after the last one. It ends as the same bot, and plays no match twice
            for path in *pc.inner.glob("checkpoint_v4*1-and-3*"), pc.inner / "big_run-matches.json":
                path.unlink()
            pc.stop_after(bot(6))
            pc.stop_after(bot(20))
            played = json.loads((pc.inner / "big_run-matches.json").read_text())
            self.assertGreaterEqual(len(played), 4)
            out = pc.run()
            self.assertNotIn("=== Pass", out)
            self.assertEqual({key: json.loads((pc.inner / "big_run-matches.json").read_text())[key] for key in played}, played)

            def same(a, b):
                if isinstance(a, dict):
                    self.assertEqual(list(a), list(b))
                    list(map(same, a.values(), b.values()))
                elif isinstance(a, torch.Tensor):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                else:
                    self.assertEqual(a, b)
            same(everything(), right)

            # Other scripts find it by its name
            self.assertEqual(trained(pc.inner, SimpleNamespace(fix="with-Nexto-plain-1-and-3", all=True, passes=5))[0], bot(20))
            self.assertEqual(name_of(bot(20)), "big run bot 1 and 3")
            if importlib.util.find_spec("rlviser_py"):
                self.assertIn("BLUE = big run 1 + 3 3 shards 0M rows{0}    ORANGE = best bot 3 shards 0M rows{0}".format(C.COOL), pc.run("--watch"))
            after = pc.files()
            self.assertEqual({name: after[name] for name in before}, before)


if __name__ == "__main__":
    unittest.main()
