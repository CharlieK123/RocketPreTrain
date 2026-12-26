"""colab.py from beginning to end with a few small shards, against the stand-in for Backblaze, with its machine taken away several times.

    python remote/test_colab.py                   # Nexto itself isn't in the repository, so a stand-in plays
    python remote/test_colab.py --nexto FOLDER    # with Nexto
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import get_shards as G
from test_clean_shards import make_late
from test_get_shards import KEYS, Stand
from test_plain_nexto import FILES
from test_retrain import drive, write_shard

NEXTO = None
SHARDS = 4  # number 3 checks
# The stand-in for Nexto that drives at the ball. Without a touch all of its rows would be kick-offs.
DRIVER = FILES | {"agent.py": FILES["agent.py"].replace(") / 3, None", ") / 3 + self.ahead(kv[:, 2]), None").replace("class Actor(torch.nn.Module):", """class Actor(torch.nn.Module):
    def ahead(self, ball):
        moves = torch.as_tensor(LookupTableAction.make_lookup_table()).float()
        return 9 * moves[:, 0] + 9 * moves[:, 6] - 9 * moves[:, 5] - 9 * moves[:, 1] * torch.sign(ball[:, 5:6]) * (ball[:, 5:6].abs() > .02)
""")}


def bucket(folder):
    """Small shards as Backblaze has them: {name: (file, SHA-1)}."""
    import bc_loader as L

    L.init_sim()
    out = {}
    for i in range(SHARDS):
        write_shard(folder, make_late(drive(i)), i)
        for place, kind, ends in ("v2-15hz", "states", G.STATES), ("v2-15hz-idm-v2", "labels", G.LABELS):
            for end in ends:
                file = folder / "gc" / kind / f"shard_{i:05d}{end}"
                out[f"{place}/{G.RANK}/{file.name}"] = file, hashlib.sha1(file.read_bytes()).hexdigest()
    return out


class TestColab(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        self.keep, self.machines = self.root / "Drive/RocketPreTrain", 0
        self.stand = self.enterContext(Stand(bucket(self.root / "bucket")))
        (self.root / "nexto").mkdir()
        for name, text in DRIVER.items():
            (self.root / "nexto" / name).write_text(text)

    def new_machine(self, *more, keys=KEYS, until=None, code=0):
        """colab.py in an empty folder. until: a file in Drive after which the machine goes away. Returns what it printed."""
        self.machines += 1
        work = self.root / f"machine_{self.machines}"
        work.mkdir()
        env = {**os.environ, "PYTHONPATH": f"{HERE.parent}{os.pathsep}{HERE}", **dict(zip(("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY"), keys))}
        command = [sys.executable, "-u", str(HERE / "colab.py"), "--keep", str(self.keep), "--api", self.stand.url, "--shards", str(SHARDS), "--check", "3",
                   "--group", "2", "--nexto", "2000", "--unseen", "500", "--part", "500", "--lessons", "8", "--nexto-dir", NEXTO or str(self.root / "nexto"), *more]
        log = work / "log.txt"
        with log.open("w") as out:
            job = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            try:
                while until and job.poll() is None and not (self.keep / until).exists():
                    time.sleep(.05)
                if until and job.poll() is None:
                    job.kill()
                job.wait(600)
            finally:
                job.kill()
                job.wait()
        text = log.read_text()
        print(f"\n######## machine {self.machines}\n{text}", flush=True)
        self.assertEqual(job.returncode, -9 if until else code)
        for key in KEYS:
            self.assertNotIn(key, text)
        shutil.rmtree(work / "data", ignore_errors=True)
        return text

    def test_whole_run(self):
        self.new_machine(keys=("wrong", "keys"), code=3)
        self.new_machine(keys=("", ""), code=3)

        # Without a GPU it only prepares. The machine goes away after the first shard.
        self.new_machine(until="rows/shard_00000.tar")
        first = len(list(self.keep.glob("rows/*.tar")))
        self.assertLess(first, SHARDS)
        (self.keep / "rows/shard_00000.tar").write_bytes((self.keep / "rows/shard_00000.tar").read_bytes()[:5000])  # cut short
        out = self.new_machine()
        self.assertIn(f"{first - 1} prepared shards are here", out)
        self.assertIn("Now pick a GPU", out)
        self.assertEqual(len(list(self.keep.glob("rows/*.tar"))), SHARDS)
        for folder in "nexto", "nexto_plain":
            self.assertEqual(len(list(self.keep.glob(f"{folder}/train/*.tar"))), 4)
            self.assertEqual(len(list(self.keep.glob(f"{folder}/validation/*.tar"))), 1)

        # The training. The machine goes away after the second checkpoint, and nobody needs the keys any more.
        name = "checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_{}.pt".format
        out = self.new_machine("--quick", "--passes", "2", keys=("", ""), until=name(2))
        self.assertIn(f"{SHARDS} prepared shards are here, 0 have to be made", out)
        self.assertFalse((self.keep / name(8)).exists())
        (self.keep / name(2)).write_bytes((self.keep / name(2)).read_bytes()[:5000])
        out = self.new_machine("--quick", keys=("", ""))
        self.assertIn(f"It goes on after {name(1)}", out)
        self.assertIn("DONE", out)
        self.assertTrue((self.keep / name(8)).exists())
        self.assertIn("DONE", self.new_machine("--quick", keys=("", "")))
        self.assertFalse(list(self.keep.rglob("*.part")))

        # A PC's checkpoint in a folder that has only the rows.
        os.rename(self.keep / name(8), self.root / "last.pt")
        for file in self.keep.glob("checkpoint_*"):
            file.unlink() if file.name != name(4) else None
        (self.keep / "plan.json").unlink()
        self.assertIn(f"It goes on after {name(4)}", self.new_machine("--quick", "--passes", "2", keys=("", "")))
        self.assertTrue((self.keep / name(8)).exists())


if __name__ == "__main__":
    if "--nexto" in sys.argv:
        k = sys.argv.index("--nexto")
        NEXTO = str(Path(sys.argv[k + 1]).resolve())
        del sys.argv[k:k + 2]
    unittest.main()
