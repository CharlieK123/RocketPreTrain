"""python test_keep.py: packed.py, and keep.py on several small computers that share the stand-in for Backblaze of test_get_shards.py."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
import get_shards as G
import keep
import packed
import prepare_shards
from test_all_improvements import collect_nexto, plain_labels
from test_clean_shards import make_late
from test_get_shards import KEYS, Stand
from test_prepare_shards import lifelike
from test_retrain import drive, hashes, write_shard


class Packed(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng, n = np.random.default_rng(0), 5000
        folder = self.tmp / "shard_00003"
        folder.mkdir()
        order = rng.permutation(n)
        for name, v in {"inputs": np.cumsum(rng.normal(size=(n, 7)), 0).astype(np.float16), "how_good": rng.random(n).astype(np.float16), "row": np.repeat(np.arange(n // 2), 2).astype(np.int32),
                        "perspective": np.tile([0, 1], n // 2).astype(np.uint8), "plans": rng.integers(-1, 30, (n, 2)).astype(np.int8)}.items():
            np.save(folder / f"{name}.npy", v[order])
        (folder / "manifest.json").write_text(json.dumps({"rows": n, "name": "Zoë"}, indent=2))
        self.folder, self.file = folder, self.tmp / "a.rows"

    def test_there_and_back(self):
        size = packed.pack(self.folder, self.file)
        self.assertLess(size, .8 * sum(f.stat().st_size for f in self.folder.iterdir()))
        packed.unpack(self.file, self.tmp / "back/shard_00003")
        self.assertEqual({k.name: v for k, v in hashes(self.folder).items()}, {k.name: v for k, v in hashes(self.tmp / "back/shard_00003").items()})
        for name in "row", "perspective":  # rows that aren't in the order of play stay as they are
            (self.folder / f"{name}.npy").unlink()
        self.assertGreater(packed.pack(self.folder, self.file), size)
        packed.unpack(self.file, self.tmp / "again")
        self.assertEqual({k.name: v for k, v in hashes(self.folder).items()}, {k.name: v for k, v in hashes(self.tmp / "again").items()})

    def test_damaged(self):
        packed.pack(self.folder, self.file)
        whole = self.file.read_bytes()
        for at in 3, len(whole) // 2, len(whole) - 1000:
            self.file.write_bytes(whole[:at] + bytes([whole[at] ^ 255]) + whole[at + 1:])
            with self.assertRaises(ValueError):
                packed.unpack(self.file, self.tmp / "back")
        self.file.write_bytes(whole[:-1000])
        with self.assertRaises(packed.Damaged):
            packed.unpack(self.file, self.tmp / "back")
        self.assertFalse((self.tmp / "back").exists())

    def test_line_goes_on(self):
        """A shard that can't be packed or sent makes room for the next one. After three of them nothing new is begun."""
        full = OSError(28, "No space left on device")
        self.enterContext(mock.patch.object(keep, "WORK", self.tmp / "keep"))
        line = keep.Line(mock.Mock(**{"add.side_effect": [full, full, None, full]}), range(9), 1)
        line.get = mock.Mock(failed={}, stopped=None)
        for i, broken in enumerate((1, 2, 2, 3)):
            self.assertTrue(line.room(i))
            self.assertFalse(line.room(i + 1))
            self.assertIsNone(line.stopped)
            line.send(i, self.folder, [])
            self.assertEqual(line.jobs[-1][1].exception(60) is None, i == 2)
            self.assertEqual((line.broken, line.sent), (broken, i >= 2))
        self.assertIn("3 shards couldn't be packed", line.get.stopped)
        self.assertIsNone(line.ready.get(timeout=1))
        line.pool.shutdown()


class Computer:
    """An empty folder in which keep.py runs."""

    def __init__(self, folder, stand):
        self.folder, self.stand = folder, stand
        folder.mkdir()

    def start(self, *words, keys=KEYS, out=subprocess.PIPE):
        env = {**os.environ, "PYTHONPATH": f"{HERE.parent}{os.pathsep}{HERE}", "PYTHONUTF8": "1", "B2_APPLICATION_KEY_ID": keys[0], "B2_APPLICATION_KEY": keys[1]}
        return subprocess.Popen([sys.executable, str(HERE / "keep.py"), "--api", self.stand.url, *words], cwd=self.folder, env=env, text=True, encoding="utf-8",
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)

    def run(self, *words, code=0):
        job = self.start(*words)
        out = job.communicate(timeout=1500)[0]
        print(out)
        if job.returncode != code:
            raise AssertionError(f"{words} ended with {job.returncode} instead of {code}")
        for secret in (*KEYS, "token-", "upload-"):
            assert secret not in out
        return out

    def lose(self, when, *words):
        """The machine is taken away as soon as when() holds."""
        with tempfile.TemporaryFile() as log:
            job, end = self.start(*words, out=log), time.monotonic() + 900
            while not when() and time.monotonic() < end and job.poll() is None:
                time.sleep(.01)
            ended = job.poll()
            if ended is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(job.pid)], check=True, stdout=subprocess.DEVNULL)
                else:
                    os.killpg(job.pid, signal.SIGKILL)
                job.wait()
            log.seek(0)
            print(out := log.read().decode("utf-8", "replace"))
            if ended is not None:
                raise AssertionError(f"{words} ended by itself with {ended}")
            return out

    def rows(self):
        """{shard's folder and file: hash} of the prepared rows."""
        return {f"{k.parent.name}/{k.name}": v for k, v in hashes(self.folder / "data").items() if "shard_" in str(k) and "processed" in str(k)}


class Keep(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        (self.tmp / "bucket").mkdir()

    def shards(self, numbers, driven=lambda i: lifelike(drive(i), i)):
        """Replay shards with labels as the bucket has them, and their rows as prepare_shards.py makes them: ({name: (file, SHA-1)}, {shard/file: hash})"""
        import bc_loader as L
        L.init_sim()
        pc, files = self.tmp / "pc", {}
        for i in {0, *numbers}:  # find_data() looks for shard 0
            write_shard(pc / "data", driven(i), i)
        env = {**os.environ, "PYTHONPATH": f"{HERE.parent}{os.pathsep}{HERE}", "PYTHONUTF8": "1"}
        subprocess.run([sys.executable, str(HERE / "prepare_shards.py"), "--device", "cpu"], cwd=pc, env=env, check=True, stdout=subprocess.DEVNULL)
        for kind, place, ends in ("states", "v2-15hz", G.STATES), ("labels", "v2-15hz-idm-v2", G.LABELS):
            for i in numbers:
                for end in ends:
                    file = pc / f"data/gc/{kind}/shard_{i:05d}{end}"
                    files[f"{place}/gc/{file.name}"] = file, G.sha1_of(file)
        return files, {f"{k.parent.name}/{k.name}": v for k, v in hashes(pc / "data" / prepare_shards.FOLDER).items()}

    def packed_in(self, stand):
        return sorted(name.removeprefix(keep.ROWS + "/") for name in stand.files if name.startswith(keep.ROWS))

    def test_shards(self):
        files, rows = self.shards(range(6))
        broken = self.tmp / "broken"
        broken.write_bytes(files["v2-15hz/gc/shard_00004.zst"][0].read_bytes()[:5000])
        whole, files["v2-15hz/gc/shard_00004.zst"] = files["v2-15hz/gc/shard_00004.zst"], (broken, G.sha1_of(broken))
        name = keep.ROWS + "/shard_{:05d}.rows"
        with Stand(files) as stand:
            out = Computer(self.tmp / "reader", stand).run("make", code=1)
            self.assertIn("this key may only read", out)
            self.assertIn("may write: no", Computer(self.tmp / "looker", stand).run("look"))
        trouble = {"new " + name.format(1): [503, "cut", 401], "v2-15hz/gc/shard_00002.zst": ["wrong", "cut"]}
        with Stand(files, trouble=trouble, keeps=self.tmp / "bucket", all=8e6) as stand:
            first = Computer(self.tmp / "first", stand)
            first.lose(lambda: self.packed_in(stand), "make")
            begun = self.packed_in(stand)
            self.assertTrue(0 < len(begun) < 6, begun)
            stand.all = None
            second = Computer(self.tmp / "second", stand)
            out = second.run("make", code=1)
            self.assertIn("shard   4 FAILED", out)
            self.assertIn("1 shards are missing, [4]", out)
            self.assertIn(f"Backblaze has 5 of 6", out)
            for shard in begun:
                self.assertNotIn(f"shard   {int(shard[6:11])}:", out)
            self.assertEqual([f for f in (second.folder / "data").rglob("*") if f.is_file()], [])  # nothing is left on the disk
            stand.files["v2-15hz/gc/shard_00004.zst"] = whole
            out = second.run("make")
            self.assertIn("This run makes 1 more", out)
            self.assertEqual(self.packed_in(stand), [f"shard_{i:05d}.rows" for i in range(6)])
            self.assertGreater(stand.asked["new " + name.format(1)], 3)
            self.assertIn("This run makes 0 more", second.run("make"))

            other = Computer(self.tmp / "other", stand)
            shutil.copytree(self.tmp / "pc/data" / prepare_shards.FOLDER / "shard_00000", other.folder / "data" / prepare_shards.FOLDER / "shard_00000")
            stand.trouble = {name.format(3): ["wrong", 503, "cut"]}
            other.run("bring")
            self.assertEqual(other.rows(), rows)
            self.assertEqual(stand.asked[name.format(0)], 0)
            self.assertIn("6 packed shards", other.run("look"))
            self.assertEqual(list((other.folder / "data/keep").rglob("*.rows")), [])

    def test_shards_of_the_pc(self):
        """Those that are prepared here are only packed and sent. They stay, and so does everything else."""
        files, rows = self.shards(range(3))
        pc = Computer(self.tmp / "copy", None)
        shutil.copytree(self.tmp / "pc/data", pc.folder / "RocketPreTrain/data")
        shutil.rmtree(pc.folder / "RocketPreTrain/data" / prepare_shards.FOLDER / "shard_00002")
        before = hashes(pc.folder)
        with Stand(files, keeps=self.tmp / "bucket", trouble={f"new {keep.ROWS}/shard_00001.rows": [403]}) as pc.stand:
            out = pc.run("make", "--only", "0", "1", code=1)
            self.assertIn("Caps & Alerts", out)
            self.assertIn("goes on from here", out)
            out = pc.run("make")
            self.assertEqual(len(self.packed_in(pc.stand)), 3)
            self.assertEqual(len(re.findall(r" plays, \d+ s", out)), 1)
            self.assertEqual({k: v for k, v in hashes(pc.folder).items() if "keep" not in k.parts}, before)
            other = Computer(self.tmp / "other", pc.stand)
            other.run("bring", "--only", "2")
            self.assertEqual({k[:11] for k in other.rows()}, {"shard_00002"})
            other.run("bring")
            self.assertEqual(other.rows(), rows)

    def test_training(self):
        """One computer sends Nexto's play. A second one trains and is taken away, and a third goes on after the last checkpoint."""
        import torch

        numbers = 0, 1, 2, 10
        files, rows = self.shards(numbers, lambda i: make_late(drive(i)))
        with Stand(files, keeps=self.tmp / "bucket") as stand:
            pc = Computer(self.tmp / "with_nexto", stand)
            collect_nexto(pc.folder / "data", 300)
            plain_labels(pc.folder / "data")
            for name in keep.COLLECTED:
                (pc.folder / f"data/{name}/manifest.json").write_text(json.dumps({"beta": 1, "name": name}))
            before = hashes(pc.folder)
            self.assertIn("6 parts and labels are here, 0 in Backblaze, 6 are sent now", pc.run("nexto"))
            self.assertIn("6 parts and labels are here, 6 in Backblaze, 0 are sent now", pc.run("nexto"))
            self.assertEqual(hashes(pc.folder), before)
            (pc.folder / "data/nexto_exact_more/manifest.json").write_text("{}")
            self.assertIn("another Nexto collection", pc.run("nexto", code=1))

            pc.run("make")
            how = "train", "test-night", "--nexto", "--plain", "--quick", "64", "--passes", "2", "--fewest", "3", "--lessons", "80", "--device", "cpu"
            bots = [f"runs/test-night/checkpoint_v4_all-improvements-with-Nexto-plain-quick-64_all-mean_{n}.pt" for n in range(1, 9)]
            stand.trouble = {"new " + bots[0]: [503]}
            Computer(self.tmp / "taken_away", stand).lose(lambda: any(name in stand.files for name in bots[1:]), *how)
            sent = [name for name in bots if name in stand.files]
            self.assertNotIn(bots[-1], sent)
            stand.trouble = {sent[-1]: ["wrong"]}
            out = (last := Computer(self.tmp / "next", stand)).run(*how)
            self.assertIn(f"It goes on after {Path(sent[-1]).name}", out)
            self.assertNotIn("Full boost tanks: a small network learns", out)
            self.assertEqual({k: v for k, v in last.rows().items() if k in rows}, rows)
            here = {k: v for k, v in hashes(last.folder).items() if "nexto" in str(k)}
            self.assertEqual(here, {k: v for k, v in before.items()})
            self.assertLessEqual({bots[3], bots[7]}, stand.files.keys())  # the last of each pass, which stay on the computer too
            saved = torch.load(stand.files[bots[-1]][0], weights_only=True)
            self.assertEqual((int(saved["optimizer"]["state"][0]["step"]), saved["shards"]), (80, [0, 1, 2]))
            self.assertIn("DONE", Computer(self.tmp / "late", stand).run(*how))  # nothing is left to do


if __name__ == "__main__":
    unittest.main()
