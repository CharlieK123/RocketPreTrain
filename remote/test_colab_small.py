"""The notebook's whole way with small shards, stand-ins for Colab and Backblaze, and machines that are taken away.

    python remote/test_colab_small.py        # Linux only, as Colab
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import colab_small as C  # noqa: E402
import get_shards as G  # noqa: E402
from test_get_shards import KEYS, Stand  # noqa: E402
from test_prepare_shards import lifelike  # noqa: E402
from test_retrain import drive, write_shard  # noqa: E402

FEW = ["--device", "cpu", "--kicks", "200", "--steps", "12", "--batch", "64", "--decisions", "1000", "--matches", "8", "--length", "24", "--size", "128", "--games", "8", "--play", "30",
       "--trainings", "1", "--onward", ".002", ".003", "--beside", "3"]


def bucket(folder):
    """Three small shards as Backblaze has them: {name: (file, SHA-1)}."""
    import bc_loader as L
    L.init_sim()
    out = {}
    for i in range(3):
        write_shard(folder, lifelike(drive(i), i), i)
        for place, kind, ends in ("v2-15hz", "states", G.STATES[:2]), ("v2-15hz-idm-v2", "labels", G.LABELS):
            for end in ends:
                file = folder / "gc" / kind / f"shard_{i:05d}{end}"
                out[f"{place}/{G.RANK}/{file.name}"] = file, hashlib.sha1(file.read_bytes()).hexdigest()
    return out


class Screen:
    """What the notebook shows, printed here as well."""

    def __init__(self):
        self.text, self.out = "", sys.__stdout__

    def write(self, text):
        self.text += text
        self.out.write(text)

    def flush(self):
        self.out.flush()


class ColabSmall(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        self.stand = self.enterContext(Stand(bucket(self.root / "bucket")))
        self.keep, self.machines, self.ended, self.asked = self.root / "Drive" / C.KEEP, 0, [], 0
        self.secrets = []  # one pair for each time that it looks
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=lambda at: (Path(at) / "MyDrive").mkdir(parents=True), flush_and_unmount=lambda: self.ended.append("flushed"))
        colab.runtime = types.SimpleNamespace(unassign=lambda: self.ended.append("given back"))

        def get(name):
            pair = self.secrets[min(self.asked // 2, len(self.secrets) - 1)] if self.secrets else {}
            self.asked += 1
            if name not in pair:
                raise KeyError(name)
            return pair[name] + "\n"
        colab.userdata = types.SimpleNamespace(get=get)
        google = types.ModuleType("google")
        google.colab = colab
        old = {name: sys.modules.get(name) for name in ("google", "google.colab")}
        sys.modules |= {"google": google, "google.colab": colab}
        self.addCleanup(lambda: [sys.modules.pop(name) if module is None else sys.modules.__setitem__(name, module) for name, module in old.items()])
        for name, value in dict(DRIVE=self.root / "Drive", install=lambda: None, WAIT=12).items():
            self.enterContext(mock.patch.object(C, name, value))

    def machine(self, *more, until=None, secrets=()):
        """Run all on a new machine. until: the machine goes away once this part is in Drive. Returns what the notebook showed."""
        self.machines += 1
        C.WORK, self.secrets, self.asked, self.ended[:] = self.root / f"machine_{self.machines}", list(secrets), 0, []
        screen, over = Screen(), threading.Event()
        print(f"\n######## machine {self.machines}", flush=True)

        def take_away():
            while not over.wait(.05):
                if list(self.keep.glob(until)):
                    for pid in subprocess.run(["pgrep", "-f", f"colab_small.py --keep {self.keep}"], capture_output=True, text=True).stdout.split():
                        os.killpg(int(pid), signal.SIGKILL)
                    return
        if until:
            threading.Thread(target=take_away).start()
        try:
            with redirect_stdout(screen):
                C.go("--api", self.stand.url, *more, *FEW)
        finally:
            over.set()
        for key in KEYS:
            self.assertNotIn(key, screen.text)
            self.assertNotIn(key, (self.keep / "log.txt").read_text())
        self.assertEqual(self.ended, ["flushed", "given back"])
        return screen.text

    def test_drive_does_not_answer(self):
        """Errno 5 is what Colab's Drive gives in a bad minute. It never costs a finished part."""
        def list_with(name):
            folder = self.root / name
            (folder / "logs").mkdir(parents=True)
            (folder / "done").mkdir()
            (folder / "settings.json").write_text("{}")
            for i in range(20):
                (folder / f"logs/match_{i}.txt").write_text(f"log {i}")
                (folder / f"done/match_{i}.json").write_text(json.dumps({"line": f"match {i}"}))
            return folder

        kept = C.Kept(self.keep, list_with("first"))
        kept.bring()
        kept.save()
        files = {p.name: p.read_bytes() for p in self.keep.iterdir()}
        self.assertEqual(len(files), 21)

        copyfile, listdir, tries = shutil.copyfile, os.listdir, []

        def bad_until(count, real):
            def do(source, *more):
                if str(source).startswith(str(self.keep)):
                    tries.append(source)
                    if len(tries) <= count:
                        raise OSError(5, "Input/output error")
                return real(source, *more)
            return do

        with mock.patch.object(C, "PATIENCE", (0, .1, .1)):
            for name, real in ("copyfile", copyfile), ("listdir", listdir):
                where = shutil if name == "copyfile" else os
                tries.clear()
                with mock.patch.object(where, name, bad_until(10 ** 9, real)):
                    kept = C.Kept(self.keep, self.root / f"never_{name}")
                    self.assertRaises(OSError, kept.bring)
                tries.clear()
                with mock.patch.object(where, name, bad_until(2, real)):
                    kept = C.Kept(self.keep, self.root / f"later_{name}")
                    kept.bring()
                self.assertEqual(len(list((self.root / f"later_{name}/done").glob("*.json"))), 20)
                self.assertEqual(len(kept.there), 20)
                self.assertEqual({p.name: p.read_bytes() for p in self.keep.iterdir()}, files)

        # Drive doesn't take new parts for a while: the list goes on, and they are saved later.
        kept = C.Kept(self.keep, list_with("second"))
        for file in self.keep.iterdir():
            file.unlink()
        with mock.patch.object(tarfile, "open", side_effect=OSError(5, "Input/output error")):
            kept.save()
        self.assertFalse(kept.there)
        kept.quiet = 0
        kept.save()
        self.assertEqual(len(kept.there), 20)

        # Neither do the log and the end of the session stop at it.
        with mock.patch.object(C, "WORK", self.root):
            self.assertEqual(C.follow([sys.executable, "-c", "print('hello')"], os.environ, self.root / "no such folder/log.txt"), 0)
        self.ended.clear()

        def broken():
            raise OSError(5, "Input/output error")
        with mock.patch.object(sys.modules["google.colab"].drive, "flush_and_unmount", broken):
            C.give_back()
        self.assertEqual(self.ended, ["given back"])

    def test_whole_way(self):
        # Without a graphics card it says which machine to pick and gives this one back at once.
        out = self.machine()
        self.assertIn("Change runtime type > L4", out)
        self.assertNotIn("ended early", out)

        # Nobody adds the keys. Then there are wrong ones, then the right ones, and the machine goes away after the first bot.
        self.assertIn("The keys didn't come", self.machine("--any-machine"))
        out = self.machine("--any-machine", secrets=[{}, *[dict(zip(C.KEYS, ("wrong", "keys")))] * 2, dict(zip(C.KEYS, KEYS))], until="copy_*.tar")
        for text in "keys are needed, this once", "refused these two keys", "only this once", "every play of shard 1", "ended early":
            self.assertIn(text, out)
        self.assertFalse(list((C.WORK / "data/gc").rglob("shard_00002*")))
        shutil.rmtree(C.WORK)

        # One file in Drive was cut short, of a part that the others don't need any more.
        kept = {p.name: p.read_bytes() for p in self.keep.glob("*.tar")}
        self.assertLessEqual({"rows_0.tar", "rows_1.tar", "kicks.tar"}, set(kept))
        broken = next(name for name in kept if name.startswith("copy"))
        (self.keep / broken).write_bytes(kept.pop(broken)[:20_000])

        # A new machine downloads nothing, does the rest, and what was finished stays as it was.
        before = sum(self.stand.asked.values())
        out = self.machine("--any-machine")
        self.assertEqual(sum(self.stand.asked.values()), before)
        self.assertFalse((C.WORK / "data/gc").exists())
        self.assertIn(f"{broken} in Drive was cut short", out)
        self.assertNotIn("ended early", out)
        self.assertRegex(out, r"BC with La-JEPA against normal BC, after PPO, 64x2: [+-]\d")
        self.assertEqual({name: (self.keep / name).read_bytes() for name in kept}, kept)
        folder = C.WORK / "data/processed/small-tests"
        done = {p.stem for p in (folder / "done").glob("*.json")}
        self.assertEqual({p.stem for p in self.keep.glob("*.tar")}, done)
        self.assertIn(f"{len(done)} finished parts are in Google Drive", out)
        self.assertFalse(list(self.keep.glob("*.part")))

        # Everything that a part made is in its file.
        held = set()
        for file in self.keep.glob("*.tar"):
            with tarfile.open(file) as saved:
                held |= set(saved.getnames())
        here = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
        self.assertEqual(here - held, {"settings.json"})

        # Once more: it only shows the results.
        start = time.monotonic()
        out = self.machine("--any-machine")
        self.assertIn(f"Those {len(done)} of {len(done)} parts were done before", out)
        self.assertRegex(out, r"BC with La-JEPA against normal BC, after PPO, 64x2: [+-]\d")
        self.assertLess(time.monotonic() - start, 60)
        self.assertEqual(json.loads((self.keep / "settings.json").read_text())["longest"], C.LONGEST)


if __name__ == "__main__":
    unittest.main(verbosity=2)
