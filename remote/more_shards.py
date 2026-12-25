"""The best way to copy people from ten shards, on as many shards as the disk holds.

"no spin more games" learns like "no spin longer" of clean_shards.py, from the best plays of up to
SHARDS shards. Small bots gain most when the games and the training grow together: about PASSES
passes over the best plays, half of them seen in the mirror.

First it asks for Backblaze's two keys. Without them it only finishes the ten-shard bots, which it
does next anyway, so that the two can be compared. Each new shard is downloaded and prepared, its best
plays are kept (0.6 GB instead of 3 GB), and what this job wrote on the way is deleted again. What was
there before is only read, except with --delete-repaired-rows. Safe to run again: finished shards and
checkpoints are reused.
"""
import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import clean_shards as C

SHARDS, FEWEST = 50, 20  # in all, the ten of clean_shards.py included. With fewer than FEWEST it isn't worth a training
PASSES = 7  # over the best plays
AT_ONCE = 2  # shards that are downloaded and prepared together
GB = {"on the way": 3.3, "best plays": .62}  # per shard: download and prepared rows, and what stays
NEW = "no spin more games"
MATCHES = (*((other + how, NEW + how) for how in (C.STEADY, C.SHARP) for other in ("Nexto bot", C.LONG, "no spin on time", "today's V4")),
           ("Nexto bot" + C.STEADY, NEW + C.KICKS), ("Nexto bot" + C.KICKS, NEW + C.KICKS), (NEW + C.LAST + C.STEADY, NEW + C.STEADY))


def paste(what):
    """A line that is typed or pasted into the window. Windows doesn't show it there."""
    print(f"\n>>> Paste the Backblaze {what} and press Enter. The window doesn't show it: ", end="", flush=True)
    if os.name != "nt" or not sys.stdin.isatty():
        return input().strip()
    import ctypes
    from ctypes import wintypes
    kernel, mode = ctypes.WinDLL("kernel32"), wintypes.DWORD()
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    window = kernel.GetStdHandle(wintypes.DWORD(-10))
    if not kernel.GetConsoleMode(window, ctypes.byref(mode)):
        return input().strip()
    kernel.SetConsoleMode(window, mode.value & ~0x4)  # no echo
    try:
        return input().strip()
    finally:
        kernel.SetConsoleMode(window, mode.value)


def sign_in(b2):
    """The bucket, or None without keys. They come from the environment or the window and are never printed or saved."""
    names = {"B2_APPLICATION_KEY_ID": "key ID", "B2_APPLICATION_KEY": "application key"}
    for _ in range(3):
        for name, what in names.items():
            if not os.getenv(name):
                os.environ[name] = paste(what)
                print(f"\nGot {len(os.environ[name])} characters.", flush=True)
                if not os.environ[name]:
                    return None
        try:
            return b2._authenticate()
        except Exception as e:
            print(f"Backblaze did not accept the keys ({type(e).__name__}).", flush=True)
            for name in names:
                del os.environ[name]
    return None


def look_up(bucket, indices):
    """The shards of these that Backblaze has with their labels."""
    size = {}
    for folder in ("v2-15hz/gc", "v2-15hz-idm-v2/gc"):
        for file, _ in bucket.ls(folder):
            size[file.file_name] = file.size
    names = {i: [f"v2-15hz/gc/shard_{i:05d}{e}" for e in (".zst", ".json", ".events.bin")]
             + [f"v2-15hz-idm-v2/gc/shard_{i:05d}{e}" for e in (".idm.npz.zst", ".idm.json")] for i in indices}
    there = [i for i, files in names.items() if all(f in size for f in files)]
    print(f"Backblaze has {sum(name.endswith('.idm.npz.zst') for name in size)} labelled shards of this rank, "
          f"{sum(size.values()) / 1e9:.0f} GB. Of the {len(names)} wanted ones {len(there)} are there, "
          f"{sum(size[f] for i in there for f in names[i]) / 1e9:.1f} GB to download.", flush=True)
    return there


def early_rows(job):
    """Worker: how many rows back each button label must come from [n,2], as in timing_repair.fix_replays."""
    from bc_loader import fix_orientation, load_action_table
    from timing_repair import CARS, body_ages, frame_ticks, input_lead, label_rows, row_clock

    stored, ids, replays = job
    back, table, start = np.zeros((len(stored), 2), np.int8), load_action_table(), 0
    for length, _, _ in replays:
        s = slice(start, start + length)
        a = fix_orientation(stored[s].astype(np.float32))
        dt = row_clock(a)
        for k, o in enumerate(CARS):
            car = a[:, o:o + 26]
            n = round(input_lead(car.astype(np.float64), dt, body_ages(car, dt, frame_ticks(dt))) / 8)
            back[s, k] = label_rows(ids[s, k], table, n)
        start += length
    return back


def best_plays(pool, judge, data, shard, i, folder, lead, device):
    """The best quarter of a prepared shard's plays, with V2's labels on time."""
    from loader import _manifest
    from pick_plays import choose, gains, score, write

    raw, meta, events = C.read_shard(data, i)
    ids = C.read_labels(data, "v2", i, len(raw))
    back = np.concatenate(list(pool.map(early_rows, C.replay_jobs(raw, ids, meta, events))))
    labels = [np.load(shard.path / f"{b['id']:05d}.targets.npy") for b in _manifest(shard.path)["blocks"]]
    labels, _ = C.move_labels(labels, back)
    labels, _ = C.move_labels(labels, np.full_like(back, 1 - lead))
    value, row, view = score(shard, judge, device)
    mask = choose([value], [gains(value, row, view)], 1 / C.PASSES)["best"][0]
    return write(shard, mask, folder / shard.path.name, {"share": 1 / C.PASSES, "labels": "v2", "label_lead": lead - 1}, labels)


def files_of(data, i):
    """Everything that downloading and preparing a shard writes."""
    from bc_loader import Shard
    from loader import _paths

    states, labels, cache, prepared = _paths(data, "gc", i)
    stem = f"shard_{i:05d}"
    return [prepared, Shard.local(states / f"{stem}.zst", cache, labels).cache,
            *(states / (stem + e) for e in (".zst", ".json", ".events.bin")), *(labels / (stem + e) for e in (".idm.npz.zst", ".idm.json"))]


def without_keys(text):
    for name in ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY"):
        text = text.replace(os.environ[name], "***")
    return text


def delete(paths):
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def add_shards(b2, data, missing, folder, lead, args):
    """Download, prepare, pick and tidy up, a few shards at a time.

    A shard that fails twice is left out, and after args.hours it stops with the shards it has.
    """
    from pick_plays import Value

    judge, start, groups, failed = Value.load().to(args.device), time.monotonic(), [], []
    for k in range(0, len(missing), AT_ONCE):
        groups.append(missing[k:k + AT_ONCE])
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        while groups:
            if time.monotonic() - start > args.hours * 3600:
                print(f"{args.hours:g} hours are over, going on with the shards that are there.", flush=True)
                break
            group = groups.pop(0)
            made = [path for i in group for path in files_of(data, i) if not path.exists()]
            try:
                for i, shard in zip(group, b2.prepare_shards("gc", group, workers=min(AT_ONCE, args.workers))):
                    best_plays(pool, judge, data, shard, i, folder, lead, args.device)
            except Exception as e:
                print(f"{without_keys(traceback.format_exc())}\nShards {group} failed: {type(e).__name__}.", flush=True)
                again = [i for i in group if not (folder / f"shard_{i:05d}").exists()]
                if failed.count(tuple(again)) or len(failed) > 8:
                    print(f"Going on without shards {again}.", flush=True)
                else:
                    failed.append(tuple(again))
                    time.sleep(args.patience)
                    groups.append(again)
            finally:
                delete(made)
            done = sum((folder / f"shard_{i:05d}").exists() for i in missing)
            if done:
                print(f"  {done}/{len(missing)} new shards | {C.minutes(start)}, about "
                      f"{(time.monotonic() - start) / done * (len(missing) - done) / 60:.0f} left", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=SHARDS)
    p.add_argument("--fewest", type=int, default=FEWEST)
    p.add_argument("--passes", type=int, default=PASSES, help="Over the best plays")
    p.add_argument("--reserve", type=float, default=10, help="GB of the disk that stay free")
    p.add_argument("--hours", type=float, default=3, help="Stop adding shards after this long")
    p.add_argument("--delete-repaired-rows", action="store_true",
                   help="Delete what job 007 made for three of its bots (cleaned-*, 31 GB). It can make it again in half an hour")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--ten", type=int, default=C.SHARDS, help="Shards that clean_shards.py used, for testing only")
    p.add_argument("--patience", type=int, default=60, help="Seconds before a failed shard is tried again")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    from loader import BackblazeLoader, PreparedShard, _manifest
    from main import Model
    from model.train import Optimise
    from retrain_v4 import find_data, smoke_test

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    home, ten = data.parent, range(args.ten)

    def trained(name, passes):
        return max(home.glob(f"checkpoint_v4_{name.replace(' ', '-')}_*-mean_{passes}.pt"), default=None)

    source = sorted((data / "processed").glob("best-plays-v2-lead*/gc"))
    bots = {"no spin on time": trained("no spin on time", C.PASSES), "today's V4": home / "checkpoint_v4_orientfix_1.pt",
            "Nexto bot": next((r / "checkpoints/nexto_exact/epoch_001.pt" for r in (Path.cwd(), home)
                               if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file()), None)}
    if len(source) != 1 or None in bots.values():
        C.stop("this needs the finished job 007-human-copies.")
    source, lead = source[0], int(source[0].parent.name[-1])
    folder = source.parent.with_name(f"more-plays-v2-lead{lead}") / "gc"

    def there(i):
        return (folder / f"shard_{i:05d}").exists()

    def room():
        """How many new shards fit on the disk."""
        free = shutil.disk_usage(data).free / 1e9
        fits = max(0, int((free - args.reserve - AT_ONCE * GB["on the way"]) / GB["best plays"]))
        print(f"Free disk space: {free:.0f} GB, enough for {fits} new shards.", flush=True)
        return fits

    missing, b2 = [i for i in range(args.ten, args.shards) if not there(i)], BackblazeLoader(data)
    if missing:
        print("The new shards come from your Backblaze bucket. To leave them out, press Enter without a key.")
        bucket = sign_in(b2)
        missing = look_up(bucket, missing) if bucket else []
        print("All set. Nothing more to type, the PC can be left alone." if bucket else "No new shards.", flush=True)

    if not trained(C.LONG, C.PASSES * C.LONGER):  # as a program of its own, without the keys
        code = subprocess.run([sys.executable, str(Path(C.__file__)), "--matches", "longer", "kick-offs", "--device", args.device],
                              env={k: v for k, v in os.environ.items() if not k.startswith("B2_")}).returncode
        C.stage(f"The ten-shard bots are done (exit code {code})")
    if trained(C.LONG, C.PASSES * C.LONGER):
        bots[C.LONG] = trained(C.LONG, C.PASSES * C.LONGER)
    if not missing and not any(map(there, range(args.ten, args.shards))):
        return

    if missing:
        C.stage("Adding shards")
        if args.delete_repaired_rows:
            old = sorted((data / "processed").glob("cleaned-*"))
            print("Deleting " + ", ".join(path.name for path in old), flush=True)
            delete(old)
        for leftover in folder.glob("*.partial-*"):  # only one job runs at a time
            shutil.rmtree(leftover, ignore_errors=True)
        add_shards(b2, data, missing[:room()], folder, lead, args)
    new = [i for i in range(args.ten, args.shards) if there(i)]
    if args.ten + len(new) < args.fewest:
        C.stop(f"{len(new)} new shards are too few to train on. They are kept, so the job can be started again.")

    def opened(path):
        return PreparedShard(path, _manifest(path)["rows"])

    rows = [C.with_labels(opened(source / f"shard_{i:05d}"), source / f"shard_{i:05d}.on-time") for i in ten]
    rows += [opened(folder / f"shard_{i:05d}") for i in new]
    bots[NEW] = home / f"checkpoint_v4_{NEW.replace(' ', '-')}_{len(rows)}-lead{lead}-mean_{args.passes}.pt"
    if not bots[NEW].exists():
        C.stage(f"Training: {NEW}, {len(rows)} shards, {sum(s.rows for s in rows):,} best plays, {args.passes} passes")
        smoke_test(rows[-1], args.device, C.AVERAGE, mirror=True)
        for epoch in range(1, args.passes):  # left by a run that was stopped halfway
            bots[NEW].with_name(bots[NEW].name.replace(f"_{args.passes}.pt", f"_{epoch}.pt")).unlink(missing_ok=True)
        torch.manual_seed(67)
        start = time.monotonic()
        Optimise(epochs=args.passes, minibatch_size=2048, shards=rows, model=C.hide_spin(Model()), device=args.device, log_every=2000,
                 checkpoint_prefix=str(bots[NEW]).removesuffix(f"_{args.passes}.pt"), label_version="v2", average=C.AVERAGE, mirror=True)
        print(f"Took {C.minutes(start)}. Saved next to the data folder.", flush=True)

    C.stage("Matches")
    torch.cuda.empty_cache()  # the processes that play need the room
    matches = [pair for pair in MATCHES if all(any(name.startswith(bot) for bot in bots) for name in pair)]
    summary = C.play_all(matches, bots, args.device, args.games, args.steps or compare_bots.STEPS, args.workers)
    C.stage("Summary")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
