"""Bots that copy people from ten shards and then from up to SHARDS, with a light and with the usual network.

Every bot learns with labels on time, clock, score and how fast it turns on its wheels hidden, and half of the plays
seen in the mirror. All but the last ones use the light kind of network that all the small test bots have (model/light.py).
A play costs it a twelfth of what it costs main.Model.

People follow plans that a row doesn't show. A bot with "both plans" is told two of them in training: the way
to the full tank that the person picks up within 3 seconds (errand.py), and when the person is the next to
touch the ball (touch.py). In matches two small networks guess what a person would do. "Steady but softer"
raises the odds to the power of 1.4 instead of squaring them, which small bots with both plans liked better.

  both plans               ten shards, the best quarter of the plays, as in clean_shards.py
  no plan                  the same, told nothing, so nothing in it comes from the future
  both plans all plays     all plays of the ten shards, told how good each one was (every_play.py). In matches it
                           always plays the good kind
  both plans in two steps  first all plays, not told how good they were, then half as many passes over the best
                           quarter at a tenth of the learning rate, as AlphaStar did with its strongest players
  Nexto bot light          only to measure against: the same network, taught as long by the play of Nexto itself
                           that the Nexto bot learned from
Then come up to SHARDS shards, and whichever kind won goes on, "no plan" left aside:
  ... more games           small bots gain most when the games and the training grow together: PASSES passes, or 4
                           if it learns from all plays
  ... usual network        main.Model, ten shards
  ... usual network more games   if it beat the light network, main.Model with all shards
  ... more games wide      if not, the light network with all shards, twice as wide

First it asks for Backblaze's two keys. Without them it only trains on the ten shards. Each new shard is
downloaded and prepared, all its plays are kept in two fifths of the space (every_play.py), and what this job
wrote on the way is deleted again. What was there before is only read, except with --delete-repaired-rows. It can be
stopped at any time: run again, it goes on after the last finished shard, bot or match. Needs the finished job 007
(clean_shards.py). After every match stands how both bots play, beside people (style.py).
"""
import argparse
import itertools
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import clean_shards as C

SHARDS, FEWEST = 50, 20  # in all, the ten of clean_shards.py included. With fewer than FEWEST it isn't worth a training
PASSES = 7  # over the plays of all shards
MOST = 8e8  # rows a training goes through at most: 4 passes over all plays of 50 shards, about 3 hours for the wide one
AT_ONCE = 2  # shards that are downloaded and prepared together
GB = {"on the way": 3.3, "kept": 1, "Nexto's play": 3}  # per shard: download and prepared rows, and what stays
NEXTO, TRAINED = "Nexto bot", "Nexto bot trained longest"  # one epoch, and the last one there is
COLLECTED = "nexto_exact_v3", "nexto_exact_more"  # folders with Nexto's own play: what the Nexto bot learned from, and more_nexto.py's
BOTH, NONE, TAUGHT = "both plans", "no plan", "Nexto bot light"
EVERY = BOTH + " all plays"
STEPS, FIRST = BOTH + " in two steps", " first step"
MORE, WIDE, USUAL = " more games", " more games wide", " usual network"


def bigger(kind):
    """The matches of the bigger bots, of the kind that won on the ten shards."""
    return ((kind + C.STEADY, kind + MORE + C.STEADY),
            (kind + C.SHARP, kind + MORE + C.SHARP),
            (NEXTO + C.KICKS, kind + MORE + C.KICKS),
            (TRAINED + C.KICKS, kind + MORE + C.KICKS),
            (TAUGHT + C.KICKS, kind + MORE + C.KICKS),
            (kind + C.STEADY, kind + USUAL + C.STEADY),
            (kind + C.SHARP, kind + USUAL + C.SHARP),
            (NEXTO + C.KICKS, kind + USUAL + C.KICKS),
            (kind + MORE + C.STEADY, kind + USUAL + MORE + C.STEADY),
            (kind + MORE + C.SHARP, kind + USUAL + MORE + C.SHARP),
            (TRAINED + C.KICKS, kind + USUAL + MORE + C.KICKS),
            (TAUGHT + C.KICKS, kind + USUAL + MORE + C.KICKS),
            (kind + MORE + C.STEADY, kind + WIDE + C.STEADY),
            (kind + MORE + C.SHARP, kind + WIDE + C.SHARP),
            (TRAINED + C.KICKS, kind + WIDE + C.KICKS),
            (TAUGHT + C.KICKS, kind + WIDE + C.KICKS))


MATCHES = ((TRAINED + C.STEADY, "no spin on time" + C.STEADY),  # the same network, taught by Nexto or by people
           (TRAINED + C.SHARP, "no spin on time" + C.SHARP),
           ("no spin on time" + C.STEADY, BOTH + C.STEADY),
           ("no spin on time" + C.SHARP, BOTH + C.SHARP),
           ("today's V4" + C.STEADY, BOTH + C.STEADY),
           (NEXTO + C.SHARP, BOTH + C.SHARP),
           (NEXTO + C.STEADY, BOTH + C.STEADY),
           (BOTH + C.CALM, BOTH + C.STEADY),
           (BOTH + C.STEADY, BOTH + C.SOFTER),
           (NEXTO + C.STEADY, BOTH + C.KICKS),
           (NEXTO + C.KICKS, BOTH + C.KICKS),
           (TRAINED + C.KICKS, BOTH + C.KICKS),
           (NONE + C.STEADY, BOTH + C.STEADY),
           (NONE + C.SHARP, BOTH + C.SHARP),
           (NEXTO + C.SHARP, NONE + C.SHARP),
           (BOTH + C.STEADY, EVERY + C.STEADY),
           (BOTH + C.SHARP, EVERY + C.SHARP),
           (NEXTO + C.KICKS, EVERY + C.KICKS),
           (BOTH + C.STEADY, STEPS + C.STEADY),
           (BOTH + C.SHARP, STEPS + C.SHARP),
           (EVERY + C.STEADY, STEPS + C.STEADY),
           (NEXTO + C.STEADY, TAUGHT + C.STEADY),
           (TAUGHT + C.KICKS, BOTH + C.KICKS),
           (TAUGHT + C.KICKS, EVERY + C.KICKS),
           (TAUGHT + C.KICKS, STEPS + C.KICKS),
           *bigger(BOTH), *bigger(EVERY), *bigger(STEPS))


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


def plans(shard):
    """What the player of each prepared row was about to do [n, 2]: the full tank that they were on the way to, and the
    rows until their next touch, -1 = none. Only all rows of a shard show the pick-ups and the touches."""
    import errand
    import touch
    from pick_plays import blocks_of

    parts = [(np.array(x[:, :2]), np.array(x[:, errand.BOOST]), touch.facts(x), np.array(t["row"]), np.array(t["perspective"]))
             for x, t in blocks_of(shard)]
    xy, boost, facts, row, view = (np.concatenate(q) for q in zip(*parts))
    out = np.stack([errand.labels(xy, boost, row, view), touch.labels(facts, row, view)], 1)
    tank, ball = (out >= 0).mean(0)
    print(f"  {shard.path.name}: in {tank:.1%} of the rows the player is on the way to a full tank, "
          f"in {ball:.1%} they touch the ball next", flush=True)
    return out


def keep_plays(pool, judge, data, shard, i, folder, lead, device):
    """All plays of a prepared shard, with V2's labels on time, both plans, and how good each play was."""
    from every_play import how_good, keep
    from loader import _manifest
    from pick_plays import gains, score

    raw, meta, events = C.read_shard(data, i)
    ids = C.read_labels(data, "v2", i, len(raw))
    back = np.concatenate(list(pool.map(early_rows, C.replay_jobs(raw, ids, meta, events))))
    labels = [np.load(shard.path / f"{b['id']:05d}.targets.npy") for b in _manifest(shard.path)["blocks"]]
    labels, _ = C.move_labels(labels, back)
    labels, _ = C.move_labels(labels, np.full_like(back, 1 - lead))
    value, row, view = score(shard, judge, device)
    known = {"plans": plans(shard).astype(np.int8), "how_good": how_good(value, gains(value, row, view)).astype(np.float16),
             "row": row.astype(np.int32), "perspective": view}
    keep(shard, labels, known, folder / shard.path.name, {"labels": "v2", "label_lead": lead - 1, "replays": meta["replays"]})


def who_plays(folders):
    """Ranks, and how often a player comes back, to plan a bot that learns from the best. Everyone can read the log, so
    it says nothing about who they are."""
    games = [game for f in folders for game in json.loads((f / "manifest.json").read_text())["replays"]]
    both = [game.get("players") for game in games]
    both = [[*p.values()] if isinstance(p, dict) else p if isinstance(p, list) else [] for p in both]
    seen = Counter(json.dumps(one, sort_keys=True) for players in both for one in players)
    often = [n for n in seen.values() if n >= 10]
    print(f"{len(games):,} games, ranks {dict(Counter(str(game.get('rank')) for game in games).most_common(8))}. "
          f"{len(seen):,} different players ({', '.join({type(one).__name__ for players in both for one in players}) or 'not recorded'}), "
          f"{len(often):,} of them in 10 games or more, together {sum(often):,} times.", flush=True)


def nexto_parts(split="train", collections=Path("data")):
    """The finished parts of what nexto_bc.py collected, each with the numbers among our 279 that the moves of Nexto's own table have."""
    from bc_loader import load_action_table

    found = []
    for source in (collections / name for name in COLLECTED):
        parts = [part for part in sorted((source / split).glob("part_*")) if (part / "complete.json").is_file()]
        if parts:
            same = np.abs(np.load(source / "action_table.npy")[:, None] - load_action_table()).sum(-1) < 1e-6
            if (same.sum(1) != 1).any():
                raise ValueError("Some of Nexto's moves aren't among the 279 exactly once.")
            found += [(part, same.argmax(1)) for part in parts]
    return found


def nexto_play(folder, collections=Path("data")):
    """The rows that the Nexto bot learned from (nexto_bc.py) as a prepared shard, its moves as numbers of our 279."""
    from loader import OBJ_LENGTHS, SCHEMA, TARGET_DTYPE, PreparedShard, _manifest, _publish, _signature

    if folder.exists():
        return PreparedShard(folder, _manifest(folder)["rows"])
    parts, blocks = nexto_parts(collections=collections), []
    if not parts:
        return None
    scratch = folder.with_name(folder.name + ".partial")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    for k, (part, move) in enumerate(parts):
        ids = move[np.load(part / "actions.npy")]
        targets = np.zeros(len(ids), TARGET_DTYPE)
        targets["top1"] = targets["original_top1"] = targets["topk_ids"][:, 0] = ids
        targets["topk_probs"][:, 0] = targets["confidence"] = 1
        targets["row"] = np.arange(len(ids))
        np.save(scratch / f"{k:05d}.targets.npy", targets, allow_pickle=False)
        shutil.copyfile(part / "obs.npy", scratch / f"{k:05d}.obs.npy")
        blocks.append({"id": k, "rows": len(ids), **{f"{kind}_bytes": (scratch / f"{k:05d}.{kind}.npy").stat().st_size
                                                     for kind in ("obs", "targets")}})
    rows = sum(b["rows"] for b in blocks)
    print(f"{rows:,} rows of Nexto's own play, from {' and '.join(sorted({part.parent.parent.name for part, _ in parts}))}", flush=True)
    (scratch / "manifest.json").write_text(json.dumps({"schema": SCHEMA, "signature": _signature(), "obj_lengths": OBJ_LENGTHS,
                                                       "rows": rows, "blocks": blocks}, indent=2))
    _publish(scratch, folder)
    return PreparedShard(folder, _manifest(folder)["rows"])


class Prepared:
    """Prepared shards as training batches, like every_play.Plays."""

    def __init__(self, shards, device):
        self.folders, self.device, self.shards, self.rows = shards, device, len(shards), sum(s.rows for s in shards)

    def __call__(self, epoch):
        from loader import build_obs_loader
        return build_obs_loader(self.folders, 2048, epoch=epoch, device=self.device)


def light(batches, unseen=(), width=1024):
    """The light network, its inputs scaled to some of the training rows."""
    import torch
    from model.light import Light

    rows = torch.cat([torch.cat(batch.objects, 1).cpu() for batch in itertools.islice(batches(0), 16)])
    return Light(width, unseen=unseen).scale_to(rows)


def going_on(path, make, batches):
    """The network that another training ended with."""
    import torch
    model = make(batches)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["average"])
    return model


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
    """Download, prepare, keep the plays and tidy up, a few shards at a time.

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
                    keep_plays(pool, judge, data, shard, i, folder, lead, args.device)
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
    p.add_argument("--passes", type=int, default=PASSES, help="Over the plays of all shards")
    p.add_argument("--reserve", type=float, default=10, help="GB of the disk that stay free")
    p.add_argument("--hours", type=float, default=3, help="Stop adding shards after this long")
    p.add_argument("--delete-repaired-rows", action="store_true",
                   help="Delete what job 007 made for three of its bots (cleaned-*, 31 GB). It can make it again in half an hour")
    p.add_argument("--both", action="store_true", help="Train the biggest bot of both networks, not only of the better one")
    p.add_argument("--kind", choices=(BOTH, EVERY, STEPS), help="The bigger bots are of this kind, even if another one won")
    p.add_argument("--later", type=int, default=0, help="Take every label from this many rows later instead of on time")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--ten", type=int, default=C.SHARDS, help="Shards that clean_shards.py used, for testing only")
    p.add_argument("--ten-passes", type=int, default=C.PASSES * C.LONGER, help="Over the best plays of these, for testing only")
    p.add_argument("--plans", type=float, default=.1,
                   help="Stop if fewer of the rows have a full tank ahead, or a touch. In public games it's .19 and .36")
    p.add_argument("--patience", type=int, default=60, help="Seconds before a failed shard is tried again")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    from every_play import Plays
    from loader import BackblazeLoader, open_prepared
    from main import Model
    from model.light import UNSEEN
    from model.train import Optimise
    from pick_plays import Value
    from retrain_v4 import find_data, smoke_test

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    home, ten = data.parent, list(range(args.ten))
    source = sorted((data / "processed").glob("best-plays-v2-lead*/gc"))
    short = max(home.glob(f"checkpoint_v4_no-spin-on-time_*-mean_{C.PASSES}.pt"), default=None)
    nexto = next((r / "checkpoints/nexto_exact" for r in (Path.cwd(), home) if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file()), None)
    if len(source) != 1 or not all((short, nexto)):
        C.stop("this needs the finished job 007-human-copies.")
    lead = int(source[0].parent.name[-1]) + args.later  # a label comes from lead - 1 rows later
    folder = data / f"processed/every-play-v2-lead{lead}/gc"
    bots = {"today's V4": home / "checkpoint_v4_orientfix_1.pt", "no spin on time": short, NEXTO: nexto / "epoch_001.pt"}
    if max(nexto.glob("epoch_*.pt")) != bots[NEXTO]:
        bots[TRAINED] = max(nexto.glob("epoch_*.pt"))
        print(f"{TRAINED}: {bots[TRAINED].name}")

    if (plans(open_prepared("gc", 0, data)) >= 0).mean(0).min() < args.plans:
        C.stop("the rows hardly show any full tanks picked up, or any touches.")

    def ready(indices):
        return [i for i in indices if (folder / f"shard_{i:05d}").exists()]

    def free():
        return shutil.disk_usage(data).free / 1e9

    added = range(args.ten, args.shards)
    missing, b2 = [i for i in added if i not in ready(added)], BackblazeLoader(data)
    if missing:
        print("The new shards come from your Backblaze bucket. To leave them out, press Enter without a key.")
        bucket = sign_in(b2)
        missing = look_up(bucket, missing) if bucket else []
        print("All set. Nothing more to type, the PC can be left alone." if bucket else "No new shards.", flush=True)
    if missing and args.delete_repaired_rows:
        old = sorted((data / "processed").glob("cleaned-*"))
        print("Deleting " + ", ".join(path.name for path in old), flush=True)
        delete(old)
    if free() < args.reserve + (len(ten) - len(ready(ten))) * GB["kept"] + GB["Nexto's play"]:
        C.stop(f"only {free():.0f} GB of the disk are free.")

    C.stage("Keeping all plays of the ten shards")
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        for i in ten:
            if i not in ready(ten):
                keep_plays(pool, Value.load().to(args.device), data, open_prepared("gc", i, data), i, folder, lead, args.device)
    print(f"Took {C.minutes(start)}.", flush=True)
    who_plays([folder / f"shard_{i:05d}" for i in ten])

    matches, summary, means = list(MATCHES), [], {}
    book = C.Book(home / f"more_shards-lead{lead}.json", bots, args.device, args.steps or compare_bots.STEPS, args.workers)

    def plays(indices, kind):
        """What a bot of this kind learns from, in two steps the plays of the first one."""
        return Plays([folder / f"shard_{i:05d}" for i in indices], kind in (BOTH, NONE), kind != NONE, kind == EVERY, device=args.device)

    def train(name, batches, passes, make, lr=3e-4):
        """One more bot, and its matches against the bots that are there."""
        path = home / f"checkpoint_v4_{name.replace(' ', '-')}_{batches.shards}-lead{lead}-mean_{passes}.pt"
        if not path.exists():
            C.stage(f"Training: {name}, {batches.rows:,} rows, {passes} passes")
            smoke_test(batches, args.device, C.AVERAGE, True, partial(make, batches))
            for epoch in range(1, passes):  # left by a run that was stopped halfway
                path.with_name(path.name.replace(f"_{passes}.pt", f"_{epoch}.pt")).unlink(missing_ok=True)
            torch.manual_seed(67)
            start = time.monotonic()
            Optimise(epochs=passes, minibatch_size=2048, shards=batches, model=make(batches), device=args.device, log_every=2000,
                     checkpoint_prefix=str(path).removesuffix(f"_{passes}.pt"), label_version="v2", average=C.AVERAGE, mirror=True, lr=lr)
            print(f"Took {C.minutes(start)}. Saved next to the data folder.", flush=True)
        bots[name] = path
        if name.endswith(FIRST):
            return

        now = [pair for pair in matches if all(C.plain(bot) in bots for bot in pair)]
        matches[:] = [pair for pair in matches if pair not in now]
        results = book.play(now, args.games)
        summary.extend(result["line"] for result in results)
        means.update((pair, result["goals"]) for pair, result in zip(now, results))
        C.stage("Summary")
        print("\n".join(summary), flush=True)

    def grow(kind, size, indices, passes, make):
        """One more bot of a kind, in one step or in two."""
        name = kind + size
        if kind != STEPS:
            return train(name, plays(indices, kind), passes, make)
        train(name + FIRST, plays(indices, kind), passes, make)
        train(name, plays(indices, BOTH), max(1, round(passes / 2)), partial(going_on, bots[name + FIRST], make), lr=3e-5)

    def ahead(a, b):
        """Goals per game of bot b more than bot a, the mean of two matches."""
        return sum(means[a + how, b + how] for how in (C.STEADY, C.SHARP)) / 2

    def usual(_):
        return Model()

    grow(BOTH, "", ten, args.ten_passes, light)
    grow(NONE, "", ten, args.ten_passes, light)
    grow(EVERY, "", ten, args.passes, light)
    grow(STEPS, "", ten, args.passes, light)
    nexto_rows = nexto_play(folder.parent.with_name("nexto-play"))
    if nexto_rows:
        as_often = max(1, round(plays(ten, BOTH).rows / nexto_rows.rows))  # so a pass is as long as with people's best plays
        train(TAUGHT, Prepared([nexto_rows] * as_often, args.device), args.ten_passes, partial(light, unseen=UNSEEN))
        delete([nexto_rows.path])
    else:
        print("No finished collection of Nexto's own play here, so no bot is taught by it.")

    gain = {BOTH: 0, EVERY: ahead(BOTH, EVERY), STEPS: ahead(BOTH, STEPS)}
    kind = args.kind or max(gain, key=gain.get)
    print(f"\nGoals per game ahead of the best quarter alone: {gain[EVERY]:+.2f} for all plays, told how good each one was, "
          f"{gain[STEPS]:+.2f} for two steps. The next bots: {kind}.", flush=True)
    as_long = 1 if kind == BOTH else 4  # main.Model takes three hours for 7 passes over the best plays, or for 2 over all
    if missing:
        C.stage("Adding shards")
        fits = max(0, int((free() - args.reserve - AT_ONCE * GB["on the way"]) / GB["kept"]))
        print(f"Free disk space: {free():.0f} GB, enough for {fits} new shards.", flush=True)
        add_shards(b2, data, missing[:fits], folder, lead, args)
    every = ten + ready(added)
    enough = len(every) >= args.fewest
    passes = max(1, min(args.passes, int(MOST / plays(every, kind).rows)))
    if enough:
        grow(kind, MORE, every, passes, light)
    else:
        print(f"{len(ready(added))} new shards are too few to train on. They are kept for the next time.")
    grow(kind, USUAL, ten, max(1, round(args.ten_passes / as_long)), usual)
    better = ahead(kind, kind + USUAL)
    print(f"\nOn the same plays main.Model is {better:+.2f} goals per game ahead of the light network.", flush=True)
    if enough and (better > 0 or args.both):
        grow(kind, USUAL + MORE, every, max(1, round(args.passes / as_long)), usual)
    if enough and (better <= 0 or args.both):
        grow(kind, WIDE, every, passes, partial(light, width=2048))


if __name__ == "__main__":
    main()
