"""Seven bots that copy people from ten shards, against today's V4 and the Nexto bot.

  shifted     every V4 label comes from a later row, so the bot acts before its own car shows the input.
              How much later, one row or more, follows from how late V4's labels are (rows_ahead)
  cleaned     shifted, and the rows' timing is repaired (timing_repair.py)
  V2 labels   shifted, but with V2's labels
  best plays  V2 labels, and only the quarter of the rows after which the player's position improved
              most (pick_plays.py), four times
  no spin     best plays, and the bot can't see how fast its own car turns, so it can't copy its last
              input from that
  no spin on time   the same with labels from one row earlier. A later label keeps a bot from copying
              its own turning. One that can't see it may only act too early with it
All get the same number of training steps as today's V4 and play their matches. Then comes
  no spin longer    no spin on time, trained four times as long, with half of the plays seen in the
              mirror. Without the mirror small bots learned the games by heart and gained little
Bots play with the running mean of their weights. "last" bots play with the last weights, as every
bot from this PC did so far. In matches a bot draws each move from its odds, as before, or picks
"calm" (calm.py), "sharp" (from sharpened odds) or "steady" (both). With "recorded kick-offs" it
drives a person's run-up to the ball at each kick-off (kick_offs.py) and takes over after the hit.
With small bots the gains above are about three times as large when both pick sharp as when both
pick calm, and every bot is strongest when it picks steady, so the main matches are played in
several ways. Before that, the job prints how one shard is timed and where the V2 and V4 labels go
wrong. Existing data and checkpoints are only read. Safe to run again: finished shards and
checkpoints are reused.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHARDS = 10
GOAL = 10  # ticks by which a label should run ahead of the car. A stored car is 7 ticks old, so 17 ahead of what the bot sees
SPIN = slice(6, 9)  # the bot's own turn rates, the last one yaw, among the 234 numbers it sees
PASSES = 4  # over the best plays, which are 1 in PASSES of all rows
LONG, LONGER = "no spin longer", 4  # the bot that is trained LONGER times as long
AVERAGE = .1  # the bots play with the mean of their weights over the last tenth of the training, about
LAST = " last"  # plays with the last weights, not with their mean
CALM = " calm"  # steers by the average of its odds and presses a button once it is sure (calm.py)
SHARP = " sharp"  # draws each move, from its odds squared (temperature 0.5)
STEADY = " steady"  # calm, with its odds squared first
KICKS = " steady and recorded kick-offs"  # steady, but until a kick-off ball has been hit it drives a run-up of a person (kick_offs.py)
SOFTER = " steady but softer"  # steady, with less sharpened odds
LIVELY = " lively and recorded kick-offs"  # the same as KICKS, but boost, slide, jumps and flips come as often as the bot itself asks for them
FLICKS = " lively with flicks and recorded kick-offs"  # lively, and while the ball lies on the car the odds of a jump add up until it comes, then those of a flip
COOL = " network alone at temperature 0.5"  # draws each move from its odds squared, and no rule of ours changes them. Without any such word it draws from the odds as they are
EARLY = " early jumps"  # calm. Other copies of people that pick in one of these ways don't jump on their way to a kick-off ball
REAL = "the real Nexto"  # not one of our networks but Nexto itself (real_nexto.py)
COLDER = " network alone at temperature 0.3"  # the same, closer to always playing its likeliest move
BOTH = " network alone with both views at temperature 0.5"  # like COOL, but it is asked about the mirror image of the field as well (model/mirror.py)
WAYS = CALM, SHARP, STEADY, KICKS, SOFTER, LIVELY, FLICKS, COOL, COLDER, BOTH, EARLY
ALONE = {SHARP: 2, COOL: 2, COLDER: 1 / .3, BOTH: 2}  # the power of the odds from which the network alone draws
POWER = {STEADY: 2, KICKS: 2, SOFTER: 1.4, LIVELY: 2, FLICKS: 2}
PART = 32  # games of a match that one process plays
MATCHES = (("today's V4", "today's V4 calm"),
           ("today's V4 calm", "shifted last calm"),
           ("shifted calm", "cleaned calm"),
           ("shifted calm", "V2 labels calm"),
           ("V2 labels calm", "best plays calm"),
           ("best plays calm", "no spin calm"),
           ("today's V4 calm", "no spin calm"),
           ("no spin early jumps", "no spin calm"),
           ("Nexto bot", "today's V4 calm"),
           ("Nexto bot", "shifted calm"),
           ("Nexto bot", "cleaned calm"),
           ("Nexto bot", "V2 labels calm"),
           ("Nexto bot", "best plays calm"),
           ("Nexto bot", "no spin calm"),
           ("Nexto bot calm", "no spin calm"),
           ("today's V4 calm", "today's V4 sharp"),
           ("no spin calm", "no spin sharp"),
           ("today's V4 sharp", "shifted last sharp"),
           ("shifted last sharp", "shifted sharp"),
           ("V2 labels sharp", "best plays sharp"),
           ("best plays sharp", "no spin sharp"),
           ("today's V4 sharp", "no spin sharp"),
           ("no spin sharp", "no spin on time sharp"),
           ("no spin on time last sharp", "no spin on time sharp"),
           ("Nexto bot", "today's V4 sharp"),
           ("Nexto bot", "best plays sharp"),
           ("Nexto bot", "no spin sharp"),
           ("Nexto bot", "no spin on time sharp"),
           ("today's V4 steady", "no spin on time steady"),
           ("best plays steady", "no spin on time steady"),
           ("no spin steady", "no spin on time steady"),
           ("no spin on time last steady", "no spin on time steady"),
           ("Nexto bot steady", "today's V4 steady"),
           ("Nexto bot steady", "best plays steady"),
           ("Nexto bot steady", "no spin steady"),
           ("Nexto bot steady", "no spin on time steady"),
           ("Nexto bot steady", "no spin on time last steady"),  # the Nexto bot has only last weights
           ("Nexto bot steady", "no spin on time steady and recorded kick-offs"),
           ("no spin on time sharp", "no spin longer sharp"),
           ("no spin on time steady", "no spin longer steady"),
           ("today's V4 steady", "no spin longer steady"),
           ("Nexto bot", "no spin longer sharp"),
           ("Nexto bot steady", "no spin longer steady"),
           ("Nexto bot steady", "no spin longer steady and recorded kick-offs"),
           ("Nexto bot steady and recorded kick-offs", "no spin longer steady and recorded kick-offs"))


def stage(text):
    print(f"\n=== {text}", flush=True)


def stop(text):
    sys.exit(f"STOPPED: {text}")


def minutes(start):
    return f"{(time.monotonic() - start) / 60:.1f} minutes"


def only_prints(step, *args):
    """A report must not cost the run."""
    try:
        step(*args)
    except Exception:
        traceback.print_exc()
        print("This step only prints, so the job goes on.", flush=True)


def blank_rows():
    """Rows of zeros in the Nexto bot's training data. Only unfinished parts, which training skips, should have any."""
    for folder in sorted(Path("data").glob("nexto_exact*")):
        for split in ("train", "validation"):
            found = {True: [], False: []}
            for part in sorted((folder / split).glob("part_*")):
                try:
                    x = np.load(part / "obs.npy", mmap_mode="r")[::50]
                    found[(part / "complete.json").is_file()].append(float((x == 0).all(1).mean()))
                except (OSError, ValueError):
                    found[False].append(1.)
            for done, blank in found.items():
                if blank:
                    print(f"  {folder.name}/{split}: {len(blank)} {'finished' if done else 'UNFINISHED'} parts, "
                          f"{np.mean(blank):.1%} blank rows")


# ---------------------------------------------------------------- data

_builder = None


def write_observations(job):
    """Worker: gathered FP16 rows and mechanics to one block of FP16 observations."""
    global _builder
    from bc_loader import make_batch
    from model.observation import ObservationBuilder

    _builder = _builder or ObservationBuilder()
    path, rows, mechanics, view = job
    batch = make_batch(rows, mechanics, None, np.arange(len(rows)), view, None)
    obs = np.concatenate(_builder.from_bc(batch), axis=-1).astype(np.float16)
    if not np.isfinite(obs).all():
        raise ValueError(f"Non-finite observations in {path.name}")
    np.save(path, obs, allow_pickle=False)
    return path.stat().st_size


def replay_jobs(raw, ids, meta, events, size=6):
    """Groups of whole replays for timing_repair.fix_replays."""
    replays = [(r["length"], r.get("car_bodies") or [None, None],
                events[r["ev_start"]:r["ev_start"] + r["ev_length"]]) for r in meta["replays"]]
    start = 0
    for i in range(0, len(replays), size):
        group = replays[i:i + size]
        stop = start + sum(r[0] for r in group)
        yield raw[start:stop], ids[start:stop], group
        start = stop


def travel(rows, meta):
    """5/25/50/75/95th percentile of the ticks each car travels per row. Live play is 8 every time."""
    from timing_repair import CARS, travel_ticks
    out = []
    for r in meta["replays"][:60]:
        a = rows[r["start"]:r["start"] + r["length"]].astype(np.float64)
        for o in CARS:
            ticks, trusted = travel_ticks(a[:, o:o + 26])
            out.append(ticks[trusted])
    return np.percentile(np.concatenate(out), (5, 25, 50, 75, 95))


def steering_clock(rows, ids, meta, table):
    """Ticks by which the steering labels run ahead of the car, on the floor, and how well the two match.

    The turn rate follows the steering within a few ticks, so the lag at which they match
    best gives the labels' clock. Measured 3.9 ticks for true inputs in simulation. On 32
    real games with labels like V2's: 1.3 ticks ahead, match 0.90.
    """
    from bc_loader import fix_orientation
    from timing_repair import CARS, body_ages, frame_ticks, row_clock, row_offsets
    lags, total = np.arange(-16, 25), 0
    for r in meta["replays"][:40]:
        s = slice(r["start"], r["start"] + r["length"])
        a = fix_orientation(rows[s].astype(np.float32)).astype(np.float64)
        dt, offset = row_clock(a), row_offsets(a[:, 69])
        for k, o in enumerate(CARS):
            car = a[:, o:o + 26]
            at = np.arange(len(a)) * 8 - body_ages(car, dt, frame_ticks(dt)) - offset
            speed = (car[:, 3:6] / 10 * car[:, 9:12]).sum(1)
            use = (car[:, 2] < 20) & (car[:, 17] > .99) & (speed > 500)
            use[1:] &= (car[1:, :18] != car[:-1, :18]).any(1)
            use[:8] = use[-8:] = False
            row = np.floor((at[use, None] - lags) / 8).astype(int)
            y = ids[s][row, k]
            label = np.where(y < 279, table[np.minimum(y, 278), 1], 0)
            turn = (car[use, 6:9] * car[use, 15:18]).sum(1) / 1000
            total = total + np.stack([(label * turn[:, None]).sum(0), (label ** 2).sum(0), np.full(len(lags), turn @ turn)])
    c = total[0] / np.sqrt(total[1] * total[2])
    top, level = c.argmax(), .2 * min(c[0], c[-1]) + .8 * c.max()
    left, right = np.interp(level, c[:top + 1], lags[:top + 1]), np.interp(-level, -c[top:], lags[top:])
    return (left + right) / 2 - 3.9, c[top]


def rows_ahead(clock, match):
    """How many rows later a stored row's label must come from to run about GOAL ticks ahead of the car.

    2 if the clock can't be read: right for late labels like V4's seem to be, and no worse than 1 for V2's.
    """
    return min(max(round((GOAL - clock) / 8), 1), 3) if match > .6 else 2


def move_labels(targets, back):
    """Each label taken from another row of the same car. back [n,2]: rows back, or ahead if negative."""
    y = np.concatenate(targets)
    key = y["row"] * 2 + y["perspective"]
    order = key.argsort()
    wanted = key - 2 * back[y["row"], y["perspective"]].astype(np.int64)
    source = order[np.minimum(np.searchsorted(key, wanted, sorter=order), len(key) - 1)]
    found = key[source] == wanted  # a source row the loader left out keeps the old label
    out = y.copy()
    for name in ("top1", "original_top1", "topk_ids", "topk_probs", "confidence", "label_corrected"):
        out[name][found] = y[name][source[found]]
    return np.split(out, np.cumsum([len(t) for t in targets])[:-1]), (wanted != key).mean()


def open_cleaned(folder, i):
    from loader import PreparedShard, _manifest
    path = folder / f"shard_{i:05d}"
    return PreparedShard(path, _manifest(path)["rows"])


def write_labels(folder, shard, targets, about, lead):
    """Other labels for the rows of a prepared shard, in the form of a V4 label overlay. about: such an overlay's folder."""
    from loader import _manifest
    from v4_targets import _base_identity
    m, blocks = _manifest(shard.path), []
    folder.mkdir(parents=True, exist_ok=True)
    for b, t in zip(m["blocks"], targets):
        path = folder / f"{b['id']:05d}.targets.npy"
        np.save(path, t, allow_pickle=False)
        blocks.append({"id": b["id"], "rows": b["rows"], "bytes": path.stat().st_size})
    about = json.loads((about / "manifest.json").read_text())
    (folder / "manifest.json").write_text(json.dumps({**about, "rows": shard.rows, "base": _base_identity(shard, m),
                                                      "blocks": blocks, "labels": folder.suffix[1:], "label_lead": lead}, indent=2))


def with_labels(base, folder):
    from loader import PreparedShard
    from v4_targets import check_overlay
    shard = PreparedShard(base.path, base.rows, folder)
    check_overlay(shard)
    return shard


def read_labels(data, version, i, n):
    """The IDM's label for every row and player. 65535 where there is none."""
    from bc_loader import read_targets
    y = read_targets(data / "gc" / {"v2": "labels", "v4": "labels_v4"}[version] / f"shard_{i:05d}.idm.npz.zst", n)
    return np.where(y["valid"][:, None], y["top1"], 65535).astype(np.uint16)


def read_shard(data, i):
    """A stored shard: rows, metadata and events."""
    from bc_loader import decompress, load_events, read_meta
    from loader import _paths

    states = _paths(data, "gc", i)[0] / f"shard_{i:05d}.zst"
    meta = read_meta(states)
    raw = np.frombuffer(decompress(states), "<f2").reshape(meta["shape"][0], 70)
    return raw, meta, load_events(states.with_suffix(".events.bin"), meta)


def describe(raw, rows, back, mechanics, meta, events, moved):
    """What the first shard's rows look like, before and after the repair."""
    import shard_clock
    import touch_clock

    print("  Row times, as stored:")
    only_prints(shard_clock.report, raw, meta, events)
    before, after = travel(raw, meta), travel(rows, meta)
    for name, t in (("stored", before), ("repaired", after)):
        print(f"  Ticks each car travels per row, {name:8s}: " + " / ".join(f"{v:.1f}" for v in t))
    print(f"  Handbrake known from the replay's events in {(mechanics[:, [12, 25]] >= 0).mean():.1%} of rows")
    only_prints(touch_clock.report, raw, rows, meta)
    early = np.array([back[r["start"]:r["start"] + r["length"]].any(0) for r in meta["replays"]]).sum(1)
    print("  Replays with 0 / 1 / 2 players whose inputs were recorded before their car: "
          + " / ".join(str((early == k).sum()) for k in range(3)) + f". Their button labels move: {moved:.1%} of rows", flush=True)
    if after[3] - after[1] >= before[3] - before[1]:
        stop("the repair did not make the cars' movement more even.")


def build_shard(pool, base, data, i, folder, code, leads):
    """One shard: V4's and V2's labels from later rows for the stored rows, and the repaired rows.

    A repaired car is about 7 ticks younger than a stored one. Its labels come from one row later still,
    so that the bot learns to act equally far ahead of the car it sees.
    """
    from bc_loader import load_action_table
    from loader import _manifest, _publish
    from timing_repair import fix_replays, label_rows

    raw, meta, events = read_shard(data, i)
    ids = read_labels(data, "v4", i, len(raw))
    done = list(pool.map(fix_replays, replay_jobs(raw, ids, meta, events)))
    rows, mechanics, back = (np.concatenate(x) for x in zip(*done))
    del done
    blocks = _manifest(base.path)["blocks"]
    targets = [np.load(base.targets_path / f"{b['id']:05d}.targets.npy") for b in blocks]
    targets, moved = move_labels(targets, back)
    if i == 0:
        describe(raw, rows, back, mechanics, meta, events, moved)
    stored, _ = move_labels(targets, np.full_like(back, -leads["v4"]))
    write_labels(folder / f"shard_{i:05d}.v4-labels", base, stored, base.targets_path, leads["v4"])
    targets, _ = move_labels(targets, np.full_like(back, -leads["v4"] - 1))

    # V2's button labels were made from the same early flags as V4's.
    ids, table = read_labels(data, "v2", i, len(raw)), load_action_table()
    for r in meta["replays"]:
        s = slice(r["start"], r["start"] + r["length"])
        for k in range(2):
            back[s, k] = label_rows(ids[s, k], table, int(back[s, k].max()))
    stored, _ = move_labels([np.load(base.path / f"{b['id']:05d}.targets.npy") for b in blocks], back)
    stored, _ = move_labels(stored, np.full_like(back, -leads["v2"]))
    write_labels(folder / f"shard_{i:05d}.v2-labels", base, stored, base.targets_path, leads["v2"])

    scratch = folder / f"shard_{i:05d}.partial-{uuid.uuid4().hex}"
    scratch.mkdir(parents=True)
    try:
        seen = mechanics.copy()
        seen[:, [12, 25]] = -1  # as build_bc_loader does, so nothing but timing changes
        names = [f"{b['id']:05d}" for b in blocks]
        written = [pool.submit(write_observations, (scratch / f"{name}.obs.npy", rows[t["row"]], seen[t["row"]],
                                                    t["perspective"])) for name, t in zip(names, targets)]
        listed = []
        for name, t, b, size in zip(names, targets, blocks, written):
            np.save(scratch / f"{name}.targets.npy", t, allow_pickle=False)
            listed.append({"id": b["id"], "rows": b["rows"], "obs_bytes": size.result(),
                           "targets_bytes": (scratch / f"{name}.targets.npy").stat().st_size})
        m = {**_manifest(base.path), "blocks": listed, "targets": "v4", "label_lead": leads["v4"] + 1, "timing_repair_sha256": code}
        (scratch / "manifest.json").write_text(json.dumps(m, indent=2))
        _manifest(scratch)
        _publish(scratch, folder / f"shard_{i:05d}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def best_plays(shards, folder, device):
    """The rows after which the player's position improved most, 1 in PASSES of all rows."""
    from pick_plays import Value, choose, gains, score, write

    if not all((folder / s.path.name).exists() for s in shards):
        judge, values, gain = Value.load().to(device), [], []
        for s in shards:
            value, row, view = score(s, judge, device)
            values.append(value)
            gain.append(gains(value, row, view))
        masks = choose(values, gain, 1 / PASSES)["best"]
        print(f"Kept {sum(m.sum() for m in masks):,} of {sum(map(len, masks)):,} rows", flush=True)
    else:
        masks = [None] * len(shards)
    return [write(s, m, folder / s.path.name, {"share": 1 / PASSES, "rows": str(s.path), "labels": str(s.targets_path)})
            for s, m in zip(shards, masks)]


def a_row_earlier(picked, shard, lead):
    """The picked rows of a shard, with the label each row before them has in that shard."""
    from loader import _manifest

    folder = picked.path.with_name(picked.path.name + ".on-time")
    if not (folder / "manifest.json").exists():
        targets = [np.load(shard.targets_path / f"{b['id']:05d}.targets.npy") for b in _manifest(shard.path)["blocks"]]
        moved, _ = move_labels(targets, np.ones((max(t["row"].max() for t in targets) + 1, 2), np.int8))
        y = np.concatenate(moved)
        key = y["row"] * 2 + y["perspective"]
        order, new = key.argsort(), []
        for b in _manifest(picked.path)["blocks"]:
            t = np.load(picked.path / f"{b['id']:05d}.targets.npy")
            new.append(y[order[np.searchsorted(key, t["row"] * 2 + t["perspective"], sorter=order)]])
        write_labels(folder, picked, new, shard.targets_path, lead - 1)
    return with_labels(picked, folder)


def hide_spin(model, only_in_the_air=False):
    """The model gets zeros for its own turn rates, in training and in play."""
    from calm import CONTACT

    def hide(_, inputs):
        own = inputs[0].clone()
        own[..., SPIN] *= only_in_the_air and own[..., [CONTACT]] > .5
        return own, *inputs[1:]
    model.register_forward_pre_hook(hide)
    return model


def open_bot(name, path, device):
    import compare_bots
    bot = compare_bots.Bot(path, device, last=name.endswith(LAST))
    if name.startswith("no spin"):
        hide_spin(bot.model)
    mix, decision = "mix" in name, name.startswith("decision")  # same_training.py, decision_transformer.py
    if mix and "air" not in name:
        hide_spin(bot.model, only_in_the_air=True)
    bot.told = "plan" in name or mix or decision  # also more_shards.py: it sees rows as every_play.tell makes them
    bot.plans = ["plans" in name or plan in name or decision for plan in ("boost plan", "touch plan")]
    bot.good = .75 if "all plays" in name or decision else 0  # it learned from good and bad plays, and always plays the good kind
    bot.yaw = mix and "wheels" in name
    bot.air = not bot.tanks
    if bot.tanks:  # all_improvements.py: it is told of full tanks only, and never sees how fast it turns
        from errand import ErrandNet
        net = ErrandNet()
        net.load_state_dict(bot.tanks)
        bot.told, bot.plans, bot.tanks = True, [True, False], net.eval()
    return bot


def plain(name):
    """A bot's name without the way it plays."""
    how = next((h for h in WAYS if name.endswith(h)), "")
    return name.removesuffix(how).removesuffix(LAST)


def picking(bot, how, seed, wait, drive=True):
    """The same network, picking its moves in another way. One per match, because calm keeps memory per game.

    wait: no jumps on the way to a kick-off ball, and full throttle. People flip there to gain speed.
    Their copies learn the jump but often not the flip, and then float. Kept on the ground they look
    like someone who fakes the kick-off, and after long training they brake as those do.
    drive: False leaves the throttle to the bot, as in job 007.
    """
    import torch
    import errand
    import touch
    from bc_loader import PAD_XY
    from calm import CONTACT, HAS_FLIP, JUMPING, Calm, carrying, restarted, running_up
    from compare_bots import DIMS
    from every_play import tell
    from kick_offs import KickOffs
    from model.mirror import BothViews, Mirror
    from tanks import Tanks

    class Player:
        pick, rng, kick_off = Calm(bot.table, seed=seed), np.random.default_rng(seed), KickOffs(seed)
        if bot.told:
            plans = Tanks(bot.tanks, seed, bot.device) if bot.tanks else errand.Errands(device=bot.device), touch.Touches(device=bot.device)
        not_yet = pick.jumps | (drive & (bot.table[:, 0] < .99))
        look = bot.model.for_a_match() if hasattr(bot.model, "for_a_match") else bot.model  # one memory per match
        if how == BOTH:
            look = BothViews(look, Mirror(bot.table, PAD_XY, bot.device))

        @torch.inference_mode()
        def act(self, obs):
            seen, new = obs, restarted(obs)
            if bot.told:
                tank, span = (plan(obs, new) if told else np.full(len(obs), -1) for told, plan in zip(bot.plans, self.plans))
                seen = tell(obs, tank, span, bot.good, bot.yaw, bot.air)
            logits = self.look(*torch.from_numpy(seen).to(bot.device).split(DIMS, -1)).float()
            if wait:  # before the softmax: a bot that is quite sure of a jump would have no odds left for anything else
                logits = logits.masked_fill(torch.from_numpy(np.outer(running_up(obs), self.not_yet)).to(logits.device), -torch.inf)
            odds = logits.softmax(-1).cpu().numpy()
            if how in ALONE:
                return bot.table[(ALONE[how] * np.log(odds + 1e-12) + self.rng.gumbel(size=odds.shape)).argmax(1)]
            own = odds if how in (LIVELY, FLICKS) else None
            carry = carrying(obs) if how == FLICKS else None
            if how in POWER:
                odds = odds ** POWER[how]
                odds /= odds.sum(1, keepdims=True)
            controls = self.pick(odds, obs[:, CONTACT] > .5, obs[:, HAS_FLIP] > .5, obs[:, JUMPING] > .5, new, own, carry)
            return self.kick_off(controls, obs) if how in (KICKS, LIVELY, FLICKS) else controls
    return Player()


_bots = {}


def player(name, files, device, seed, drive=True):
    """A bot as it plays in a match, from a name such as "no spin calm"."""
    if name == REAL:
        from real_nexto import RealNexto
        return RealNexto(files[name])
    how = next((h for h in WAYS if name.endswith(h)), "")
    bot = name.removesuffix(how)
    if bot not in _bots:
        _bots[bot] = open_bot(bot, files[bot.removesuffix(LAST)], device)
    wait = how not in (EARLY, COOL, COLDER, BOTH) and not bot.startswith("Nexto bot")
    return picking(_bots[bot], how, seed, wait, drive) if how else _bots[bot]


def play_part(job):
    """Worker: some games of one match."""
    import torch
    import compare_bots
    import style

    torch.set_num_threads(1)
    names, files, device, games, seed, steps = job
    players, watch = [player(name, files, device, 2 * seed + k) for k, name in enumerate(names)], style.Watch()
    return *compare_bots.play(*players, games, seed, steps, watch), watch.sums


def play_all(matches, files, device, games, steps, workers, keep=None):
    """All matches, with the games of each split over several processes. Returns a line for each.

    keep: called after every match with the two bots, the line, the second bot's mean goal difference and how both play (style.numbers).
    """
    import compare_bots
    import style

    left, summary = list(matches), []
    for at_once in (min(8, workers), 3, 1):
        parts = max(1, min(games // PART, 2 * at_once))  # fewer games if they have to be played in turn
        pool = ProcessPoolExecutor(at_once, multiprocessing.get_context("spawn"))
        try:
            jobs = {pair: [pool.submit(play_part, (pair, files, device, games // parts, seed, steps))
                           for seed in range(parts)] for pair in left}
            for a, b in list(left):
                start = time.monotonic()
                goals, stats, sums = zip(*(job.result() for job in jobs[a, b]))
                goals, stats, plays = np.concatenate(goals), [game for part in stats for game in part], style.numbers(*map(sum, zip(*sums)))
                compare_bots.report([a, b], goals, stats)
                print("\n" + style.table({a: plays[0], b: plays[1]}))
                d, quick = goals[:, 1] - goals[:, 0], np.mean([y.t["kickoff_goals"] - x.t["kickoff_goals"] for x, y in stats])
                summary.append(f"{b:16s} v {a:16s} won {(d > 0).sum():3d}, drew {(d == 0).sum():3d}, lost {(d < 0).sum():3d}, "
                               f"goals per game {d.mean():+.2f} (SE {d.std(ddof=1) / len(d) ** .5:.2f}), "
                               f"{quick:+.2f} of it within 6 s of a kick-off, unlike people {style.unlike(plays[1]):.2f} v {style.unlike(plays[0]):.2f}")
                if keep:
                    keep((a, b), summary[-1], d.mean(), plays)
                left.remove((a, b))
                print(f"  ({minutes(start)})", flush=True)
            return summary
        except Exception:  # most likely out of memory
            if at_once == 1:
                raise
            traceback.print_exc()
            print("Trying the matches that are left again, with fewer at once.", flush=True)
        finally:
            pool.shutdown(cancel_futures=True)


class Book:
    """The matches of a job, in a file. A job that was stopped goes on without playing them again."""

    def __init__(self, path, files, device, steps, workers):
        self.path, self.files, self.device, self.steps, self.workers = path, files, device, steps, workers
        self.played = json.loads(path.read_text()) if path.exists() else {}

    def key(self, pair, games):
        return " | ".join([*(self.files[plain(bot)].name + bot.removeprefix(plain(bot)) for bot in pair), str(games), str(self.steps)])

    def play(self, matches, games):
        """For each match its line for the summary, the second bot's mean goal difference, and how both play."""
        import torch

        def keep(pair, line, goals, plays):
            self.played[self.key(pair, games)] = {"line": line, "goals": float(goals), "plays": plays.tolist()}
            self.path.write_text(json.dumps(self.played, indent=1))

        new = [pair for pair in matches if self.key(pair, games) not in self.played]
        if new:
            stage("Matches")
            torch.cuda.empty_cache()  # the processes that play need the room
            play_all(new, self.files, self.device, games, self.steps, self.workers, keep)
        return [self.played[self.key(pair, games)] for pair in matches]

    def menu(self, matches, games):
        """What watch.py needs to open with these matches, the second bot of each in blue, and to show how they ended if they were played."""
        out = []
        for orange, blue in matches:
            line = self.played.get(self.key((orange, blue), games), {"line": ""})["line"]
            out += ["--first", blue, str(self.files[plain(blue)]), orange, str(self.files[plain(orange)]),
                    " ".join(line[line.find("won "):line.find(", goals")].split())]
        return out


def steering_habit(bot, obs):
    """Change in steering, 1 being full lock, when only the bot's own turn rate rises by 1 rad/s.

    With small bots, copies of people turn further into the turn they are in (+0.3) and copies
    of Nexto steer against it (-0.1).
    """
    import torch
    from compare_bots import DIMS
    steer = []
    for change in (.5, -.5):
        x = obs.copy()
        x[:, SPIN.stop - 1] += change / 5.5  # the unit of the observation
        with torch.inference_mode():
            odds = torch.cat([bot.model(*part.to(bot.device).split(DIMS, -1)).float().softmax(-1).cpu()
                              for part in torch.from_numpy(x).split(4096)])
        steer.append((odds.numpy() @ bot.table[:, 1]).mean())
    return steer[0] - steer[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=SHARDS)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--matches", nargs="*", default=[""], help="Play only matches with one of these in a bot's name")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    import score_idm_labels
    import timing_repair
    from bc_loader import load_action_table
    from check_orientation import check_prepared
    from loader import OBS_DIM, TARGET_DTYPE, open_prepared
    from main import Model
    from model.train import Optimise
    from retrain_v4 import find_data, smoke_test
    from v4_targets import _load_ready, file_sha

    stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        stop("PyTorch cannot see the GPU.")
    print("GPU:", torch.cuda.get_device_name() if args.device == "cuda" else "none (test run)",
          "| PyTorch", torch.__version__, "|", args.workers, "CPU workers")
    data = find_data()
    home, indices = data.parent, range(args.shards)
    try:
        bases = [_load_ready(open_prepared("gc", i, data)) for i in indices]
    except FileNotFoundError as e:
        stop(f"the prepared shards of job 003 are missing: {e}")
    today = home / "checkpoint_v4_orientfix_1.pt"
    exact = next((r / "checkpoints/nexto_exact/epoch_001.pt" for r in (Path.cwd(), home)
                  if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file()), None)
    if exact is None or not today.is_file():
        stop("a checkpoint to compare with is missing (checkpoint_v4_orientfix_1.pt or nexto_exact/epoch_001.pt).")

    raw, meta, _ = read_shard(data, 0)
    leads = {}
    for version in ("v4", "v2"):
        clock, match = steering_clock(raw, read_labels(data, version, 0, len(raw)), meta, load_action_table())
        leads[version] = rows_ahead(clock, match)
        print(f"{version.upper()}'s steering labels run {clock:+.1f} ticks ahead of the car (0 is on time; match {match:.2f}, unclear "
              f"below 0.6), so a row gets the label from {leads[version]} row{'s' if leads[version] > 1 else ''} later.", flush=True)
    del raw

    code, lead = file_sha(timing_repair.__file__), f"lead{leads['v4']}{leads['v2']}"
    folder = data / "processed" / f"cleaned-{code[:8]}-{lead}" / "gc"
    missing = [i for i in indices if not (folder / f"shard_{i:05d}").exists()]
    row = 2 * OBS_DIM + TARGET_DTYPE.itemsize
    need = sum(bases[i].rows for i in missing) * (row + 2 * TARGET_DTYPE.itemsize + row / PASSES) + 4e9
    free = shutil.disk_usage(data).free
    print(f"Training rows: {sum(b.rows for b in bases):,}. Free disk space: {free / 1e9:.0f} GB. This needs up to {need / 1e9:.0f} GB.")
    if free < need + 5e9:
        stop("not enough free disk space.")

    print("Blank rows in the Nexto bot's training data:")
    only_prints(blank_rows)

    stage("The V2 and V4 labels against the cars' own motion, first shard")
    sys.argv[1:] = []  # its own options
    only_prints(score_idm_labels.main)

    stage(f"Repairing the timing ({len(missing)} of {args.shards} shards to do)")
    start = time.monotonic()
    for leftover in folder.glob("*.partial-*"):  # only one job runs at a time
        shutil.rmtree(leftover, ignore_errors=True)
    if missing:
        # Windows always starts workers this way, so the tests should too.
        with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
            for k, i in enumerate(missing, 1):
                build_shard(pool, bases[i], data, i, folder, code, leads)
                left = (time.monotonic() - start) / k * (len(missing) - k) / 60
                print(f"  Shard {i:05d} done | {k}/{len(missing)} | {minutes(start)}, about {left:.0f} left", flush=True)
    shards = [open_cleaned(folder, i) for i in indices]
    if not check_prepared(sorted(shards[0].path.glob("*.obs.npy"))):
        stop("the repaired data did not pass the orientation check.")

    stage(f"Picking the best plays, 1 in {PASSES}")
    start = time.monotonic()
    shifted, v2 = ([with_labels(b, folder / f"shard_{i:05d}.{version}-labels") for i, b in zip(indices, bases)] for version in leads)
    best = best_plays(v2, folder.parent.with_name(f"best-plays-v2-{lead}") / "gc", args.device)
    on_time = [a_row_earlier(picked, shard, leads["v2"]) for picked, shard in zip(best, v2)]
    print(f"Took {minutes(start)}", flush=True)

    training = {"shifted": shifted, "cleaned": shards, "V2 labels": v2, "best plays": best, "no spin": best, "no spin on time": on_time,
                LONG: on_time}
    epochs = {name: PASSES if rows in (best, on_time) else 1 for name, rows in training.items()}
    epochs[LONG] *= LONGER
    bots = {"today's V4": today, "Nexto bot": exact, **{
        name: home / f"checkpoint_v4_{name.replace(' ', '-')}_{code[:4]}-{lead}-mean_{epochs[name]}.pt" for name in training}}
    if not all(bots[name].exists() for name in training):
        stage("Short training test")
        for name, rows in training.items():
            if name != "no spin":  # it reads the same as the best plays
                smoke_test(rows[0], args.device, AVERAGE, mirror=name == LONG)

    obs = np.concatenate([np.load(f, mmap_mode="r")[::4] for f in sorted(shards[0].path.glob("*.obs.npy"))[:8]]).astype(np.float32)
    obs = obs[(obs[:, 16] > .5) & (obs[:, 2] < .02) & (abs(obs[:, 14]) > .99)][:20000]  # wheels on the flat floor
    summary = []
    for names in ([name for name in training if name != LONG], [LONG]):  # most results don't wait for the longest training
        for name in names:
            if bots[name].exists():
                continue
            n = epochs[name]
            for epoch in range(1, n):  # left by a run that was stopped halfway
                bots[name].with_name(bots[name].name.replace(f"_{n}.pt", f"_{epoch}.pt")).unlink(missing_ok=True)
            stage(f"Training: {name}, {n} pass{'es' if n > 1 else ''}")
            torch.manual_seed(67)  # same first weights and batches as today's V4
            model, start = Model(), time.monotonic()
            if name.startswith("no spin"):
                hide_spin(model)
            Optimise(epochs=n, minibatch_size=2048, shards=training[name], model=model, device=args.device, log_every=500,
                     checkpoint_prefix=str(bots[name]).removesuffix(f"_{n}.pt"), label_version="v4", average=AVERAGE, mirror=name == LONG)
            del model
            print(f"Took {minutes(start)}. Saved next to the data folder.", flush=True)

        stage("Matches")
        print(f"Change in steering when only the bot's own turn rate rises by 1 rad/s, on {len(obs):,} floor rows:")
        print("\n".join(f"  {name:21s} {steering_habit(open_bot(name, path, args.device), obs):+.2f}"
                        for name, path in bots.items() if (name == LONG) == (LONG in names)), flush=True)
        torch.cuda.empty_cache()  # the processes that play need the room
        matches = [m for m in MATCHES if any(word in name for word in args.matches for name in m)
                   and any(name.startswith(LONG) for name in m) == (LONG in names)]
        summary += play_all(matches, bots, args.device, args.games, args.steps or compare_bots.STEPS, args.workers)
        stage("Summary")
        print("\n".join(summary), flush=True)


if __name__ == "__main__":
    main()
