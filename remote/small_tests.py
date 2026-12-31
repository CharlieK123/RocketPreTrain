"""A list of short tests with small bots: what helps PPO? Each result is printed as soon as it is there.

A small bot (0.5M weights) learns in minutes what the big one needs a night for, so ideas can be compared several times over before
one of them is worth a long training. On this list:

  1. What a bot learns in BC beside people's moves, for the same time of training, before PPO starts
       normal     only the moves
       latents    also to predict what it will think 4, 8 or 15 decisions later (model/foresee.py, after La-JEPA)
       goals      also who scores within 3.5, 7 and 11 seconds, if anyone
       picture    latents, and which of 256 kinds of situation it will be in 3, 6 and 10 seconds, or a goal (foresee_kinds.py)
     Then all of them get the same normal PPO: matches against themselves in the simulator, only goals count.
     Normal and latents go on up to 50M decisions, without anything that holds them near their start: does the difference stay?
  2. normal and latents again with a network of about seven times the weights, because what helps a small one may not help a big one
  3. How much of who scores next the critic of the best bot (24M weights) can tell, with the bot's own network or a small one beside it.
     Minutes only, and the best bot stays as it is
  4. A warm-up of a finished bot in its own matches before PPO, with its moves held where they are. It counts as time
       critic     the whole network learns who scores next. For bots of both kinds, normal and latents
       both       that, and latents. For normal ones

The rows are every play of two shards, prepared here and kept in data/processed/small-tests. The prepared shards of the big run don't do,
because they only hold the best plays, and what comes after a play is often missing. Before the first training it measures how long
everything takes and gives all kinds the same time. Then it tries out a quicker way to look at a row (quick.py), which the later parts use where
it saves time on this computer. Several parts run at once, as many as the memory of the graphics card and the computer allows.

It can be closed at any time. Every finished part is kept, and a double-click goes on with the next. It ends by itself.

--dit: only what tells whether a diffusion transformer is the better predictor of the future. Its parts are the same as on the long list where
both have them, so nothing is trained twice, whichever list comes first.
       dit        latents 0.3, 1, 3, 6 and 10 seconds ahead. That far ahead much can happen, and a diffusion transformer can make any of it out of noise
       plain      the same transformer without noise, just as far ahead, which has one answer for what comes. So it tells what the diffusion is good for
     Both kinds, latents (up to one second ahead) and normal, in both sizes, for the same time of training, then the same PPO. Every bot plays all bots of the other kind.
"""
import argparse
import json
import math
import multiprocessing
import os
import shutil
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np

BEST = "checkpoint_v4_all-improvements-with-Nexto-plain-own-FFNs_all-mean_20.pt"
TIMES, FAR = (4, 8, 15), (4, 15, 45, 90, 150)  # decisions ahead, 15 a second
KINDS = {"normal": {}, "latents": {"foresee": "latents"}, "goals": {"far": 1}, "picture": {"foresee": "latents", "far": 256},
         "dit": {"foresee": "dit", "told": False, "times": FAR}, "plain": {"foresee": "dit-plain", "told": False, "times": FAR}}
BESIDE = {"goals": {"far": 1., "anywhere": .5}, "picture": {"far": .3}}  # how much that counts next to the moves
WORDS = {"normal": "normal BC", "latents": "BC with La-JEPA", "goals": "BC with who scores next", "picture": "BC with high-level La-JEPA",
         "dit": "BC with diffusion La-JEPA (DiT)", "plain": "BC with the same DiT without diffusion"}
WAYS = {"ppo": (False, False), "critic": (True, False), "both": (True, True)}  # prepared, and with latents
SMALL, BIGGER = "64x2", "128x4"
DITS = "dit", "plain"  # the kinds of --dit, each measured by a tick of its own
RATE = 5e-3
PPO = dict(lr=2e-4, target=.01, tether=.03, epochs=2, entropy=.003, gamma=.995)
FROZEN, STILL, PREPARE = 5, 4, 8  # rounds that only teach the critic's head before PPO, the same before preparing, and rounds of preparing
NEVER = 10 ** 9
ALONE = "clock", "tick", "look", "quick"  # parts that nothing else may run beside, because they measure times or need much memory
ROOM = 8e9  # bytes of the disk that have to be free
MEMORY = {"rows": 2.5e9, "kinds": 2.5e9, "clock": 2.5e9, "tick": 2.5e9, "copy": 2.5e9, "look": 2.5e9, "quick": 2.5e9, "kicks": 1.5e9, "ppo": 1.5e9, "match": 1.5e9}  # bytes of the computer's that a part needs, about
COMPILER = .25e9  # more with the quicker look at a row
SETTLED = 30  # seconds after which a part has taken its memory
SECONDS = {"rows": 60, "kicks": 30, "clock": 120, "tick": 60, "look": 180, "kinds": 60, "quick": 300}  # a guess, for the time that is left


def stop(text):
    sys.exit(f"STOPPED: {text}")


def stage(text):
    print(f"\n=== {text}", flush=True)


# What each part does. All get the settings and the words of their name, and return a line to print and what later parts need to know.

def rows(args, number):
    """Every play of one shard, in time order: most games to learn from, one in 25 to check the bots on."""
    import torch
    import bc_loader as L
    from fast_rows import Tools, best_plays
    from foresee_kinds import goals
    from pick_plays import Value
    from prepare_shards import files_of
    from every_play import unfold

    states, _, labels, _ = files_of(args.data, int(number))
    meta = L.read_meta(states)
    raw = np.frombuffer(L.decompress(states), "<f2").reshape(meta["shape"])
    y = L.read_targets(labels, len(raw), source=states.name, replays=len(meta["replays"]))
    home = args.folder / "rows" / f"shard_{int(number):05d}"
    home.mkdir(parents=True, exist_ok=True)
    # On the disk, because the computer may have only 4 GB of memory free.
    room, judge = np.lib.format.open_memmap(home / "room.npy", "w+", np.float16, (2 * len(raw), 98)), Value.load().to(args.device)

    def value_of(count):
        with torch.inference_mode():
            return np.concatenate([judge(unfold(torch.from_numpy(x).to(args.device).float()).half().float()).cpu().numpy() for x in np.split(room[:count], range(65536, count, 65536))])

    kept, _ = best_plays(raw, meta["replays"], y, Tools(), room, value_of, every=True)
    del raw, y
    order, checks = kept.pop("order"), kept["game"] % 25 == 0
    enough = np.arange(len(checks)) < args.rows
    text = []
    for split, some in ("train", ~checks & enough), ("unseen", checks & enough):
        folder = home / split
        scratch = folder.with_name(split + ".partial")
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True)
        for name, values in kept.items():
            np.save(scratch / f"{name}.npy", values[some])
        mine = order[some]
        inputs = np.lib.format.open_memmap(scratch / "inputs.npy", "w+", np.float16, (len(mine), 98))
        for a in range(0, len(mine), 100_000):
            inputs[a:a + 100_000] = room[mine[a:a + 100_000]]
        del inputs
        goals(scratch)
        shutil.rmtree(folder, ignore_errors=True)
        scratch.replace(folder)
        game, player, row = (kept[name][some].astype(np.int64) for name in ("game", "player", "row"))
        key = (game * 2 + player) * (1 << 24) + row
        text.append(f"{some.sum():,} rows of {len(np.unique(game)):,} games {'to learn from' if split == 'train' else 'to check on'}, "
                    f"{float((key[15:] == key[:-15] + 15).mean()):.0%} have the row a second later, {float((key[150:] == key[:-150] + 150).mean()):.0%} the one 10 seconds later")
    del room
    (home / "room.npy").unlink()
    return f"every play of shard {number}: {', and '.join(text)}", {}


def kicks(args):
    import learned_kick_offs
    driven = learned_kick_offs.rows(args.kicks)
    np.savez(args.folder / "kicks.npz", inputs=driven["inputs"], move=driven["move"])
    return f"{len(driven['move']):,} rows of kick-offs that win the ball", {}


def teacher_of(seed):
    """Which latents bot sorts the situations for a picture bot. Never the one of the same training, whose view of the game it would start with."""
    return 2 if int(seed) < 2 else 0


def kinds(args, seed):
    """The situations of all games in 256 kinds, by what a latents bot thinks of them."""
    import foresee_ppo as P
    from foresee_kinds import sort
    start = time.perf_counter()
    sort(P.load(file_of(args, f"latents-{seed}-{SMALL}"))[0], sorted((args.folder / "rows").glob("shard_*[0-9]/train")), KINDS["picture"]["far"], args.device, f"far-{seed}")
    return f"all situations sorted into {KINDS['picture']['far']} kinds by the La-JEPA bot of training {int(seed) + 1}, {time.perf_counter() - start:.0f} seconds", {}


def games(args, split="train", far="goals"):
    from foresee_ppo import Games
    driven = np.load(args.folder / "kicks.npz")
    return Games(sorted((args.folder / "rows").glob(f"shard_*[0-9]/{split}")), args.device, {name: driven[name] for name in ("inputs", "move")}, far=far)


def new_bot(plays, kind, seed, size):
    import foresee_ppo as P
    width, blocks = map(int, size.split("x"))
    return P.new_agent(plays, seed, width=width, blocks=blocks, **{"foresee": "", "times": TIMES, **KINDS[kind]})


def teach(args, plays, kind, seed, size, steps, **more):
    import foresee_ppo as P
    return P.copy(new_bot(plays, kind, seed, size), plays, steps, RATE, args.batch, 1., seed, **BESIDE.get(kind, {}), **more)


def simulator(*args, **more):
    """As this list began with it: in the first decision of each kick-off the bots are told that their wheels are in the air (docs/handoff/RLGYM.md, 31 Dec 2026).
    It stays until the list is through, because parts of it can only be compared if all of them have it. PPO that starts anew has to begin without."""
    from many_matches import Matches
    return Matches(*args, lifted=True, **more)


def practice(args, bot, way, seed, **more):
    import foresee_ppo as P
    prepared, latents = WAYS[way]
    if latents:  # a new predictor on a bot that has none
        old, about = bot, {**bot.about, "foresee": "latents", "times": TIMES}
        import torch
        torch.manual_seed(seed)
        bot = P.Agent(**about)
        bot.load_state_dict({name: v for name, v in old.state_dict().items() if not name.startswith("ahead.")}, strict=False)
    how = dict(critic_first=STILL + PREPARE, prepare=PREPARE, phase=NEVER) if prepared else dict(critic_first=FROZEN)
    return P.Practice(bot, seed=seed, matches=args.matches, length=args.length, size=args.size, device=args.device, simulator=simulator,
                      weight=float(latents), warm=True, **{**PPO, **how, **more})


def pace(args, plays, kind, size):
    """Milliseconds of a step of BC."""
    import torch
    took, few = [], max(2, args.steps // 175)
    for steps in few, few, 4 * few:  # the first one only warms up
        start = time.perf_counter()
        teach(args, plays, kind, 0, size, steps, say=lambda line: None)
        if args.device == "cuda":
            torch.cuda.synchronize()
        took.append(time.perf_counter() - start)
    return 1000 * max(took[2] - took[1], 1e-4) / (3 * few)


def tick(args, kind, *sizes):
    """The same as clock for one kind that came later."""
    import torch
    plays, out = games(args, far=f"far-{teacher_of(0)}" if kind == "picture" else "goals"), {}
    for size in sizes:
        ms, normal = pace(args, plays, kind, size), pace(args, plays, "normal", size)
        out[size] = {"ms": {kind: ms}, "steps": {kind: max(1, round(args.steps * normal / ms))}}
    text = [f"{size} {v['ms'][kind]:.1f} ms a step, {v['steps'][kind]:,} steps" for size, v in out.items()]
    need = {"copy": torch.cuda.max_memory_reserved() + 5e8} if args.device == "cuda" else {}
    if "times" in KINDS[kind]:
        left = plays.left[plays.learn]
        text.append("of the rows to learn from " + ", ".join(f"{float((left >= t).float().mean()):.0%} go on for {t / 15:.1f} seconds" for t in KINDS[kind]["times"]) + ", and only those foresee that far")
    return f"{WORDS[kind]}, alone: {', '.join(text)}", {"sizes": out, "need": need}


def clock(args, *sizes):
    """How long a step of copying and a round of PPO take when nothing else runs, and so how many of them each kind gets."""
    import torch
    cuda = args.device == "cuda"
    free = torch.cuda.mem_get_info()[0] - 5e8 if cuda else 0
    plays, out, text = games(args), {}, []
    held = torch.cuda.memory_reserved() if cuda else 0
    for size in sizes:
        ms = {kind: pace(args, plays, kind, size) for kind in (("normal", "latents", "goals") if size == SMALL else ("normal", "latents"))}
        seconds = {}

        def rounds(way, count, **more):
            p, took = practice(args, bot, way, 0, **more), []
            for _ in range(count):
                before = sum(p.spent.values())
                p.learn()
                took.append(sum(p.spent.values()) - before)
            return p, took
        bot, _ = teach(args, plays, "normal", 0, size, 2, say=lambda line: None)
        p, took = rounds("ppo", 5, critic_first=2)
        seconds["frozen"], seconds["ppo"] = took[1], sum(took[2:]) / 3
        playing = p.spent["play"] / sum(p.spent.values())
        if size == SMALL:
            for way in "critic", "both":
                seconds[way] = min(rounds(way, 3, critic_first=3, prepare=2)[1][1:])
        steps = {kind: max(1, round(args.steps * ms["normal"] / v)) for kind, v in ms.items()}
        each = 2 * args.matches * args.length
        count = {"ppo": max(1, math.ceil(args.decisions / each))}
        for way in "critic", "both":
            if way in seconds:  # as many rounds fewer as its preparing took
                count[way] = max(1, round(count["ppo"] + (FROZEN * seconds["frozen"] - STILL * seconds["frozen"] - PREPARE * seconds[way]) / seconds["ppo"]))
        out[size] = dict(ms=ms, steps=steps, seconds=seconds, rounds=count, playing=playing, weights=sum(v.numel() for v in bot.net.parameters()))
        text.append(f"{size} ({out[size]['weights'] / 1e6:.1f}M weights): one BC training takes {args.steps * ms['normal'] / 60000:.1f} minutes ({', '.join(f'{kind} {v:.1f} ms a step, {steps[kind]:,} steps' for kind, v in ms.items())}). "
                    f"One PPO takes {count['ppo'] * seconds['ppo'] / 60:.1f} minutes for {count['ppo'] * each / 1e6:.1f}M decisions, {each / seconds['ppo']:,.0f} a second. {playing:.0%} of that time goes into the matches, "
                    f"which the simulator plays on the processor" + (f". The warm-up takes {PREPARE * seconds['critic']:.0f} seconds, with La-JEPA {PREPARE * seconds['both']:.0f}" if "critic" in seconds else ""))
    need = {}
    if cuda:
        most = torch.cuda.max_memory_reserved() + 5e8  # what the driver keeps for every program
        need = {"copy": most, "ppo": most - held, "match": most - held}
        text.append(f"A BC training needs {most / 1e9:.1f} GB of the graphics card's memory and PPO {need['ppo'] / 1e9:.1f}. {free / 1e9:.1f} GB are there for them, so up to "
                    f"{max(1, min(args.beside, int(free / most)))} BC trainings or {max(1, min(args.beside, int(free / need['ppo'])))} times PPO at once")
    return "Alone on this computer:\n    " + "\n    ".join(text), {"sizes": out, "need": need, "free": free}


def quick(args):
    """Whether the compiled look at a row (quick.py) learns the same on this computer, what share of the time it saves and how long it takes until it's ready. `quicker` decides by that.

    It changes how long the later parts take and not what they do: how many steps and rounds everyone gets was settled by clock and tick, which never use it."""
    import faster
    import quick as Q
    if args.device != "cuda":
        return "the quicker look at a row is only for graphics cards", {"use": False}
    if missing := faster.bring_triton():
        return f"the quicker look at a row isn't used: {missing}", {"use": False}
    plays, few = games(args), max(2, args.steps // 175)

    def measure():
        start, out, loss = time.perf_counter(), {}, []
        for kind in "normal", "latents":
            out[f"BC {kind}"] = pace(args, plays, kind, SMALL)
            bot, log = teach(args, plays, kind, 0, SMALL, few, say=lambda line: None)
            loss.append(log[-1]["moves"])
        p, took = practice(args, bot, "ppo", 0, critic_first=2), []
        for _ in range(5):
            before = dict(p.spent)
            p.learn()
            took.append([1000 * (p.spent[what] - before[what]) for what in ("play", "learn")])
        play, learn = np.mean(took[2:], 0).tolist()
        return {**out, "a round of PPO": play + learn, "its matches": play}, loss, time.perf_counter() - start

    before, loss, _ = measure()
    try:
        Q.everywhere()
        _, _, first = measure()
        after, new, second = measure()
    except Exception as e:  # the list goes on without it
        import traceback
        traceback.print_exc()
        return f"the quicker look at a row isn't used, it failed: {type(e).__name__}: {str(e)[:300]}", {"use": False}
    saves = {name: 1 - after[name] / before[name] for name in before}
    ready, same = max(0, first - second), all(abs(a - b) < .03 for a, b in zip(loss, new))
    return (f"the quicker look at a row: {', '.join(f'{name} {before[name]:.1f} ms before and {after[name]:.1f} with it' for name in before)}. It takes up to {ready:.0f} seconds until it's ready. "
            + ("The loss is the same, so all parts use it that save more than that" if same else "It isn't used, because the loss is ANOTHER ONE") + f" ({', '.join(f'{a:.3f} and {b:.3f}' for a, b in zip(loss, new))})"), {
        "use": same, "ready": ready, "saves": {"copy": min(saves["BC normal"], saves["BC latents"]), "ppo": saves["a round of PPO"], "match": saves["its matches"]}}


def file_of(args, name):
    return args.folder / "bots" / f"{name}.pt"


def known(args, name):
    return json.loads(note(args, name).read_text())


def measured(args):
    found = [known(args, name) for name in args.parts if name.startswith(("clock", "tick")) and note(args, name).exists()]
    if not found:
        return {"sizes": {}, "need": {}, "free": 0}
    for later in found[1:]:
        for size, more in later["sizes"].items():
            for name, values in more.items():
                found[0]["sizes"][size][name].update(values)
        for what, most in later.get("need", {}).items():
            found[0]["need"][what] = max(most, found[0]["need"].get(what, 0))
    return found[0]


def copy(args, kind, seed, size):
    import foresee_ppo as P
    steps, start = measured(args)["sizes"][size]["steps"][kind], time.perf_counter()
    bot, log = teach(args, games(args, far=f"far-{teacher_of(seed)}" if kind == "picture" else "goals"), kind, int(seed), size, steps, unseen=games(args, "unseen"), say=lambda line: print(line, flush=True))
    P.save(bot, file_of(args, f"{kind}-{seed}-{size}"), log=log)
    return f"{WORDS[kind]}, training {int(seed) + 1}, {size}: {steps:,} steps, loss on unseen games {log[-1]['unseen']:.4f}, {(time.perf_counter() - start) / 60:.1f} minutes", {"log": log}


def onward(args):
    """After how many decisions the bots that go on are saved, by name. Fewer if this computer would need more than --longest minutes for one."""
    speed = 2 * args.matches * args.length / measured(args)["sizes"][SMALL]["seconds"]["ppo"]
    share = min(1, args.longest * 60 * speed / (args.onward[-1] * 1e6))
    return {f"{mark:g}M": mark * 1e6 * share for mark in args.onward}


def ppo(args, name, way):
    import torch
    import foresee_ppo as P
    kind, seed, size = name.split("-")
    marks, log = onward(args), []
    if way in marks:
        ways = ["ppo", *marks]
        k = ways.index(way)
        before = file_of(args, f"{name}+{ways[k - 1]}")
        p = practice(args, P.load(before)[0], "ppo", 1000 * k + 10 + int(seed), tether=0.)
        p.go_on(torch.load(before.with_suffix(".state"), map_location="cpu", weights_only=True))
    else:
        p = practice(args, P.load(file_of(args, name))[0], way, 10 + int(seed))
        rounds = p.critic_first + measured(args)["sizes"][size]["rounds"][way]
    while p.done < marks[way] if way in marks else p.round < rounds:
        log.append(p.learn())
        print(json.dumps(log[-1]), flush=True)
    file = file_of(args, f"{name}+{way}")
    P.save(p.agent, file, log=log)
    torch.save(p.state(start=False), file.with_suffix(".state"))
    warm = f"warm-up ({'critic and La-JEPA' if WAYS[way][1] else 'critic'}), then " if way in WAYS and WAYS[way][0] else ""
    text = f"{warm}PPO after {WORDS[kind]}, training {int(seed) + 1}, {size}: {p.done / 1e6:.3g}M decisions, {sum(p.spent.values()) / 60:.1f} minutes"
    if log:
        text += f", critic explains {log[-1]['foresight']:.0%}"
    if way not in marks:
        text += f" (after its first {p.critic_first} rounds {log[p.critic_first - 1]['foresight']:.0%}), KL from the start {log[-1]['away']:.2f}"
    return text, {"log": log}


def match(args, a, b, count):
    import foresee_ppo as P
    bots = [P.load(file_of(args, name), args.device)[0].eval() for name in (a, b)]
    start, seed = time.perf_counter(), 100 + sum(map(ord, a + b))
    r = P.result(P.duel(*bots, int(count), seed=seed, device=args.device, steps=args.play, simulator=simulator))
    first, second = (int(name.split("-")[1]) + 1 for name in (a, b))
    return f"{against(args, a, b)}, training {first}{f' against {second}' if first != second else ''}: {r['won']}-{r['drew']}-{r['lost']}, {r['ahead']:+.2f} goals a game (standard error {r['error']:.2f}), {time.perf_counter() - start:.0f} seconds", r


def look(args, name):
    """The critic of the best bot learns while the moves stay as they are, then three rounds of PPO show what a round costs."""
    import foresee_ppo as P
    from ppo_test import SETTINGS, first_bot, new_agent
    about, weights, tanks, _ = first_bot(args.best)
    out, text = {}, []
    for kind in "its own network", "a small one beside it":
        agent = new_agent(about, weights, "", 0)
        if kind != "its own network":
            agent.look(P.load(file_of(args, name))[0])
        p, took = P.Practice(agent, seed=1, matches=args.matches, length=args.length, device=args.device, simulator=simulator, tanks=tanks, warm=True, weight=0.,
                             **{**SETTINGS, "critic_first": args.look, "size": args.size}), []
        for _ in range(args.look + 3):
            before = sum(p.spent.values())
            print(json.dumps(log := p.learn()), flush=True)
            took.append((log["foresight"], sum(p.spent.values()) - before))
        told, seconds = zip(*took)
        out[kind] = {"foresight": told, "seconds": seconds}
        thirds = [np.mean(part) for part in np.array_split(told[1:args.look], 3)]
        text.append(f"with {kind} {', '.join(f'{v:.0%}' for v in thirds)} (a round of PPO takes {np.mean(seconds[-2:]):.1f} seconds)")
        del agent, p
    return f"how much of who scores next the best bot's critic explains, early, in the middle and late in its first {args.look} rounds: {'; '.join(text)}", out


def against(args, a, b):
    """Two bots in words, such as normal-0-64x2+critic and normal-0-64x2+ppo."""
    def words(name):
        bot, _, way = name.partition("+")
        when = f"after {marks[way] / 1e6:.3g}M decisions of PPO" if way in marks else "after PPO" if way else "before PPO"
        return WORDS[bot.split("-")[0]] + {"critic": " + warm-up (critic)", "both": " + warm-up (critic and La-JEPA)"}.get(way, ""), when
    marks, size = onward(args), a.partition("+")[0].split("-")[2]
    (a, when), (b, then) = words(a), words(b)
    return f"{a} against {b}, {when}, {size}" if when == then else f"{a} {when} against the same bot for all, {b} {then}, {size}"


DO = dict(quick=quick, rows=rows, kicks=kicks, clock=clock, copy=copy, ppo=ppo, match=match, look=look, tick=tick, kinds=kinds)


# The list.

def plan(args):
    """The parts by name, in the order in which they're wanted: what each needs first."""
    parts = {f"rows {i}": [f"rows {before}"] if before is not None else [] for before, i in zip([None, *args.shards], args.shards)}  # one after the other
    parts["kicks"] = []
    ready = f"clock {SMALL} {BIGGER}"
    parts[ready] = list(parts)
    parts["quick"] = [ready]

    marks, half = [f"{mark:g}M" for mark in args.onward], max(2, args.games // 2)

    def bot(name):
        """The parts that make this bot, and the last of them."""
        start, _, way = name.partition("+")
        last, needs = f"copy {start.replace('-', ' ')}", [ready]
        if start.startswith("picture"):
            view = f"kinds {teacher_of(start.split('-')[1])}"
            parts.setdefault(view, [bot(f"latents-{view[6:]}-{SMALL}")])
            first = f"kinds {teacher_of(0)}"
            parts.setdefault(first, [bot(f"latents-{first[6:]}-{SMALL}")])
            parts.setdefault(f"tick picture {SMALL} {BIGGER}", [first])
            needs = [f"tick picture {SMALL} {BIGGER}", view]
        if start.startswith(DITS):
            needs = [f"tick {start.split('-')[0]} {SMALL} {BIGGER}"]
        parts.setdefault(last, needs)
        for way in ["ppo", *marks[:marks.index(way) + 1]] if way in marks else [way] if way else []:
            parts.setdefault(f"ppo {start} {way}", [last])
            last = f"ppo {start} {way}"
        return last

    def match(a, b, count):
        parts[f"match {a} {b} {count}"] = [bot(a), bot(b)]

    if args.dit:
        parts |= {f"tick {kind} {SMALL} {BIGGER}": [ready] for kind in DITS}
        for size in SMALL, BIGGER:
            for new in range(args.trainings):
                for other in "plain", "latents", "normal":
                    for a, b in [(new, old) for old in range(new + 1)] + [(old, new) for old in range(new)]:
                        match(f"dit-{a}-{size}+ppo", f"{other}-{b}-{size}+ppo", args.games)
        return parts

    def go_on(seed):
        for k, mark in enumerate(marks):
            match(f"latents-{seed}-{SMALL}+{mark}", f"normal-{seed}-{SMALL}+{mark}", args.games)
            for kind in ("latents", "normal") if k % 2 else ():
                match(f"{kind}-{seed}-{SMALL}+{mark}", f"normal-0-{SMALL}+ppo", half)
        for mark in marks[:2]:
            match(f"picture-{seed}-{SMALL}+{mark}", f"latents-{seed}-{SMALL}+{mark}", args.games)

    for seed in range(args.trainings):
        match(f"latents-{seed}-{SMALL}+ppo", f"normal-{seed}-{SMALL}+ppo", args.games)
        match(f"latents-{seed}-{SMALL}+critic", f"normal-{seed}-{SMALL}+critic", args.games)  # is there still a difference after the same warm-up?
        for other in "latents", "normal":
            match(f"picture-{seed}-{SMALL}+ppo", f"{other}-{seed}-{SMALL}+ppo", args.games)
        match(f"picture-{seed}-{SMALL}", f"latents-{seed}-{SMALL}", half)
        if seed < 2:
            go_on(seed)
        match(f"goals-{seed}-{SMALL}+ppo", f"normal-{seed}-{SMALL}+ppo", args.games)
        match(f"latents-{seed}-{SMALL}+ppo", f"goals-{seed}-{SMALL}+ppo", args.games)
        for kind in "latents", "goals":
            match(f"{kind}-{seed}-{SMALL}", f"normal-{seed}-{SMALL}", half)
        if seed < 2:
            match(f"latents-{seed}-{BIGGER}+ppo", f"normal-{seed}-{BIGGER}+ppo", args.games)
            match(f"picture-{seed}-{BIGGER}+ppo", f"latents-{seed}-{BIGGER}+ppo", args.games)
            match(f"latents-{seed}-{BIGGER}", f"normal-{seed}-{BIGGER}", half)
    if args.best.is_file():
        parts[f"look latents-0-{SMALL}"] = [bot(f"latents-0-{SMALL}")]
    for seed in range(args.trainings):
        for a, b in ("critic", "ppo"), ("both", "ppo"), ("both", "critic"):
            match(f"normal-{seed}-{SMALL}+{a}", f"normal-{seed}-{SMALL}+{b}", args.games)
        match(f"latents-{seed}-{SMALL}+critic", f"latents-{seed}-{SMALL}+ppo", args.games)
    for seed in range(2, args.trainings):
        go_on(seed)
    return parts


def note(args, name):
    return args.folder / "done" / f"{name.replace(' ', '_')}.json"


def guess(args, name):
    """Seconds that a part takes alone, about."""
    what, *words = name.split()
    if what in SECONDS:
        return SECONDS[what]
    sizes = measured(args)["sizes"]
    if not sizes:
        return 100
    about = sizes[(words[2] if what == "copy" else words[0].partition("+")[0].split("-")[2])]
    if what == "copy":
        kind = words[0] if words[0] in about["ms"] else "latents"
        return 15 + about["ms"][kind] * about["steps"][kind] / 1000
    if what == "ppo" and words[1] not in WAYS:
        marks = onward(args)
        before = {"0": args.decisions, **marks}
        return 15 + max(0, marks[words[1]] - list(before.values())[list(before).index(words[1]) - 1]) / (2 * args.matches * args.length) * about["seconds"]["ppo"]
    if what == "ppo":
        return 15 + (PREPARE * about["seconds"][words[1]] if WAYS[words[1]][0] else 0) + about["rounds"][words[1]] * about["seconds"]["ppo"] + FROZEN * about["seconds"]["frozen"]
    return 15 + int(words[2]) * args.play / (args.matches * args.length) * about["seconds"]["ppo"] * about["playing"]


def quicker(args, name):
    """Whether the quicker look at a row saves this part more time than it takes until it's ready."""
    what = name.split()[0]
    if what not in ("copy", "ppo", "match") or not note(args, "quick").exists() or not (about := known(args, "quick"))["use"]:
        return False
    return (guess(args, name) - 15) * about["saves"][what] > about["ready"]


def work(args, name, compiled=False):
    """One part, in a process of its own. It ends when the main one does."""
    def watch():
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()
    log = os.open(log_of(args, name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0))  # else Windows doubles every line end
    for screen, out in (1, sys.stdout), (2, sys.stderr):
        os.dup2(log, screen)
        out.reconfigure(encoding="utf-8", line_buffering=True)
    import torch
    if args.device == "cpu":
        torch.set_num_threads(1)
    what, *words = name.split()
    if compiled:
        import quick as Q
        Q.everywhere()
    line, about = DO[what](args, *words)
    file = note(args, name)
    file.with_suffix(".part").write_text(json.dumps({"line": line, **about}))
    file.with_suffix(".part").replace(file)
    os._exit(0)  # without waiting for the simulator's threads


def log_of(args, name):
    return args.folder / "logs" / f"{name.replace(' ', '_')}.txt"


def made(args, name):
    """All files that a finished part left, for keeping them elsewhere."""
    what, *words = name.split()
    files = {"rows": lambda: (args.folder / f"rows/shard_{int(words[0]):05d}").rglob("*.np?"),
             "kinds": lambda: (args.folder / "rows").glob(f"*/*/far-{words[0]}.npz"),
             "kicks": lambda: [args.folder / "kicks.npz"],
             "copy": lambda: [file_of(args, "-".join(words))],
             "ppo": lambda: [file_of(args, "+".join(words)), file_of(args, "+".join(words)).with_suffix(".state")]}
    return [*sorted(files.get(what, list)()), log_of(args, name), note(args, name)]


def run(args, beside, again=False):
    """All parts that aren't done, several at once. Returns those that failed. `again` leaves out the quicker look at a row, which may be why they failed."""
    from prepare_shards import free_memory
    new, running, failed = multiprocessing.get_context("spawn"), {}, []
    done = {name for name in args.parts if note(args, name).exists()}
    begun = last = time.monotonic()
    worked = 0  # seconds that the finished parts would have taken alone, since `begun`
    while True:
        about, now = measured(args), time.monotonic()
        free = free_memory() - sum(memory for _, since, memory in running.values() if now - since < SETTLED)
        for name, needs in args.parts.items():
            if name in done or name in running or name in failed or not done.issuperset(needs):
                continue
            if any(other.split()[0] in ALONE for other in running) or name.split()[0] in ALONE and running:
                break  # nothing else starts until it's its turn
            compiled = not again and quicker(args, name)
            memory = MEMORY[name.split()[0]] + COMPILER * compiled
            room = about["free"] - sum(about["need"].get(other.split()[0], 0) for other in running)
            if len(running) < beside and (not running or about["need"].get(name.split()[0], 0) <= room and memory <= free):
                process = new.Process(target=work, args=(args, name, compiled), daemon=True)
                process.start()
                running[name] = process, time.monotonic(), memory
                free -= memory
        if not running:
            return failed
        time.sleep(.1)
        for name, (process, start, _) in list(running.items()):
            if process.is_alive():
                continue
            last = time.monotonic()
            del running[name]
            if process.exitcode == 0 and note(args, name).exists():
                done.add(name)
                worked += guess(args, name)
                if name.startswith("clock"):
                    begun, worked = last, 0
                at_once = min(beside, max(.5, (worked + sum(min(guess(args, other), last - since) / 2 for other, (_, since, _) in running.items())) / (last - begun))) if worked else beside / 2
                left = sum(guess(args, other) for other in args.parts if other not in done) / at_once / 60
                print(f"  {known(args, name)['line']}\n      [{len(done)} of {len(args.parts)} parts, about {left:.0f} minutes left]", flush=True)
            else:
                failed.append(name)
                text = log_of(args, name).read_text(encoding="utf-8", errors="replace").splitlines() if log_of(args, name).exists() else []
                print(f"  FAILED: {name} (exit code {process.exitcode}). The end of what it said:\n" + "\n".join("      " + line for line in text[-25:]), flush=True)
        if time.monotonic() - last > 120:  # so that the window doesn't look dead
            last = time.monotonic()
            print(f"      still running: {', '.join(running)}", flush=True)


def summary(args):
    """Every comparison over its trainings."""
    found = defaultdict(dict)
    for name in args.parts:
        if name.startswith("match") and note(args, name).exists():
            _, a, b, _ = name.split()
            found[against(args, a, b)][a.split("-")[1], b.split("-")[1]] = known(args, name)["ahead"]
    for words, played in found.items():
        ahead, bots = list(played.values()), [sorted(set(some)) for some in zip(*played)]
        error = np.std(ahead, ddof=1) / len(ahead) ** .5 if len(ahead) > 1 else None
        if len(ahead) > max(map(len, bots)):  # Every bot played several of the other kind. What counts is how much the bots of a kind differ, not how many matches there were.
            means = [[np.mean([v for pair, v in played.items() if pair[side] == bot]) for bot in some] for side, some in enumerate(bots)]
            error = sum(np.var(some, ddof=1) / len(some) for some in means if len(some) > 1) ** .5
        print(f"  {words}: {np.mean(ahead):+.2f} {'(one training)' if error is None else f'(standard error {error:.2f})'}, each {', '.join(f'{v:+.2f}' for v in ahead)}", flush=True)


DIT = """What tells whether the diffusion helps is the DiT against the same DiT without diffusion: both look equally far ahead, at the same rows.
  BC with La-JEPA only looks up to a second ahead, with a smaller predictor. So against that one, more than one thing is different."""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help="the folder with gc/states, if not the usual one")
    p.add_argument("--best", type=Path, help="the best bot, if not the usual one")
    p.add_argument("--look", type=int, default=12, help="rounds in which the best bot's critic learns")
    p.add_argument("--shards", type=int, nargs="+", default=[0, 1])
    p.add_argument("--rows", type=int, default=4_200_000, help="of a shard, at most")
    p.add_argument("--kicks", type=int, default=20_000)
    p.add_argument("--trainings", type=int, default=3, help="of each kind, the bigger network at most 2")
    p.add_argument("--steps", type=int, default=17_500, help="of a normal copying run, the others get the same time")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--decisions", type=int, default=4_000_000, help="of a normal PPO, the others get the same time")
    p.add_argument("--onward", type=float, nargs="+", default=[10, 20, 35, 50], help="up to how many million decisions normal and latents go on")
    p.add_argument("--longest", type=float, default=30, help="minutes that one of them may take, else all go on for less")
    p.add_argument("--matches", type=int, default=256, help="at once in PPO")
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--games", type=int, default=256, help="of a match after PPO, half as many before it")
    p.add_argument("--play", type=int, default=5 * 900, help="decisions of a car in a game")
    p.add_argument("--beside", type=int, default=3, help="parts at once, at most")
    p.add_argument("--dit", action="store_true", help="only what tells whether a diffusion transformer is the better predictor of the future")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.data:
        from retrain_v4 import find_data
        args.data = find_data()
    args.best = args.best or args.data.parent / BEST
    args.folder, args.parts = args.data / "processed/small-tests", plan(args)

    stage("Checks before anything is written")
    if args.device == "cuda":
        import faster
        try:
            faster.bring_triton()  # before PyTorch is imported. The parts find it as well, and `quick` says if it's missing
        except OSError as e:
            print(f"triton can't be fetched ({e}), so the quicker look at a row stays out.", flush=True)
    import torch
    from prepare_shards import files_of, free_memory
    if args.device == "cuda" and not torch.cuda.is_available():
        stop("PyTorch cannot see the GPU.")
    if lost := [i for i in args.shards if not note(args, f"rows {i}").exists() and not all(f.is_file() for f in files_of(args.data, i))]:
        stop(f"shards {lost} or their labels aren't here.")
    free = shutil.disk_usage(args.data).free
    print(f"{free / 1e9:.0f} GB of the disk are free. This needs about 3. {free_memory() / 1e9:.1f} GB of the computer's memory are free. Each part takes about 1.5 to 2.5, so with little of it fewer run at once.", flush=True)
    if free < ROOM:
        stop(f"it needs {ROOM / 1e9:.0f} GB, to be safe.")
    for name in "done", "logs", "bots", "rows":
        (args.folder / name).mkdir(parents=True, exist_ok=True)
    settings = {name: v for name, v in vars(args).items() if name not in ("data", "folder", "parts", "best", "beside", "device", "trainings", "dit")}
    file = args.folder / "settings.json"
    if file.exists() and json.loads(file.read_text()) != settings:
        stop(f"{args.folder.name} was begun with other settings: {file.read_text()}")
    file.write_text(json.dumps(settings))
    if not args.best.is_file():
        print(f"The best bot isn't here ({args.best.name}), so its critic isn't on the list.", flush=True)
    count = defaultdict(int)
    for name in args.parts:
        count[name.split()[0]] += 1
    print(f"On the list: {count['copy']} BC trainings, {count['ppo']} times PPO and {count['match']} matches, each kind trained up to {args.trainings} times. First it prepares the rows and measures how long everything takes.\n"
          "It can be stopped at any time. The next start goes on, only the parts that were running start again.", flush=True)
    start = time.monotonic()
    stage("The list")
    done = [name for name in args.parts if note(args, name).exists()]
    for name in done:
        print("  " + known(args, name)["line"], flush=True)
    if done:
        print(f"\nThose {len(done)} of {len(args.parts)} parts were done before.\n", flush=True)
    failed = run(args, args.beside)
    if failed:
        stage("What failed once more, one at a time")
        failed = run(args, 1, again=True)
    stage("Goals a game, the mean over the trainings and its standard error")
    summary(args)
    if args.dit:
        print(f"  {DIT}", flush=True)
    print(f"\n{(time.monotonic() - start) / 60:.0f} minutes this time.", flush=True)
    if failed:
        stop(f"{len(failed)} parts failed twice: {', '.join(failed)}. The next start tries them again.")


if __name__ == "__main__":
    main()
