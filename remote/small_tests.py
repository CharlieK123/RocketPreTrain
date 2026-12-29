"""A list of short tests with small bots: what helps PPO? Each result is printed as soon as it is there.

A small bot (0.5M weights) learns in minutes what the big one needs a night for, so ideas can be compared several times over before
one of them is worth a long training. On this list:

  1. What a bot learns beside people's moves, for the same time of training, before PPO starts
       normal     only the moves
       latents    also to predict what it will think 4, 8 or 15 decisions later (model/foresee.py, after La-JEPA)
       goals      also who scores within 3.5, 7 and 11 seconds, if anyone
     Then all of them get the same normal PPO: matches against themselves in the simulator, only goals count.
  2. normal and latents again with a network of about eight times the weights, because what helps a small one may not help a big one
  3. How much of who scores next the critic of the best bot (24M weights) can tell, with the bot's own network or a small one beside it.
     Minutes only, and the best bot stays as it is
  4. Preparing a finished normal bot in its own matches before PPO, with its moves held where they are. Its preparing counts as time
       critic     the whole network learns who scores next
       both       that, and latents

The rows are every play of two shards, prepared here and kept in data/processed/small-tests. The prepared shards of the big run don't do,
because they only hold the best plays, and what comes after a play is often missing. Before the first training it measures how long
everything takes and gives all kinds the same time. Several parts run at once, as many as the graphics card's memory allows.

It can be closed at any time. Every finished part is kept, and a double-click goes on with the next. It ends by itself.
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
KINDS = {"normal": {}, "latents": {"foresee": "latents"}, "goals": {"far": 1}}
WAYS = {"ppo": (False, False), "critic": (True, False), "both": (True, True)}  # prepared, and with latents
TIMES = 4, 8, 15
SMALL, BIGGER = "64x2", "128x4"
RATE = 5e-3
PPO = dict(lr=2e-4, target=.01, tether=.03, epochs=2, entropy=.003, gamma=.995)
FROZEN, STILL, PREPARE = 5, 4, 8  # rounds that only teach the critic's head before PPO, the same before preparing, and rounds of preparing
NEVER = 10 ** 9
ALONE = "clock", "look"  # parts that nothing else may run beside, because they measure times or need much memory
ROOM = 8e9  # bytes of the disk that have to be free
SECONDS = {"rows": 60, "kicks": 30, "clock": 120, "look": 180}  # a guess, for the time that is left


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
    room, judge = np.empty((2 * len(raw), 98), np.float16), Value.load().to(args.device)

    def value_of(count):
        with torch.inference_mode():
            return np.concatenate([judge(unfold(torch.from_numpy(x).to(args.device).float()).half().float()).cpu().numpy() for x in np.split(room[:count], range(65536, count, 65536))])

    kept, _ = best_plays(raw, meta["replays"], y, Tools(), room, value_of, every=True)
    checks = kept["game"] % 25 == 0
    enough = np.arange(len(checks)) < args.rows
    text = []
    for split, some in ("train", ~checks & enough), ("unseen", checks & enough):
        folder = args.folder / "rows" / f"shard_{int(number):05d}" / split
        scratch = folder.with_name(split + ".partial")
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True)
        for name, values in kept.items():
            np.save(scratch / f"{name}.npy", values[some])
        goals(scratch)
        shutil.rmtree(folder, ignore_errors=True)
        scratch.replace(folder)
        game, player, row = (kept[name][some].astype(np.int64) for name in ("game", "player", "row"))
        key = (game * 2 + player) * (1 << 24) + row
        text.append(f"{some.sum():,} rows of {len(np.unique(game)):,} games {'to learn from' if split == 'train' else 'to check on'}, "
                    f"{float((key[15:] == key[:-15] + 15).mean()):.0%} have the row a second later")
    return f"every play of shard {number}: {', and '.join(text)}", {}


def kicks(args):
    import learned_kick_offs
    driven = learned_kick_offs.rows(args.kicks)
    np.savez(args.folder / "kicks.npz", inputs=driven["inputs"], move=driven["move"])
    return f"{len(driven['move']):,} rows of kick-offs that win the ball", {}


def games(args, split="train"):
    from foresee_ppo import Games
    driven = np.load(args.folder / "kicks.npz")
    return Games(sorted((args.folder / "rows").glob(f"shard_*[0-9]/{split}")), args.device, {name: driven[name] for name in ("inputs", "move")}, far="goals")


def new_bot(plays, kind, seed, size):
    import foresee_ppo as P
    width, blocks = map(int, size.split("x"))
    return P.new_agent(plays, seed, width=width, blocks=blocks, **{"foresee": "", "times": TIMES, **KINDS[kind]})


def teach(args, plays, kind, seed, size, steps, **more):
    import foresee_ppo as P
    return P.copy(new_bot(plays, kind, seed, size), plays, steps, RATE, args.batch, 1., seed, **({"far": 1., "anywhere": .5} if kind == "goals" else {}), **more)


def practice(args, bot, way, seed, **more):
    import foresee_ppo as P
    from many_matches import Matches
    prepared, latents = WAYS[way]
    if latents:  # a new predictor on a bot that has none
        old, about = bot, {**bot.about, "foresee": "latents", "times": TIMES}
        import torch
        torch.manual_seed(seed)
        bot = P.Agent(**about)
        bot.load_state_dict({name: v for name, v in old.state_dict().items() if not name.startswith("ahead.")}, strict=False)
    how = dict(critic_first=STILL + PREPARE, prepare=PREPARE, phase=NEVER) if prepared else dict(critic_first=FROZEN)
    return P.Practice(bot, seed=seed, matches=args.matches, length=args.length, size=args.size, device=args.device, simulator=Matches,
                      weight=float(latents), warm=True, **{**PPO, **how, **more})


def clock(args, *sizes):
    """How long a step of copying and a round of PPO take when nothing else runs, and so how many of them each kind gets."""
    import torch
    cuda = args.device == "cuda"
    free = torch.cuda.mem_get_info()[0] - 5e8 if cuda else 0
    plays, out, text = games(args), {}, []
    held = torch.cuda.memory_reserved() if cuda else 0
    for size in sizes:
        ms, few = {}, max(2, args.steps // 175)
        for kind in KINDS if size == SMALL else ("normal", "latents"):
            took = []
            for steps in few, few, 4 * few:  # the first one only warms up
                start = time.perf_counter()
                bot, _ = teach(args, plays, kind, 0, size, steps, say=lambda line: None)
                if cuda:
                    torch.cuda.synchronize()
                took.append(time.perf_counter() - start)
            ms[kind] = 1000 * max(took[2] - took[1], 1e-4) / (3 * few)
        seconds = {}

        def rounds(way, count, **more):
            p, took = practice(args, bot, way, 0, **more), []
            for _ in range(count):
                before = sum(p.spent.values())
                p.learn()
                took.append(sum(p.spent.values()) - before)
            return p, took
        bot, _ = teach(args, plays, "normal", 0, size, few, say=lambda line: None)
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
        text.append(f"{size} ({out[size]['weights'] / 1e6:.1f}M weights): one copying run takes {args.steps * ms['normal'] / 60000:.1f} minutes ({', '.join(f'{kind} {v:.1f} ms a step, {steps[kind]:,} steps' for kind, v in ms.items())}). "
                    f"One PPO takes {count['ppo'] * seconds['ppo'] / 60:.1f} minutes for {count['ppo'] * each / 1e6:.1f}M decisions, {each / seconds['ppo']:,.0f} a second. {playing:.0%} of that time goes into the matches, "
                    f"which the simulator plays on the processor" + (f". Preparing takes {PREPARE * seconds['critic']:.0f} seconds, with latents {PREPARE * seconds['both']:.0f}" if "critic" in seconds else ""))
    need = {}
    if cuda:
        most = torch.cuda.max_memory_reserved() + 5e8  # what the driver keeps for every program
        need = {"copy": most, "ppo": most - held, "match": most - held}
        text.append(f"A copying run needs {most / 1e9:.1f} GB of the graphics card's memory and PPO {need['ppo'] / 1e9:.1f}. {free / 1e9:.1f} GB are there for them, so up to "
                    f"{max(1, min(args.beside, int(free / most)))} copying runs or {max(1, min(args.beside, int(free / need['ppo'])))} times PPO at once")
    return "Alone on this computer:\n    " + "\n    ".join(text), {"sizes": out, "need": need, "free": free}


def file_of(args, name):
    return args.folder / "bots" / f"{name}.pt"


def known(args, name):
    return json.loads(note(args, name).read_text())


def measured(args):
    return next((known(args, name) for name in args.parts if name.startswith("clock") and note(args, name).exists()), {"sizes": {}, "need": {}, "free": 0})


def copy(args, kind, seed, size):
    import foresee_ppo as P
    steps, start = measured(args)["sizes"][size]["steps"][kind], time.perf_counter()
    bot, log = teach(args, games(args), kind, int(seed), size, steps, unseen=games(args, "unseen"), say=lambda line: print(line, flush=True))
    P.save(bot, file_of(args, f"{kind}-{seed}-{size}"), log=log)
    return f"copied people, {kind}, training {int(seed) + 1}, {size}: {steps:,} steps, loss on unseen games {log[-1]['unseen']:.4f}, {(time.perf_counter() - start) / 60:.1f} minutes", {"log": log}


def ppo(args, name, way):
    import foresee_ppo as P
    kind, seed, size = name.split("-")
    p, log = practice(args, P.load(file_of(args, name))[0], way, 10 + int(seed)), []
    for _ in range(p.critic_first + measured(args)["sizes"][size]["rounds"][way]):
        log.append(p.learn())
        print(json.dumps(log[-1]), flush=True)
    P.save(p.agent, file_of(args, f"{name}+{way}"), log=log)
    last = log[-1]
    prepared = f"prepared ({way}), then " if WAYS[way][0] else ""
    return (f"{prepared}PPO from {kind}, training {int(seed) + 1}, {size}: {last['decisions'] / 1e6:.1f}M decisions, {sum(p.spent.values()) / 60:.1f} minutes, critic explains {last['foresight']:.0%} (after its first {p.critic_first} rounds "
            f"{log[p.critic_first - 1]['foresight']:.0%}), KL from the start {last['away']:.2f}"), {"log": log}


def match(args, a, b, count):
    import foresee_ppo as P
    from many_matches import Matches
    bots = [P.load(file_of(args, name), args.device)[0].eval() for name in (a, b)]
    start, seed = time.perf_counter(), 100 + sum(map(ord, a + b))
    r = P.result(P.duel(*bots, int(count), seed=seed, device=args.device, steps=args.play, simulator=Matches))
    return f"{against(a, b)}, training {int(a.split('-')[1]) + 1}: {r['won']}-{r['drew']}-{r['lost']}, {r['ahead']:+.2f} goals a game (standard error {r['error']:.2f}), {time.perf_counter() - start:.0f} seconds", r


def look(args, name):
    """The critic of the best bot learns while the moves stay as they are, then three rounds of PPO show what a round costs."""
    import foresee_ppo as P
    from many_matches import Matches
    from ppo_test import SETTINGS, first_bot, new_agent
    about, weights, tanks, _ = first_bot(args.best)
    out, text = {}, []
    for kind in "its own network", f"the network of {name} beside it":
        agent = new_agent(about, weights, "", 0)
        if kind != "its own network":
            agent.look(P.load(file_of(args, name))[0])
        p, took = P.Practice(agent, seed=1, matches=args.matches, length=args.length, device=args.device, simulator=Matches, tanks=tanks, warm=True, weight=0.,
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


def against(a, b):
    """Two bots of the same size and training in words, such as normal-0-64x2+critic and normal-0-64x2+ppo."""
    def words(name):
        bot, _, way = name.partition("+")
        return bot.split("-")[0] + {"critic": " prepared (critic)", "both": " prepared (critic and latents)"}.get(way, "")
    return f"{words(a)} against {words(b)}, {'after' if '+' in a else 'before'} PPO, {a.partition('+')[0].split('-')[2]}"


DO = dict(rows=rows, kicks=kicks, clock=clock, copy=copy, ppo=ppo, match=match, look=look)


# The list.

def plan(args):
    """The parts by name, in the order in which they're wanted: what each needs first."""
    parts = {f"rows {i}": [f"rows {before}"] if before is not None else [] for before, i in zip([None, *args.shards], args.shards)}  # one after the other, each needs 4.5 GB of memory
    parts["kicks"] = []
    ready = f"clock {' '.join(args.sizes)}"
    parts[ready] = list(parts)

    def bot(name):
        """The parts that make this bot, and the last of them."""
        start, _, way = name.partition("+")
        first = f"copy {start.replace('-', ' ')}"
        parts.setdefault(first, [ready])
        if way:
            parts.setdefault(f"ppo {start} {way}", [first])
        return f"ppo {start} {way}" if way else first

    def match(a, b, count):
        parts[f"match {a} {b} {count}"] = [bot(a), bot(b)]

    half = max(2, args.games // 2)
    for size in args.sizes:
        for seed in range(args.trainings if size == SMALL else min(2, args.trainings)):
            for a, b in (("latents", "normal"), ("goals", "normal"), ("latents", "goals")) if size == SMALL else (("latents", "normal"),):
                match(f"{a}-{seed}-{size}+ppo", f"{b}-{seed}-{size}+ppo", args.games)
            for a in ("latents", "goals") if size == SMALL else ("latents",):
                match(f"{a}-{seed}-{size}", f"normal-{seed}-{size}", half)
            if size == SMALL and seed == 0 and args.best.is_file():
                parts[f"look latents-0-{SMALL}"] = [bot(f"latents-0-{SMALL}")]
    for seed in range(args.trainings if SMALL in args.sizes else 0):
        for a, b in ("critic", "ppo"), ("both", "ppo"), ("both", "critic"):
            match(f"normal-{seed}-{SMALL}+{a}", f"normal-{seed}-{SMALL}+{b}", args.games)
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
        return 15 + about["ms"][words[0]] * about["steps"][words[0]] / 1000
    if what == "ppo":
        return 15 + (PREPARE * about["seconds"][words[1]] if WAYS[words[1]][0] else 0) + about["rounds"][words[1]] * about["seconds"]["ppo"] + FROZEN * about["seconds"]["frozen"]
    return 15 + int(words[2]) * args.play / (args.matches * args.length) * about["seconds"]["ppo"] * about["playing"]


def work(args, name):
    """One part, in a process of its own. It ends when the main one does."""
    def watch():
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()
    log = os.open(log_of(args, name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    for screen, out in (1, sys.stdout), (2, sys.stderr):
        os.dup2(log, screen)
        out.reconfigure(encoding="utf-8", line_buffering=True)
    import torch
    if args.device == "cpu":
        torch.set_num_threads(1)
    what, *words = name.split()
    line, about = DO[what](args, *words)
    file = note(args, name)
    file.with_suffix(".part").write_text(json.dumps({"line": line, **about}))
    file.with_suffix(".part").replace(file)
    os._exit(0)  # without waiting for the simulator's threads


def log_of(args, name):
    return args.folder / "logs" / f"{name.replace(' ', '_')}.txt"


def run(args, beside):
    """All parts that aren't done, several at once. Returns those that failed."""
    new, running, failed = multiprocessing.get_context("spawn"), {}, []
    done = {name for name in args.parts if note(args, name).exists()}
    begun = last = time.monotonic()
    worked = 0  # seconds that the finished parts would have taken alone, since `begun`
    while True:
        about = measured(args)
        for name, needs in args.parts.items():
            if name in done or name in running or name in failed or not done.issuperset(needs):
                continue
            if any(other.split()[0] in ALONE for other in running) or name.split()[0] in ALONE and running:
                break  # nothing else starts until it's its turn
            room = about["free"] - sum(about["need"].get(other.split()[0], 0) for other in running)
            if len(running) < beside and (not running or about["need"].get(name.split()[0], 0) <= room):
                process = new.Process(target=work, args=(args, name), daemon=True)
                process.start()
                running[name] = process, time.monotonic()
        if not running:
            return failed
        time.sleep(.1)
        for name, (process, start) in list(running.items()):
            if process.is_alive():
                continue
            last = time.monotonic()
            del running[name]
            if process.exitcode == 0 and note(args, name).exists():
                done.add(name)
                worked += guess(args, name)
                if name.startswith("clock"):
                    begun, worked = last, 0
                at_once = min(beside, max(.5, (worked + sum(min(guess(args, other), last - since) / 2 for other, (_, since) in running.items())) / (last - begun))) if worked else beside / 2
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
    found = defaultdict(list)
    for name in args.parts:
        if name.startswith("match") and note(args, name).exists():
            _, a, b, _ = name.split()
            found[against(a, b)].append(known(args, name)["ahead"])
    for words, ahead in found.items():
        spread = f"(standard error {np.std(ahead, ddof=1) / len(ahead) ** .5:.2f})" if len(ahead) > 1 else "(one training)"
        print(f"  {words}: {np.mean(ahead):+.2f} {spread}, each {', '.join(f'{v:+.2f}' for v in ahead)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help="the folder with gc/states, if not the usual one")
    p.add_argument("--best", type=Path, help="the best bot, if not the usual one")
    p.add_argument("--look", type=int, default=12, help="rounds in which the best bot's critic learns")
    p.add_argument("--shards", type=int, nargs="+", default=[0, 1])
    p.add_argument("--rows", type=int, default=4_200_000, help="of a shard, at most")
    p.add_argument("--kicks", type=int, default=20_000)
    p.add_argument("--sizes", nargs="+", default=[SMALL, BIGGER], choices=[SMALL, BIGGER])
    p.add_argument("--trainings", type=int, default=3, help="of each kind, the bigger network at most 2")
    p.add_argument("--steps", type=int, default=17_500, help="of a normal copying run, the others get the same time")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--decisions", type=int, default=4_000_000, help="of a normal PPO, the others get the same time")
    p.add_argument("--matches", type=int, default=256, help="at once in PPO")
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--games", type=int, default=256, help="of a match after PPO, half as many before it")
    p.add_argument("--play", type=int, default=5 * 900, help="decisions of a car in a game")
    p.add_argument("--beside", type=int, default=3, help="parts at once, at most")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.data:
        from retrain_v4 import find_data
        args.data = find_data()
    args.best = args.best or args.data.parent / BEST
    args.folder, args.parts = args.data / "processed/small-tests", plan(args)

    stage("Checks before anything is written")
    import torch
    from prepare_shards import files_of
    if args.device == "cuda" and not torch.cuda.is_available():
        stop("PyTorch cannot see the GPU.")
    if lost := [i for i in args.shards if not all(f.is_file() for f in files_of(args.data, i))]:
        stop(f"shards {lost} or their labels aren't here.")
    free = shutil.disk_usage(args.data).free
    print(f"{free / 1e9:.0f} GB of the disk are free. This needs about 3.", flush=True)
    if free < ROOM:
        stop(f"it needs {ROOM / 1e9:.0f} GB, to be safe.")
    for name in "done", "logs", "bots", "rows":
        (args.folder / name).mkdir(parents=True, exist_ok=True)
    settings = {name: v for name, v in vars(args).items() if name not in ("data", "folder", "parts", "best", "beside", "device", "trainings", "sizes")}
    file = args.folder / "settings.json"
    if file.exists() and json.loads(file.read_text()) != settings:
        stop(f"{args.folder.name} was begun with other settings: {file.read_text()}")
    file.write_text(json.dumps(settings))
    if not args.best.is_file():
        print(f"The best bot isn't here ({args.best.name}), so its critic isn't on the list.", flush=True)
    count = defaultdict(int)
    for name in args.parts:
        count[name.split()[0]] += 1
    print(f"On the list: {count['copy']} copying runs, {count['ppo']} times PPO and {count['match']} matches, each kind trained up to {args.trainings} times. First it prepares the rows and measures how long everything takes.\n"
          "Close this window whenever you like. The next double-click goes on, only the parts that were running start again.", flush=True)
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
        failed = run(args, 1)
    stage("Goals a game, the mean over the trainings and its standard error")
    summary(args)
    print(f"\n{(time.monotonic() - start) / 60:.0f} minutes this time.", flush=True)
    if failed:
        stop(f"{len(failed)} parts failed twice: {', '.join(failed)}. A double-click tries them again.")


if __name__ == "__main__":
    main()
