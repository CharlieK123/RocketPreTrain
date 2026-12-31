"""Does foreseeing latents help PPO? Copies of the best bot play against themselves for equally long, each prepared in another way.

All start as the best bot (24M weights, feed-forward networks of its own for each entity) and learn in the same way: a goal is worth 1 to
one side and -1 to the other, nothing else counts, and it costs something to move away from the best bot (KL), so that they still play like
people. All take steps that change them about equally much. They differ in what comes before that:

  normal     PPO as usual. The bot stays as it is for some rounds, in which only its critic learns who scores next
  critic     first the whole network learns who scores next from its own games, with its moves held where they are (KL). Then PPO
  latents    the same, and from what it thinks now it also has to predict what it will think 4, 8 or 15 decisions later (up to a second), told
             what both cars press until then (model/foresee.py, after La-JEPA)
  inputs     only with --bots: as latents, but it predicts the plain numbers of the later moment
  during     only with --bots: it foresees latents in every step of PPO instead. In the lab that was no help

So latents against critic is what the latents add, and critic against normal is what the preparing adds.

What counts is who wins after the same TIME of training, preparing included. They take turns of a few minutes, so they're level whenever the
window is closed. A double-click goes on where it was, at most one turn further back, and plays no match twice. Every quarter of an hour each
plays the best bot and the others. Matches are 5 minutes, by the networks alone at temperature 0.5, in the simulator that all scores come from,
hundreds at once (many_matches.py). It ends by itself.

One training each. So a small lead can be the luck of one training: --seed 1 trains others, and a larger --minutes trains these on.
Nothing is deleted.
"""
import argparse
import io
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import torch

import errand
import foresee_ppo as P
from bc_loader import load_action_table
from many_matches import Matches
from model.foresee import Agent

BEST = "checkpoint_v4_all-improvements-with-Nexto-plain-own-FFNs_all-mean_20.pt"
BOTS = {"normal": (False, ""), "critic": (True, ""), "latents": (True, "latents"), "inputs": (True, "inputs"), "during": (False, "latents")}  # prepared or not, and what it foresees
NEVER = 10 ** 9
TIMES = 4, 8, 15  # how many decisions later the moments are that it foresees
ROOM = 6e9  # bytes of the disk that have to be free. It needs about 2 GB
SETTINGS = dict(lr=1e-4, epochs=2, size=4096, tether=.03, target=.01, critic_first=10)


def stage(text):
    print(f"\n=== {text}", flush=True)


def stop(text):
    sys.exit(f"STOPPED: {text}")


def first_bot(path):
    """The bot that all start as: how to build an Agent like it, its weights, the network that draws its full tanks, and all else that its file says."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    weights = saved.get("average") or saved["model"]
    about = dict(width=weights["transformer.policy.fc1.weight"].shape[1], blocks=1 + max(int(m[1]) for m in map(re.compile(r"transformer\.blocks\.(\d+)\.").match, weights) if m), ffn="own")
    tanks = None
    if saved.get("tanks"):
        tanks = errand.ErrandNet()
        tanks.load_state_dict(saved["tanks"])
        tanks.requires_grad_(False)
    return about, weights, tanks, {name: saved[name] for name in ("tanks", "shards") if name in saved}


def new_agent(about, weights, foresee, seed):
    torch.manual_seed(seed)
    agent = Agent(foresee=foresee, times=TIMES, **about)
    agent.net.load_state_dict(weights)
    return agent


def mean(rounds, key):
    return sum(r[key] for r in rounds) / len(rounds)


class Trainee:
    """One bot in training, and its state on the disk."""

    def __init__(self, name, args, about, weights, tanks, folder):
        self.name, self.path, self.args = name, folder / f"{name}.pt", args
        saved = torch.load(self.path, map_location="cpu", weights_only=True) if self.path.exists() else None
        prepared, kind = BOTS[name]
        how = dict(critic_first=min(4, args.critic_first) + args.prepare, prepare=args.prepare, phase=NEVER) if prepared else dict(critic_first=args.critic_first)
        self.practice = P.Practice(new_agent(about, weights, kind, args.seed), seed=args.seed + 1000 * (saved["ppo"]["round"] if saved else 0), matches=args.matches, length=args.length,
                                   device=args.device, simulator=Matches, tanks=tanks, warm=True, weight=args.weight if kind else 0., **{**SETTINGS, "size": args.size, **how})
        self.log = []
        if saved:
            self.practice.agent.load_state_dict(saved["agent"])
            self.practice.go_on(saved["ppo"])
            self.log = saved["log"]

    @property
    def minutes(self):
        return sum(self.practice.spent.values()) / 60

    def train(self, until):
        """Until it has trained for so many minutes, by its own clock."""
        rounds, before = [], self.minutes
        while self.minutes < until:
            rounds.append(self.practice.learn())
        if not rounds:
            return
        self.log.append(rounds[-1])
        self.save()
        a, after = rounds[-1], [r for r in rounds if r["round"] > self.practice.critic_first]
        speed = len(rounds) * 2 * self.args.matches * self.args.length / 60 / max(1e-9, self.minutes - before)
        text = f"  {self.name:8} {self.minutes:5.1f} min, {a['decisions'] / 1e6:5.2f}M decisions, {speed:,.0f} a second | goals a minute {mean(rounds, 'goals_a_minute'):.2f}, critic explains {mean(rounds, 'foresight'):.0%}"
        if after:
            text += f", away from the best bot {mean(after, 'away'):.3f}, unsure {mean(after, 'unsure'):.2f}, moved {mean(after, 'moved'):.4f} at rate {mean(after, 'rate'):.1e}"
        else:
            text += ", PPO hasn't begun"
        ready, seen = [r for r in rounds if r["drift"]], [r for r in rounds if r["ahead"]]
        if ready:
            text += f", prepared in {len(ready)} rounds, {ready[-1]['drift']:.3f} away from the best bot"
        print(text + (f", foreseeing error {seen[0]['ahead']:.3f} to {seen[-1]['ahead']:.3f}" if seen else ""), flush=True)

    def save(self):
        practice = self.practice
        part = self.path.with_suffix(".part")
        torch.save({"about": practice.agent.about, "agent": {k: v.cpu() for k, v in practice.agent.state_dict().items()}, "ppo": practice.state(start=False), "log": self.log}, part)
        part.replace(self.path)

    def bot(self):
        return self.practice.agent


def check_start(about, weights, tanks, device):
    """The network with the new heads makes the moves that the bot's own file makes."""
    from model.light import network_of
    agent, net = new_agent(about, weights, "latents", 0).to(device).eval(), network_of(weights)
    del net.transformer.blocks[about["blocks"]:]
    net.load_state_dict(weights)
    net.to(device).eval()
    sim = Matches(32, 9, load_action_table(), match=True)
    rng = np.random.default_rng(0)
    for _ in range(40):
        sim.step(rng.integers(279, size=(32, 2)))
    x = P.hide(torch.from_numpy(sim.observe().reshape(-1, 234)).to(device))
    with torch.no_grad():
        off = float((agent(x) - net(*x.split(P.DIMS, 1))).abs().max())
    if not off < 1e-2:
        raise RuntimeError(f"the network isn't the one of the best bot: its odds are {off} off")


def try_out(args, about, weights, tanks):
    """All parts once in small, saved and loaded again, so that what doesn't run here shows in the first minute."""
    began = time.perf_counter()

    def practice():
        return P.Practice(new_agent(about, weights, "latents", 0), matches=32, length=max(24, args.size // 64), device=args.device, simulator=Matches, tanks=tanks, warm=True, weight=args.weight,
                          **{**SETTINGS, "critic_first": 2, "size": args.size}, prepare=1, phase=NEVER)
    first = practice()
    rounds = [first.learn() for _ in range(3)]  # the critic, a round of preparing, and one of PPO
    file = io.BytesIO()
    torch.save({"agent": first.agent.state_dict(), "ppo": first.state(start=False)}, file)
    file.seek(0)
    saved, again = torch.load(file, map_location="cpu", weights_only=True), practice()
    again.agent.load_state_dict(saved["agent"])
    again.go_on(saved["ppo"])
    rounds.append(again.learn())
    if [r["round"] for r in rounds] != [1, 2, 3, 4] or not rounds[-1]["decisions"] > rounds[-2]["decisions"] > 0:
        raise RuntimeError(f"the short training test went wrong: {rounds}")
    P.duel(again.agent, first.agent, 4, device=args.device, steps=20, simulator=Matches, tanks=(tanks, tanks))
    room = f", with {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the graphics card's memory" if args.device == "cuda" else ""
    print(f"Training, saving, going on and a match all run here ({time.perf_counter() - began:.0f} seconds{room}).", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=Path, help="the bot that all start as, if not the best one")
    p.add_argument("--bots", nargs="+", default=["normal", "critic", "latents"], choices=BOTS)
    p.add_argument("--minutes", type=float, default=30, help="of training for each")
    p.add_argument("--turn", type=float, default=5, help="minutes of training until it's the next one's turn")
    p.add_argument("--check", type=float, default=15, help="minutes of training for each between matches")
    p.add_argument("--matches", type=int, default=512, help="at once")
    p.add_argument("--weight", type=float, default=1., help="what the foreseen moments count next to PPO")
    p.add_argument("--length", type=int, default=96, help="decisions of a car in a round")
    p.add_argument("--size", type=int, default=SETTINGS["size"], help="rows of a step")
    p.add_argument("--critic-first", type=int, default=SETTINGS["critic_first"], help="rounds in which the bot itself stays as it is")
    p.add_argument("--prepare", type=int, default=8, help="rounds of preparing, for those that have it")
    p.add_argument("--games", type=int, default=256, help="of a match at the end, half as many along the way")
    p.add_argument("--steps", type=int, default=5 * P.MINUTE, help="shorter games, for testing only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        stop("PyTorch cannot see the GPU.")
    if args.start:
        home = args.start.resolve().parent
    else:
        from retrain_v4 import find_data
        home = find_data().parent
    start = args.start or home / BEST
    if not start.is_file():
        stop(f"the best bot is missing ({start.name}).")
    free = shutil.disk_usage(home).free
    print(f"{free / 1e9:.0f} GB of the disk are free. This needs about 2.", flush=True)
    if free < ROOM:
        stop(f"it needs {ROOM / 1e9:.0f} GB, to be safe.")
    about, weights, tanks, more = first_bot(start)
    check_start(about, weights, tanks, args.device)
    stage("Short test of all parts")
    try_out(args, about, weights, tanks)
    folder = home / f"ppo-test-{args.seed}"
    folder.mkdir(exist_ok=True)
    settings = {**SETTINGS, "critic_first": args.critic_first, "prepare": args.prepare, "weight": args.weight, "times": list(TIMES), "start": start.name, "matches": args.matches, "length": args.length, "size": args.size, "seed": args.seed}
    note = folder / "settings.json"
    if note.exists() and json.loads(note.read_text()) != settings:
        stop(f"{folder.name} was begun with other settings. Another --seed starts a new one.")
    note.write_text(json.dumps(settings, indent=1))
    print(f"All start as {start.name}: {sum(v.numel() for v in weights.values()) / 1e6:.1f}M weights, {'told of the next full tank as in its training' if tanks else 'not told of full tanks'}.\n{json.dumps(settings)}", flush=True)
    book = folder / "matches.json"
    played = json.loads(book.read_text()) if book.exists() else {}
    first = new_agent(about, weights, "", 0)
    trainees = [Trainee(name, args, about, weights, tanks, folder) for name in args.bots]
    left = sum(max(0, args.minutes - t.minutes) for t in trainees)
    print(f"{' and '.join(args.bots)}: {args.minutes:.0f} minutes of training each, {left:.0f} are still to do. With the matches it ends after about {left * 1.03 + 1.2 * len(args.bots) * (len(args.bots) + 1) / 2 * args.minutes / args.check + 3:.0f} minutes.\n"
          "Close this window whenever you like. The next double-click goes on, at most one turn further back.", flush=True)

    def match(a, b, minute, games):
        """Goals of a against b after so many minutes of training. a and b: numbers of trainees, or None for the best bot."""
        names = [args.bots[k] if k is not None else "best bot" for k in (a, b)]
        key = f"{names[0]} | {names[1]} | {minute:g} | {games} | {args.steps}"
        if key not in played:
            bots = [trainees[k].bot() if k is not None else first for k in (a, b)]
            began = time.perf_counter()
            goals = P.duel(*bots, games, seed=round(minute) + 1000 * args.seed, device=args.device, steps=args.steps, simulator=Matches, tanks=(tanks, tanks))
            played[key] = {**P.result(goals), "minute": minute, "names": names, "seconds": round(time.perf_counter() - began)}
            book.write_text(json.dumps(played, indent=1))
        r = played[key]
        return f"  {names[0]:8} against {names[1]:9} {r['won']}-{r['drew']}-{r['lost']}, {r['ahead']:+.2f} goals a game (standard error {r['error']:.2f})"

    def matches(minute, games):
        stage(f"Matches after {minute:g} minutes of training each, {games} games of 5 minutes")
        for k in range(len(trainees)):
            print(match(k, None, minute, games), flush=True)
        for k in range(1, len(trainees)):
            for other in range(k):
                print(match(k, other, minute, games), flush=True)

    stage("Training")
    turns = max(1, round(args.minutes / args.turn))
    for turn in range(1, turns + 1):
        until = args.minutes * turn / turns
        if all(t.minutes >= until for t in trainees) and turn < turns:
            still = all(t.minutes < args.minutes * (turn + 1) / turns for t in trainees)  # closed before these matches, and not trained on since
            if until % args.check < args.turn / 2 and (still or any(v["minute"] == until for v in played.values())):
                matches(until, args.games // 2)
            continue
        order = trainees if turn % 2 else trainees[::-1]
        for t in order:
            t.train(until)
        if turn == turns:
            matches(until, args.games)
        elif until % args.check < args.turn / 2:
            matches(until, args.games // 2)

    stage("How it ended")
    for t in trainees:
        out = home / f"checkpoint_ppo-test-{args.seed}-{t.name}_{args.minutes:g}.pt"
        net = {k: v.cpu() for k, v in t.bot().net.state_dict().items()}
        if out.exists():  # never overwritten
            old = torch.load(out, map_location="cpu", weights_only=True)["average"]
            if any(not torch.equal(v, old[k]) for k, v in net.items()):
                stop(f"{out.name} is there already and holds another bot. Another --seed starts a new pair.")
        else:
            torch.save({"model": net, "average": net, **more}, out.with_suffix(".part"))
            out.with_suffix(".part").replace(out)
        print(f"{t.name}: {t.practice.done / 1e6:.1f}M decisions in {t.minutes:.0f} minutes. The bot is in {out.name}")
    for v in played.values():
        print(f"  after {v['minute']:g} min: {v['names'][0]} against {v['names'][1]} {v['won']}-{v['drew']}-{v['lost']}, {v['ahead']:+.2f} ({v['error']:.2f})")
    print("One training each, so a lead of a few tenths of a goal can still be luck.", flush=True)


if __name__ == "__main__":
    main()
