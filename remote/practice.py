"""A finished bot practises in the simulator, then trains a little more on what came off.

    python remote/practice.py --fix smooth                 # practise, train, then the viewer
    python remote/practice.py --fix smooth --scores        # beside it, in a second window: the matches
    python remote/practice.py --fix smooth --judged        # with the other second round

There are three rounds, each with a short training of its own.

1. It drives moments of people's games again, from shortly before the player touched the ball, and learns from the tries
   that stay nearest to the player's own way (reenact.py). Half of every batch are such rows, half are rows of the shards.
   A bot that also had Nexto's play in its main training learns no move from the shards' rows here, they are held as in
   round 2. Otherwise the round washes out a part of what Nexto taught it.

2. It practises its own dribbles. Copies of people lose the ball off the front of the car: players hardly ever show how to
   save a ball that is already rolling away, and the bot gets there all the time. So it plays matches, and every moment in
   which the ball has come to lie on its car, or rolls along the floor in front of it, is kept with the whole state of the
   simulator. From each of them it plays on many times, with other luck in the draws of its moves. It learns what it did in
   the tries that ended in a goal, and flicks and dribbles of people from public replays, driven again in the simulator
   (flick_lessons.npz). In the rest of the batch, rows of the shards and of its own matches, it learns no move but the odds
   that it had before this training (`held`). Without that the training washes out a part of what it could do before. The
   shards' rows with the ball on the car count nothing: there it is to change.

   With --judged it doesn't only practise its own dribbles, but every moment that decided its matches. It tries many ways
   to go on from there, and learns the first moves of those after which a small network, the judge, gives it the best
   chance to score next (judged.py). The rest of the batch is held in the same way. The bot itself drives the other car. Only
   for a bot that had Nexto's play in its main training the real Nexto drives it in half of the matches. No lesson comes from
   Nexto's moves.

3. It takes people's shots on target again, and learns the moves that made it likelier that the ball goes in
   (shooting.py). The rest of the batch is held as in round 2, with the rows of its own matches from there.

All of it is supervised training as before. Nobody drives for the bot and no rule picks its moves. Moves that it drew
itself came from odds that were made sharper, and are learned as such (`heat`). Learned as they are, they would make it
surer of itself every time.

In the lab (small bots, network alone, goals per 5 minutes, two trainings each) the first round alone won 0.7 straight
against the bots that it came from. Both rounds win 0.5 straight against one training with all of it at once, and score more
from dribbles. The third won another 0.9, and dribbles got better with it too. Practice rows in the main training cost more
than they won. With --judged the second round alone won 1.0 against the bots that it came from, and all three rounds 0.9
against all three without it.

Each round leaves its rows and a checkpoint. A job that was stopped goes on after the last of them.
"""
import argparse
import multiprocessing
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

import all_improvements as A
import clean_shards as C
import judged
import reenact
import shooting
from calm import CONTACT, carrying, pushing, restarted
from equal_training import BATCH, line_up
from every_play import KEPT, TOP

HERE = Path(__file__).resolve().parent
LESSONS = HERE / "flick_lessons.npz"
STEPS, RATE = (1500, 1500, 1500, 2500), .3  # of the training after each round, and its learning rate as a share of the main training's
HEAT = .5  # the temperature at which moves are drawn, in matches and in practice
JOBS, GAMES = 12, 16  # for its own dribbles: so many jobs, each with so many matches side by side
STARTS = {"dribbles": 75, "pushes": 25}  # moments that a job plays on from
TRIES, SECONDS, SIDE = 12, 9, 64  # tries of each moment, how long they last, and how many run side by side
MOST = 4  # tries of one moment that it learns from
LYING, APART = 4, 4  # the ball has to lie there for so many rows, and to be gone for so many before it counts as the next time
AIR = 15  # rows after a jump with the ball in which it still counts as part of the dribble
REENACTED, SHOTS, COACHES = 300_000, 14_400, 4  # rows of people's moments, shots of people, and the processes that simulate both
ROUNDS = ({"shards": .5, "reenacted": .5}, {"shards": .4, "matches": .228, "dribbles": .216, "pushes": .06, "flicks": .06, "driving": .036},
          {"shards": .4, "matches": .228, "shots": .372},
          {"shards": .4, "matches": .192, "judged": .348, "flicks": .048, "driving": .012})  # the rows of a batch. With --judged the last one is the second round
HELD = (), *[("shards", "matches")] * 3  # in these rows of each round it learns the odds that it had before the round (held_in)
HEATS = {**dict.fromkeys((*ROUNDS[1], *ROUNDS[3]), HEAT), "shards": 1., "reenacted": reenact.HEAT, "shots": reenact.HEAT}  # the temperature at which the moves of each kind of row were drawn, and are learned
KINDS = {"flicks": 0, "driving": 1}  # in flick_lessons.npz


class Dribble:
    """Where each game is in a dribble: the ball lies on the car, or did until a moment ago, or the car jumped with it."""

    def __init__(self, n):
        self.gone, self.up = np.full(n, 99), np.zeros(n, bool)

    def __call__(self, obs, new):
        air = obs[:, CONTACT] < .5
        self.gone = np.where(new, 99, np.where(carrying(obs), 0, self.gone + 1))
        self.up = air & ~new & (self.up | (self.gone <= 3)) & (self.gone <= AIR)
        return self.up | ((self.gone <= 2) & ~air)


class Times:
    """The moments in which something has just begun to last: seen LYING rows running, for the first time since it was gone."""

    def __init__(self, n):
        self.run, self.gone, self.known = np.zeros(n, int), np.full(n, 99), np.zeros(n, bool)

    def __call__(self, seen, new):
        self.run = np.where(seen & ~new, self.run + 1, 0)
        self.gone = np.where(seen & ~new, 0, self.gone + 1)
        self.known &= (self.gone <= APART) & ~new
        begun = (self.run >= LYING) & ~self.known
        self.known |= begun
        return begun


class Driver:
    """A bot by its network alone, as in the scored matches, that also says what it saw and which move it drew."""

    def __init__(self, bot, seed):
        from tanks import Tanks
        self.bot, self.rng = bot, np.random.default_rng(seed)
        self.tanks = Tanks(bot.tanks, seed, bot.device) if bot.told else None

    def __call__(self, obs):
        import torch
        from compare_bots import DIMS
        from every_play import tell

        seen = obs if self.tanks is None else tell(obs, self.tanks(obs, restarted(obs)), np.full(len(obs), -1), self.bot.good, self.bot.yaw, self.bot.air)
        with torch.inference_mode():
            odds = self.bot.model(*torch.from_numpy(seen).to(self.bot.device).split(DIMS, -1)).float().log_softmax(-1).cpu().numpy()
        return seen, (odds / HEAT + self.rng.gumbel(size=odds.shape)).argmax(1)


class Moment:
    """The whole state of a match, to go on from as often as you like. All matches that do start exactly alike."""

    def __init__(self, match, side):
        self.arena = match.engine._arena.clone(False)
        self.side, self.tick, self.config = side, match.engine._tick_count, match.engine._game_config
        self.about = {k: getattr(match, k) for k in ("remaining", "overtime", "hit")}
        self.scores, self.previous = list(match.scores), match.previous.copy()

    def go_on(self, match):
        from nexto_bc import AGENTS
        engine = match.engine
        engine._arena = self.arena.clone(False)  # clone_into refuses once a goal has given one of them new cars
        engine._arena.set_ball_touch_callback(engine._ball_touch_callback)
        cars = {car.team: car for car in engine._arena.get_cars()}
        for ours in (engine._cars, engine._agent_ids, engine._hitboxes, engine._touches):
            ours.clear()
        for team, agent in enumerate(AGENTS):  # the engine's own lists, as its set_state makes them
            car = engine._cars[agent] = cars[team]
            engine._agent_ids[car.id], engine._hitboxes[car.id], engine._touches[car.id] = agent, 0, 0
        engine._tick_count, engine._game_config = self.tick, self.config
        for k, v in self.about.items():
            setattr(match, k, v)
        match.scores, match.previous, match.done, match.game_steps = list(self.scores), self.previous.copy(), False, 0
        match.state = engine._get_state()


class Some:
    """At most `most` of all moments that come by, each with the same chance to be among them."""

    def __init__(self, most, rng):
        self.most, self.rng, self.seen, self.moments = most, rng, 0, []

    def offer(self, match, side):
        self.seen += 1
        if len(self.moments) < self.most:
            self.moments.append(Moment(match, side))
        elif (k := self.rng.integers(self.seen)) < self.most:
            self.moments[k] = Moment(match, side)


def own_matches(me, other, tables, games, steps, starts, rng):
    """Matches of the bot. Returns moments of each kind to go on from, and rows of the rest of its play: what it saw and its move."""
    from nexto_bc import Match

    matches, side, every = [Match() for _ in range(games)], np.arange(games) % 2, np.arange(games)
    found = {kind: Some(most, rng) for kind, most in starts.items()}
    dribble, times = Dribble(games), {kind: Times(games) for kind in starts}
    rows = []
    for match in matches:
        match.new_game()
    for _ in range(steps):
        obs = np.stack([match.observation() for match in matches])
        mine, new = obs[every, side], restarted(obs[every, side])
        push = pushing(mine)
        for kind, now in (("dribbles", carrying(mine)), ("pushes", push)):
            for g in np.flatnonzero(times[kind](now, new)):
                found[kind].offer(matches[g], side[g])
        seen, move = me(mine)
        _, reply = other(obs[every, 1 - side])
        near = np.linalg.norm(mine[:, 48:51], axis=1) * 5120 < 500
        rest = ~dribble(mine, new) & ~push & (rng.random(games) < np.where(near, .6, .25))
        rows.append((seen[rest][:, KEPT].astype(np.float16), move[rest].astype(np.int16)))
        controls = np.empty((games, 2, 8), np.float32)
        controls[every, side], controls[every, 1 - side] = tables[0][move], tables[1][reply]
        for match, u in zip(matches, controls):
            match.step(u)
    return {kind: some.moments for kind, some in found.items()}, *(np.concatenate(v) for v in zip(*rows))


class Try:
    """One go from a moment: what the bot saw and did, whether that was part of a dribble, when it touched the ball, and who scored."""

    def __init__(self, kind, number):
        self.kind, self.number, self.seen, self.move, self.part, self.touch, self.goal = kind, number, [], [], [], [], 0

    def lesson(self):
        """The rows to learn from, if it scored. Of a dribble those until shortly after the jump out of it, of a push
        everything until its last touch, because there the bot shall learn to do something else with the ball."""
        part = np.array(self.part)
        if self.kind == "dribbles":
            rows = part.copy()
            for k in range(1, 5):
                rows[k:] |= part[:-k]
            for k in range(1, 3):
                rows[:-k] |= part[k:]
        else:
            last = np.flatnonzero(self.touch)
            rows = np.arange(len(part)) <= (last[-1] + 2 if len(last) else -1)
        return np.stack(self.seen)[rows], np.array(self.move, np.int16)[rows]


def go_on(me, other, tables, moments, tries, rows, side_by_side):
    """Every moment is played on `tries` times, for so many rows or until a goal. Gives each Try once it is over."""
    from nexto_bc import Match

    todo = [(kind, k, moment) for _ in range(tries) for kind, some in moments.items() for k, moment in enumerate(some)][::-1]
    n = min(side_by_side, len(todo))
    matches, side, now, every = [Match() for _ in range(n)], np.zeros(n, int), [None] * n, np.arange(n)
    dribble, fresh = Dribble(n), np.zeros(n, bool)
    for match in matches:
        match.new_game()
    while True:
        fresh[:] = False
        for g in range(n):
            if now[g] is None and todo:
                kind, k, moment = todo.pop()
                moment.go_on(matches[g])
                side[g], now[g], fresh[g] = moment.side, Try(kind, k), True
        live = np.array([one is not None for one in now])
        if not live.any():
            return
        if me.tanks and me.tanks.luck is not None and fresh.any():  # another plan for boost in every try
            me.tanks.luck[fresh] = me.tanks.rng.gumbel(size=me.tanks.luck[fresh].shape)
        obs = np.stack([match.observation() for match in matches])
        mine = obs[every, side]
        part = dribble(mine, fresh)
        seen, move = me(mine)
        _, reply = other(obs[every, 1 - side])
        controls = np.empty((n, 2, 8), np.float32)
        controls[every, side], controls[every, 1 - side] = tables[0][move], tables[1][reply]
        for g in np.flatnonzero(live):
            one, match = now[g], matches[g]
            before = list(match.scores)
            match.step(controls[g])
            one.seen.append(seen[g, KEPT].astype(np.float16))
            one.move.append(move[g])
            one.part.append(part[g])
            one.touch.append(list(match.state.cars.values())[side[g]].ball_touches > 0)
            one.goal = (match.scores[side[g]] - before[side[g]]) - (match.scores[1 - side[g]] - before[1 - side[g]])
            if one.goal or len(one.move) >= rows:
                now[g] = None
                yield one


@lru_cache(4)
def opened(name, path, device):
    return C.open_bot(name, path, device)


def practise(job):
    """Worker: some matches of the bot, and its tries from the moments in them. Returns rows by kind, and per kind of moment
    how many tries there were, goals for it and against it."""
    import torch

    torch.set_num_threads(1)
    names, files, device, seed, games, steps, starts, tries, rows, most = job
    rng = np.random.default_rng([seed, 1])
    bots = [opened(name, files[name], device) for name in names]
    me, other = (Driver(bot, 10 * seed + k) for k, bot in enumerate(bots))
    tables = [bot.table for bot in bots]
    moments, *matches = own_matches(me, other, tables, games, steps, starts, rng)
    me, other = (Driver(bot, 10 * seed + 2 + k) for k, bot in enumerate(bots))
    lessons, count, learned = {kind: [] for kind in moments}, {kind: np.zeros(3, int) for kind in moments}, {}
    for one in go_on(me, other, tables, moments, tries, rows, SIDE):
        count[one.kind] += 1, one.goal > 0, one.goal < 0
        if one.goal > 0 and learned.get((one.kind, one.number), 0) < most:
            learned[one.kind, one.number] = learned.get((one.kind, one.number), 0) + 1
            lessons[one.kind].append(one.lesson())
    none = np.empty((0, len(KEPT)), np.float16), np.empty(0, np.int16)
    return {"matches": matches, **{kind: [np.concatenate(v) for v in zip(none, *some)] for kind, some in lessons.items()}}, count


def share_out(jobs, workers):
    """What practise() gives for each job. With fewer processes, if they don't all fit into the memory."""
    left, done = dict(enumerate(jobs)), {}
    for at_once in dict.fromkeys((min(workers, len(jobs)), 3, 1)):
        pool = ProcessPoolExecutor(at_once, multiprocessing.get_context("spawn"))
        try:
            running = {k: pool.submit(practise, job) for k, job in left.items()}
            for k, job in running.items():
                done[k] = job.result()
                del left[k]
                print(f"  {len(done)} of {len(jobs)} parts", flush=True)
            return [done[k] for k in range(len(jobs))]
        except Exception:  # most likely out of memory
            if at_once == 1:
                raise
            traceback.print_exc()
            print("Trying the parts that are left again, with fewer at once.", flush=True)
        finally:
            pool.shutdown(cancel_futures=True)


def shards_of(args, data, checkpoint):
    """The prepared shards that this bot has learned from."""
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    folders = [data / A.FOLDER / f"shard_{i:05d}" for i in saved.get("shards", range(args.shards))]
    if lost := [folder.name for folder in folders if not folder.exists()]:
        C.stop(f"the prepared rows of {', '.join(lost)} are missing.")
    return folders


def play_on(args, name, files, others, number):
    """The bot's own tries from the dribbles and pushes of its matches: a dictionary of the rows to learn from."""
    start = time.monotonic()
    jobs = [((name, others[k % len(others)]), files, args.device, 1000 * number + k, args.matches, args.steps or 4500, STARTS, args.tries, SECONDS * 15, MOST)
            for k in range(args.jobs)]
    C.stage(f"Round {number}: {name} plays {len(jobs) * args.matches} matches against {' and '.join(others)}, and goes on from its own dribbles")
    parts = share_out(jobs, args.workers)
    for k, other in enumerate(others):
        for kind in STARTS:
            tries, scored, against = sum(count[kind] for _, count in parts[k::len(others)])
            print(f"  {kind} against {other}: {tries:,} tries, {100 * scored / max(tries, 1):.1f} of 100 ended in a goal, "
                  f"{100 * against / max(tries, 1):.1f} in one against it", flush=True)
    rows = {f"{what}_{kind}": np.concatenate([part[kind][k] for part, _ in parts]) for kind in ("matches", *STARTS) for k, what in enumerate(("seen", "move"))}
    print("  rows to learn from: " + ", ".join(f"{len(rows[f'move_{kind}']):,} of its {kind}" for kind in (*STARTS, "matches")) + f" ({C.minutes(start)})", flush=True)
    return rows


def collect(args, data, name, files, others, number, out, before):
    """The rows of a round, in a file. number: which of ROUNDS, before: the file of the round before it."""
    def coached(kind, lessons, count):
        return dict(zip((f"seen_{kind}", f"move_{kind}"), lessons(files[name], shards_of(args, data, files[name]), count, args.device, min(COACHES, args.workers), number)))

    if "reenacted" in ROUNDS[number - 1]:
        C.stage(f"Round {number}: {name} drives moments of people's games again, {reenact.TRIES} tries at once, and the ones nearest to the player go on")
        rows = coached("reenacted", reenact.lessons, args.reenacted)
    elif "shots" in ROUNDS[number - 1]:
        C.stage(f"Round {number}: {name} takes people's shots on target again, {reenact.TRIES} times each")
        rows = coached("shots", shooting.lessons, args.shots)
        with np.load(before) as old:
            rows |= {k: old[k] for k in ("seen_matches", "move_matches")}
    elif "judged" in ROUNDS[number - 1]:
        C.stage(f"Round 2: {name} plays matches against {' and '.join(others)}, and tries {judged.TRIES} ways to go on from the moments that decided them")
        bots = {one: judged.RealNexto(files[one], args.device) if one == C.REAL else C.open_bot(one, files[one], args.device) for one in dict.fromkeys((name, *others))}
        rows = judged.lessons(bots, name, others, args.device, workers=args.workers, seed=number, count=args.duels, rows=args.steps or judged.ROWS,
                              steps=args.lessons or judged.STEPS)
    else:
        rows = play_on(args, name, files, others, number)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.with_name("partial_" + out.name)
    np.savez(scratch, **rows)
    os.replace(scratch, out)


def trained(home, args):
    """The bot that is to practise, or has: its file, and its name without the rows that it learned from."""
    kind = f"{A.NAME} {args.fix}".replace("-", " ").strip()  # in_turn.py splits at spaces, so a job says with-Nexto
    last = args.passes * A.PIECES if args.all else A.PIECES
    return home / f"checkpoint_v4_{kind.replace(' ', '-')}_{'all' if args.all else args.shards}-mean_{last}.pt", kind


def after_rounds(base, name, judges):
    """What each round makes of a bot, in order: the kind of the round, its file, its name. judges: with --judged."""
    kinds = ["practised", *["judged" if judges else "practised"] * 2]
    return [(kind, base.with_name(f"{base.stem}-{kind}-{n}_1.pt"), f"{name} practised{f' {n} times' if n > 1 else ''}{', judged' if kind == 'judged' else ''}")
            for n, kind in enumerate(kinds, 1)]


def knows_nexto(bot):
    """Did this bot, given by its file, have Nexto's play in its main training?"""
    return "with-Nexto" in bot.name


def held_in(number, bot):
    """The kinds of row in which a bot, given by its file, learns the odds that it had before the round. number: which of ROUNDS."""
    return HELD[number - 1] or ("shards",) * knows_nexto(bot)


class Mixed:
    """Batches of rows from the shards and from practice, with the shares of a round. The rows of the shards come first."""

    def __init__(self, plays, file, number, held, steps, device, seed=67):
        import torch
        from every_play import tell, unfold

        self.plays, self.steps, self.device, self.rng = plays, steps, device, np.random.default_rng(seed)
        shares, self.held = ROUNDS[number - 1], held
        saved, people = np.load(file), np.load(LESSONS)
        rows = {kind: [saved[f"{what}_{kind}"] for what in ("seen", "move")] for kind in shares if f"move_{kind}" in saved}
        for kind, k in KINDS.items():
            if kind not in shares:
                continue
            mine = people["kind"] == k
            x = tell(unfold(torch.from_numpy(people["x"][mine].astype(np.float32))).numpy(), people["pad"][mine], np.full(mine.sum(), -1), air=False)
            rows[kind] = [x[:, KEPT].astype(np.float16), people["a"][mine]]
        rows = {kind: v for kind, v in rows.items() if len(v[1])}
        self.rows = {kind: (torch.from_numpy(x).to(device), torch.from_numpy(a.astype(np.int64)).to(device)) for kind, (x, a) in rows.items()}
        plays.size = round(BATCH * shares["shards"])
        whole = sum(shares[kind] for kind in rows)
        self.count = {kind: round((BATCH - plays.size) * shares[kind] / whole) for kind in rows}
        self.count[next(iter(rows))] += BATCH - plays.size - sum(self.count.values())
        self.decks = {kind: np.empty(0, np.int64) for kind in rows}
        print("Practice rows in a batch: " + ", ".join(f"{n} of {len(rows[kind][1]):,} ({kind})" for kind, n in self.count.items()) + f". Held: {', '.join(held) or 'none'}", flush=True)

    def draw(self, kind):
        while len(self.decks[kind]) < self.count[kind]:
            self.decks[kind] = np.concatenate([self.decks[kind], self.rng.permutation(len(self.rows[kind][1]))])
        now, self.decks[kind] = np.split(self.decks[kind], [self.count[kind]])
        return now

    def __call__(self, epoch):
        import itertools
        import torch
        from every_play import unfold
        from loader import OBJ_LENGTHS, ObservationBatch

        shards = itertools.chain.from_iterable(self.plays(1000 + k) for k in itertools.count())
        shards = (batch for batch in shards if len(batch.top1) == self.plays.size)
        for batch in itertools.islice(shards, self.steps):
            some = [(kind, torch.from_numpy(self.draw(kind)).to(self.device)) for kind in self.rows]
            x = torch.cat([self.rows[kind][0][n] for kind, n in some]).float()
            move = torch.cat([self.rows[kind][1][n] for kind, n in some])
            sure = torch.zeros(len(move), TOP, device=self.device)
            sure[:, 0] = 1
            kinds = [("shards", batch.top1), *some]
            heat, held = (torch.cat([torch.full((len(n),), value(kind), device=self.device) for kind, n in kinds]) for value in (HEATS.get, self.held.__contains__))
            weight = torch.ones(len(heat), device=self.device)
            weight[:len(batch.top1)][carrying(torch.cat(batch.objects, 1))] = 0
            yield ObservationBatch(tuple(torch.cat(both) for both in zip(batch.objects, unfold(x).split(OBJ_LENGTHS, 1))), torch.cat([batch.top1, move]),
                                   torch.cat([batch.topk_ids, move[:, None].expand(-1, TOP)]), torch.cat([batch.soft_target_probs, sure]), *[None] * 5,
                                   heat=heat[:, None], held=held, weight=weight)


def learn(args, data, before, file, number, steps, out):
    """A short training that goes on from the bot's weights."""
    import torch
    from model.light import network_of
    from model.train import Optimise
    from same_training import falling

    saved = torch.load(before, map_location="cpu", weights_only=True)
    plays, held = A.Lessons(shards_of(args, data, before), args.device), held_in(number, before)
    model = network_of(saved["average"])
    model.load_state_dict(saved["average"])
    about = {k: saved[k] for k in ("tanks", "shards") if k in saved}
    Optimise(epochs=1, minibatch_size=BATCH, shards=Mixed(plays, file, number, held, steps, args.device), model=model, device=args.device, log_every=500,
             checkpoint_prefix=str(out).removesuffix("_1.pt"), label_version="v2", average=C.AVERAGE, mirror=True, muon=True,
             lr=RATE * A.RATE, rate=falling(steps * BATCH), about=about, hold=bool(held))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fix", default="", help="The name of the bot's change, as for all_improvements.py")
    p.add_argument("--all", action="store_true", help="The bot that learned from all shards")
    p.add_argument("--scores", action="store_true", help="No practice and no viewer: wait for the bot, then play its matches")
    p.add_argument("--no-viewer", action="store_true", help="End once the bot is trained, so that in_turn.py can go on with the next trial")
    p.add_argument("--judged", action="store_true", help="The other second round: it practises all that decided its matches, and a judge picks its best tries")
    p.add_argument("--duels", type=int, default=judged.MATCHES, help="With --judged: matches side by side in each process")
    p.add_argument("--reenacted", type=int, default=REENACTED, help="Rows of people's moments")
    p.add_argument("--shots", type=int, default=SHOTS, help="Shots of people that it takes again")
    p.add_argument("--jobs", type=int, default=JOBS)
    p.add_argument("--matches", type=int, default=GAMES, help="Matches side by side in each job")
    p.add_argument("--tries", type=int, default=TRIES)
    p.add_argument("--lessons", type=int, default=0, help="Steps of the training after each round and of the judge's, for testing only")
    p.add_argument("--passes", type=int, default=A.PASSES)
    p.add_argument("--shards", type=int, default=A.SHARDS)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from more_nexto import same_nexto
    from more_shards import COLLECTED
    from retrain_v4 import find_data

    C.stage("Rows the older bots learned from, repeats included")
    data = find_data()
    home = data.parent
    files, _ = line_up()
    nexto = [name for name in files if name.startswith("Nexto bot")][-1]
    base, kind = trained(home, args)
    if not base.exists():
        C.stop(f"the bot that is to practise is missing ({base.name}).")
    name = A.title(base, kind)
    files[name] = base
    if args.judged and knows_nexto(base):
        files[C.REAL] = same_nexto(Path("data") / COLLECTED[0])
    order = (1, 4, 3) if args.judged else (1, 2, 3)  # of ROUNDS
    kinds, paths, names = zip(*after_rounds(base, name, args.judged))
    alive = home / "practice.alive"
    bouts = [(nexto + C.COOL, names[-1] + C.COOL), (name + C.COOL, names[-1] + C.COOL)]

    if args.scores:
        import compare_bots
        A.wait_for(paths[-1], alive)
        files.update(zip(names, paths))
        book = C.Book(home / "all_improvements-matches.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)
        lines = [r["line"] for r in book.play(bouts, args.games)]
        C.stage("Summary")
        print("\n".join(lines), flush=True)
        return

    A.show_life(alive)
    now, last = name, None
    for n, (number, kind, path, after) in enumerate(zip(order, kinds, paths, names), 1):
        file = data / "processed/practice" / base.stem / f"{'judged' if kind == 'judged' else 'round'}_{n}.npz"
        if not path.exists():
            if not file.exists():
                others = [now] if args.judged and not knows_nexto(base) else [C.REAL if args.judged else nexto, now]
                collect(args, data, now, files, others, number, file, last)
            steps = args.lessons or STEPS[number - 1]
            C.stage(f"Round {n}: a short training, {steps:,} steps")
            learn(args, data, files[now], file, number, steps, path)
        now, last = after, file
        files[now] = path

    if args.no_viewer:
        return
    C.stage("The viewer")
    first = [x for theirs, ours in bouts for x in ("--first", ours, str(files[C.plain(ours)]), theirs, str(files[C.plain(theirs)]), "")]
    subprocess.run([sys.executable, str(HERE / "watch.py"), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
