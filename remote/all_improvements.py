"""One bot with every improvement that has held so far, taught as much as the last one, against the longest trained Nexto bot.

It sees the same ten shards and as many rows as "no spin on time 39M rows" of job 012: the best quarter of the plays,
STEPS steps of 2,048 rows, the same network, and the running mean of its weights plays. What is new won its matches with
small bots, each in at least two trainings:

  labels      jumps and flips are pressed in the row where the car's body shows them (on_time.py)
  flips       those at the ball are also shown at their exact moment, found by playing them again in the simulator (flips.py)
  kick-offs   in place of the replays' own, the run-ups of people that win the ball, driven again in the simulator
              (learned_kick_offs.py)
  the ball    the network is given where the ball is going, how the moment looks from the field, and what is near it
              magnified (model/sight.py)
  boost       in training the bot is told which full tank the person picks up within the next 3 seconds. That is only
              known from later rows. So in play a small network draws what a person would now go for, taught by the same
              ten shards (tanks.py)
  optimiser   Muon with a falling rate, which learns more from the same rows (model/muon.py)

None of it is a rule for what to do in a match. The viewer opens as soon as the bot is trained. With --scores, for a
second window, this waits for the training and then plays the matches: against its predecessor and the Nexto bot by the
network alone, one draw from its odds 15 times a second, which is the score that counts, once with our kick-off
recordings and flick rule on both sides, and once more against its predecessor asked about the field's mirror image too.

Every quarter of the training leaves a checkpoint. It can be stopped at any time: run again, it goes on after the last
one, and plays no match twice. Nothing is downloaded. Of its own checkpoints it deletes those in the middle.

With --all it learns from every shard that is here but one, PASSES times over their best plays, in the same way. That
takes a night. It leaves a checkpoint every quarter of a pass and keeps those after each pass, and the second window
plays each of them against the best ten-shard bot. So the night shows whether the bot still gets better. --watch shows these
matches beside the training, on the processor. It opens with a network of another size or kind as it is now, the newest
quarter, against the finished big run bot.
In matches it's called the big run bot, and the ten-shard bot the current best.

With --nexto a quarter of every batch are rows of Nexto's own play, those that the Nexto bot learned from (nexto_bc.py) and
more of the kind if more_nexto.py has collected them. On the ten shards the number of steps stays the same, so it sees a
quarter fewer rows of people. With --all it still sees all their best plays PASSES times, so the night gets a third longer.
The bot has a name of its own, " with Nexto". A bot that sees the same rows more than about 12 times learns them by heart.
So a night begins with more_nexto.py (--more 0 leaves that out), and after every quarter of the training this also prints
the loss on Nexto's play in matches that it hasn't seen. It must not climb. --nexto 205 takes a tenth of every batch instead.

With --plain too, the labels of those rows are what Nexto does when it sees only what our bot sees, its 12 likeliest moves
with their odds. plain_nexto.py makes them first. The bot's name ends on " with Nexto plain".

With --all, --passes 10 goes on from a bot that has finished its five passes: same shards, weights and optimiser, the
learning rate starts again at half of its first peak. Each further pass plays the bot after five passes. In the lab ten
passes beat five by 0.6 goals a game (docs/handoff/EXPERIMENTS.md).

With --quick it's a small plain network for PPO (model/quick.py) that learns the same rows in the same way, 512 wide or as
wide as the number behind it. With --all it's called the quick bot, and also plays the big run bot if that is done.

With --width 512 the network has 512 numbers per token instead of 256, so four times the weights. In the lab three times
the weights won 0.9 goals a game after five passes. It takes longer, remote/speed.py measures how much.

With --ffn own each entity has feed-forward networks of its own (ffn_of in model/modules.py), so 3.4 times the weights for
about the same sums per move. With --ffn bodies_first both cars and the ball pass a small shared one before their own. With
--ffn split they get the sum of a full shared one and a smaller one of their own, which only learns what the shared one can't,
because its size costs something in training. With --ffn first3 they have one together in the first 3 of the 8 blocks, and each
its own in the others. All go together with --width.

With --all, --scores plays a network of another size or kind after each pass against the big run bot after the same pass,
and at the end against the current best too. So if it isn't ahead after the second pass, the rest can be left out.
"""
import argparse
import gc
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

import clean_shards as C
import learned_kick_offs
import more_nexto
from equal_training import BATCH, line_up, rows_seen
from every_play import KEPT, PART, TOP, Plays, unfold
from faster import bring_triton
from plain_nexto import answers
from prepare_shards import FOLDER, free_memory
from tanks import HIT

NAME = "all improvements"
BIG, BEST = "big run bot", "current best"  # what the bots of --all and --before are called in matches
SHARDS = 10  # it learns from the first ten, as its predecessor, and is checked on the next one
STEPS, PIECES = 18948, 4  # as many steps as its predecessor. With --all PIECES are those of a pass
PASSES, FEWEST = 5, 50  # with --all. With fewer shards the night is better spent on something else
KICK_OFFS, MORE_KICK_OFFS = 130_000, 500_000  # rows of them. There are about 260,000 different ones
NEXTO = 512  # rows of every batch with --nexto, if it isn't told another number
RATE, SLOW_RATE = 2.5e-3, 3e-4  # for Muon, and for AdamW if Muon doesn't run on this PC
WIDTH = 256  # numbers per token of main.Model
ROOM_TO_GROW = 1  # GB more on the graphics card than after the first compiled network, before it stops compiling
FFNS = {"shared": "", "own": "own FFNs", "bodies": "own and common FFNs", "corrected": "low rank FFNs",
        "bodies_first": "shared MLP then own FFNs", "split": "shared plus own FFNs",
        **{f"first{n}": f"{n} shared blocks then own FFNs" for n in range(1, 8)}}  # what main.Model is told, and the name for it
QUICK, QUICK_RATE = 512, 5e-3  # width of the quick network, and Muon's rate for it
PATIENCE = 180  # seconds without a sign of life of the training after which the second window gives up
HERE = Path(__file__).resolve().parent


class Lessons(Plays):
    """The shards' best plays as the bot sees them: told of full tanks, its own turning, the clock and the score hidden. Where a
    replay's cars are still on their way to a kick-off ball, about 8% of the rows, it sees the learned kick-offs instead.
    nexto: so many rows of every batch are Nexto's own play instead. plain: with the labels of plain_nexto.py."""

    def __init__(self, folders, device, rows=KICK_OFFS, nexto=0, plain=False):
        super().__init__(folders, best=True, plans=(True, False), air=False, device=device, size=BATCH - nexto)
        driven = learned_kick_offs.rows(rows)
        n = len(driven["move"])
        sure = np.repeat(np.eye(1, TOP), n, 0)  # one move that has all the odds
        self.driven = [driven["inputs"][:, KEPT].astype(np.float16), (sure * driven["move"][:, None]).astype(np.int16), sure.astype(np.float16),
                       np.full(n, -1, np.int8), np.full(n, -1), np.full(n, .75, np.float16)]
        self.rng = np.random.default_rng(67)
        self.nexto = NextoPlay("train", self, nexto, plain) if nexto else None

    def __call__(self, epoch, begin=0):
        people = super().__call__(epoch, begin)
        if not self.nexto:
            yield from people
            return
        nexto = itertools.chain.from_iterable(map(self.nexto, self.of_nexto(epoch, begin)))
        nexto = (batch for batch in nexto if len(batch.top1) == self.nexto.size)
        yield from map(self.joined, people, nexto)

    @staticmethod
    def of_nexto(epoch, begin=0):
        """The passes over Nexto's rows that come with this one, each quarter of it with an order of its own."""
        return itertools.count(1000 * epoch + round(900 * begin))

    def joined(self, *both):
        """One batch of people's and Nexto's rows."""
        import torch
        from loader import ObservationBatch

        later = both[0].later and tuple(torch.cat((v, v.new_zeros(self.nexto.size, *v.shape[1:]))) for v in both[0].later)  # not known of Nexto
        return ObservationBatch(tuple(map(torch.cat, zip(*(b.objects for b in both)))),
                                *(torch.cat([getattr(b, name) for b in both]) for name in ("top1", "topk_ids", "topk_probs")), *[None] * 5, later=later)

    def read(self, folder, a):
        return self.kick_offs(super().read(folder, a))

    def kick_offs(self, rows):
        """Rows as read() gives them, with learned kick-offs in place of all that come before the first touch."""
        old = np.flatnonzero(rows[0][:, HIT] < .5)
        new = self.rng.integers(len(self.driven[0]), size=len(old))
        for values, driven in zip(rows, self.driven):
            values[old] = driven[new]
        if len(rows) > len(self.driven):
            rows[-1][old] = 0  # what comes after a learned kick-off's row isn't known
        return rows


class NextoPlay(Plays):
    """Batches of Nexto's own play as nexto_bc.py collected it, seen in the same way as people's. Nobody knows which full tank it
    was going for, so it is told none. lessons: gives the learned kick-offs. plain: the label isn't the move that it played,
    but the odds of all that it might play if it saw only what our bot sees."""

    def __init__(self, split, lessons, size, plain=False):
        super().__init__([], plans=False, air=False, device=lessons.device, size=size)
        from more_shards import nexto_parts

        self.lessons, self.number, self.plain = lessons, dict(nexto_parts(split)), plain
        for part in self.number:
            if plain and not (answers(part) / "complete.json").is_file():
                C.stop(f"the new labels of {part} are missing. plain_nexto.py makes them.")
            rows = len(np.load(part / "actions.npy", mmap_mode="r"))
            self.parts += [(part, a) for a in range(0, rows, PART)]
            self.rows += rows
        if not self.parts:
            C.stop(f"the rows that the Nexto bot learned from are missing (data/nexto_exact_v3/{split}).")

    def read(self, part, a):
        import torch

        def rows(path):
            return np.array(np.load(path, mmap_mode="r")[a:a + PART])

        x = rows(part / "obs.npy")
        inputs, n = x[:, KEPT], len(x)
        if not a and np.abs(unfold(torch.from_numpy(inputs[:1000].astype(np.float32))).numpy() - x[:1000]).max() > .02:
            raise ValueError(f"the rows of {part} don't have the inputs that a shard's have")
        if self.plain:
            moves, odds = (rows(answers(part) / f"{name}.npy") for name in ("moves", "odds"))
        else:
            moves, odds = np.repeat(rows(part / "actions.npy")[:, None], TOP, 1), np.repeat(np.eye(1, TOP), n, 0)  # one move that has all the odds
        return self.lessons.kick_offs([inputs, self.number[part][moves].astype(np.int16), odds.astype(np.float16), np.full(n, -1, np.int8), np.full(n, -1),
                                       np.full(n, .75, np.float16)])


def lessons(plays, steps, pieces=1):
    """So many batches for each epoch, whatever the number of plays: pass after pass, each in an order of its own.
    pieces: so many epochs share a pass, each with the plays that the ones before haven't shown."""
    def batches(epoch):
        turn, piece = divmod(epoch, pieces)
        passes = (plays(100 * turn + k, 0 if k else piece / pieces) for k in itertools.count())
        return itertools.islice(itertools.chain.from_iterable(passes), steps)
    return batches


def some_rows(plays, device):
    """200,000 rows as the network sees them in training, a random half in the mirror, to know what is usual."""
    import torch
    from bc_loader import PAD_XY, load_action_table
    from model.mirror import Mirror

    torch.manual_seed(67)
    mirror = Mirror(load_action_table(), PAD_XY, device)
    return torch.cat([torch.cat(mirror(b.objects, b.topk_ids, b.soft_target_probs)[0], 1) for b in itertools.islice(plays(0), 100)])


def new_network(plays, device, quick=0, width=WIDTH, ffn="shared"):
    """The network before its training."""
    from main import Model
    from model.quick import Quick

    rows = some_rows(plays, device)
    return (Quick(quick) if quick else Model(sight=True, fine=True, width=width, ffn=ffn)).to(device).scale_to(rows)


def foresight(path, batches):
    """How well a bot foresees what people do, in rows before the first touch of a kick-off ball and in those after it."""
    import torch
    from first_touch import losses
    from model.light import network_of

    batches = list(batches)
    weights = torch.load(path, map_location="cpu", weights_only=True)["average"]
    model = network_of(weights)
    model.load_state_dict(weights)
    return losses(model.to(batches[0].top1.device).eval(), batches)


def own_parts(path, batches):
    """What a line of the log says about a network with SplitFFN: how much each own part adds next to the shared one."""
    import torch
    from model.light import network_of

    weights = torch.load(path, map_location="cpu", weights_only=True)["average"]
    model, sizes = network_of(weights), []
    model.load_state_dict(weights)
    with torch.no_grad():
        for batch in batches:
            model.to(batch.top1.device).train()(*batch.objects)
            sizes.append(torch.stack([block.fwd.size for block in model.transformer.blocks]).cpu())
    sizes = torch.stack(sizes).mean(0).sqrt()  # [blocks, 3]
    return ("The own part next to the shared one: " + ", ".join(f"{name} {part:.0%}" for name, part in zip(("own car", "other car", "ball"), sizes.mean(0).tolist()))
            + f", from {sizes.mean(1).min():.0%} to {sizes.mean(1).max():.0%} in the blocks.")


def try_out(train, plays, muon, steps):
    """The first steps, saved and loaded again. Returns the seconds a step takes, from the second half of them: the first ones
    on a graphics card take longer, above all with a network that is compiled."""
    import torch
    from model.light import network_of

    batches, clock = list(itertools.islice(plays(0), steps)), []
    half = len(batches) // 2

    def timed(epoch):
        for batch in batches:
            clock.append(time.perf_counter())
            yield batch
        clock.append(time.perf_counter())

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        train(1, timed, f"{tmp}/try", muon, log_every=max(1, half))  # it waits for the graphics card whenever it logs
        saved = torch.load(f"{tmp}/try_1.pt", map_location="cpu", weights_only=True)
    for weights in saved["model"], saved["average"]:
        network_of(weights).load_state_dict(weights)
        if not all(torch.isfinite(v).all() for v in weights.values()):
            raise FloatingPointError("the short training test gave weights that aren't numbers")
    return (clock[-1] - clock[half]) / (len(batches) - half)


def compiled(args):
    """How the network is compiled for the training: 1.3 times as fast on the PC's RTX 3060, with the same loss (remote/faster.py)."""
    if args.device != "cuda" or args.ffn == "split":
        return False
    try:
        missing = bring_triton()
    except Exception as error:
        missing = f"triton can't be fetched: {error!r}"
    if missing:
        print(f"The network isn't compiled, so the training takes longer: {missing}", flush=True)
    return False if missing else "reduce-overhead"


def in_use():
    """GB of the graphics card's memory that this program can't give back right now."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cuda.memory_reserved() / 1e9


def ready(args, data, last):
    """The shards that it learns from, prepared. A training that goes on keeps those that it began with."""
    wanted = [] if args.all else ["--only", *map(str, range(args.shards + 1))]
    failed = subprocess.run([sys.executable, str(HERE / "prepare_shards.py"), "--device", args.device, *wanted]).returncode
    if not args.all:
        if failed:
            C.stop("not all of the shards could be prepared. A double-click tries it again.")
        return list(range(args.shards))
    there = sorted(int(f.name[6:]) for f in (data / FOLDER).glob("shard_*[0-9]"))
    shards = last.get("shards") or [i for i in there if i != args.shards]
    if args.shards not in there or len(shards) < args.fewest:
        C.stop(f"{len(there)} shards are ready. It needs {args.fewest} to learn from, and shard {args.shards} to check it.")
    return shards


def train(args, data, prefix, paths):
    """From the shards to the last of the checkpoints."""
    import torch
    from model.train import Optimise
    from same_training import falling
    from tanks import STEPS as TANK_STEPS, Trips, learn

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    print(f"{free_memory() / 1e9:.0f} GB of memory and {shutil.disk_usage(data).free / 1e9:.0f} GB of the disk are free. {'A shard that has to be prepared takes 0.3 GB' if args.all else 'This needs about 4 GB'} of it.\n"
          + (f"{'The big run took about 8 hours, remote/speed.py measures how long this network takes.' if args.size else 'It takes about 8 hours once they are prepared.'} To stop, close the windows: the next double-click goes on, at most half an hour further back." if args.all
             else "It takes about 35 minutes, then the viewer opens by itself."), flush=True)
    fast = compiled(args)  # before PyTorch compiles anything, because it looks for triton only once
    done = max((n for n, path in enumerate(paths, 1) if path.exists()), default=0)
    last = torch.load(paths[done - 1], map_location="cpu", weights_only=True) if done else {}

    shards = ready(args, data, last)
    folders, new_games = [data / FOLDER / f"shard_{i:05d}" for i in shards], [data / FOLDER / f"shard_{args.shards:05d}"]
    steps = args.lessons or (args.passes * Plays(folders, best=True).rows // (BATCH - args.nexto) if args.all else STEPS)
    C.stage("Kick-offs: the run-ups that win the ball drive against each other in the simulator")
    plays = Lessons(folders, args.device, min(MORE_KICK_OFFS if args.all else KICK_OFFS, steps * BATCH), args.nexto, args.plain)
    print(f"{plays.rows:,} best plays from {len(folders)} shards.", flush=True)
    if args.nexto:
        unseen = NextoPlay("validation", plays, BATCH, args.plain)
        print(f"{plays.nexto.rows:,} rows of Nexto's own play, {args.nexto} in every batch of {BATCH:,}. It sees each about {steps * args.nexto / plays.nexto.rows:.1f} times.", flush=True)
    if last:
        tanks, muon = last["tanks"], "matrices" in last["optimizer"]["param_groups"][0]
    else:
        C.stage("Full boost tanks: a small network learns when people go for one")
        net = learn(Trips(folders, args.device), Trips(new_games, args.device), args.device, min(TANK_STEPS, steps))
        tanks, muon = {name: v.cpu() for name, v in net.state_dict().items()}, True

    held = []

    def run(epochs, batches, to, muon, go_on=None, log_every=1000):
        nonlocal fast
        Optimise(epochs=epochs, minibatch_size=BATCH, shards=batches, model=new_network(plays, args.device, args.quick, args.width, args.ffn), device=args.device, log_every=log_every,
                 checkpoint_prefix=str(to), label_version="v2", average=C.AVERAGE, mirror=True, go_on=go_on, muon=muon, compile_model=fast,
                 lr=(QUICK_RATE if args.quick else RATE) if muon else SLOW_RATE, rate=falling(steps * BATCH), about={"tanks": tanks, **({"shards": shards} if args.all else {})})
        if fast:  # every piece compiles a network anew. If the ones before it stayed on the card, a long training would end in the night
            held.append(in_use())
            if held[-1] > held[0] + ROOM_TO_GROW:
                print(f"Compiled networks stay in the graphics card's memory, {held[-1]:.1f} GB by now, so it goes on without compiling and takes longer.", flush=True)
                torch.compiler.reset()
                fast = False

    C.stage("Short training test")
    few = min(40, steps)
    try:
        try:
            left = 3 if fast else 1
            while left:
                was = fast
                took = try_out(run, plays, muon, few)
                left = 1 if was and not fast else left - 1
            if fast:
                print(f"The compiled network runs. Memory of the graphics card after each of three: {', '.join(f'{gb:.1f}' for gb in held)} GB.", flush=True)
        except Exception:
            if not fast:
                raise
            traceback.print_exc()
            print("The compiled network doesn't run here, so the training goes on without that and takes longer.", flush=True)
            fast = False
            took = try_out(run, plays, muon, few)
    except Exception:
        if done:
            raise
        traceback.print_exc()
        print("Muon doesn't run here, so the training goes on with AdamW, as before.", flush=True)
        muon = False
        took = try_out(run, plays, muon, few)
    size = steps // len(paths)
    C.stage(f"Training: {NAME}, {steps:,} steps of {BATCH:,} rows, about {(len(paths) - done) * size * took / 60:.0f} minutes")
    check = Plays(new_games, best=True, plans=(True, False), air=False, device=args.device)
    for n in range(done, len(paths)):
        start = time.monotonic()
        run(n + 1, lessons(plays, size, PIECES if args.all else 1), prefix, muon, go_on=paths[n - 1] if n else None)
        (kick_offs, *_), (loss, same, _) = foresight(paths[n], itertools.islice(check(0), 64))
        print(f"{n + 1} of {len(paths)} quarters of {'a pass' if args.all else 'the training'}, {C.minutes(start)} for this one. In games it hasn't seen: "
              f"loss {loss:.4f}, its likeliest move is the person's {same:.1%} of the time. On the way to a kick-off ball the loss is {kick_offs:.2f}. "
              f"That one may rise, because it learns other kick-offs than these." + (f" {held[-1]:.1f} GB of the graphics card are taken." if fast else ""), flush=True)
        if args.nexto:
            _, (loss, same, _) = foresight(paths[n], itertools.islice(unseen(0), 64))
            print(f"  On Nexto's play in matches that it hasn't seen: loss {loss:.4f}, its likeliest move is Nexto's {same:.1%} of the time.", flush=True)
        if args.ffn == "split":
            print("  " + own_parts(paths[n], itertools.islice(check(0), 8)), flush=True)
        tidy(paths[:n], args.all)


def tidy(paths, all_shards):
    """Removes the checkpoints before the newest one, apart from the last of each pass of --all."""
    for n, path in enumerate(paths, 1):
        if not all_shards or n % PIECES:
            try:
                path.unlink(missing_ok=True)
            except PermissionError:  # Windows, while keep.py sends it or another window reads it. It goes after the next part
                pass


def fetch(paths):
    """A bot that has learned more elsewhere, such as on Colab, comes back through this PC's Downloads folder."""
    for path in reversed(paths):
        if path.exists():
            return
        if (there := Path.home() / "Downloads" / path.name).is_file():
            print(f"{path.name} from the Downloads folder is further than what is here, so this goes on from it.", flush=True)
            shutil.copyfile(there, path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
            return


def show_life(file):
    """Touch a file every few seconds for as long as this program runs, for the second window."""
    def beat():
        while True:
            file.touch()
            time.sleep(5)
    threading.Thread(target=beat, daemon=True).start()


def wait_for(checkpoint, alive):
    """Until the other window has got that far, or has finished. It may start later than this one."""
    if not checkpoint.exists():
        print("The training runs in the other window. The matches start by themselves. Please leave this window open.", flush=True)
    start = time.time()
    while not checkpoint.exists():
        if time.time() - max(start, alive.stat().st_mtime if alive.exists() else 0) > PATIENCE:
            C.stop("the training in the other window isn't running. The next double-click goes on where it was.")
        time.sleep(2)


def title(path, name=NAME):
    """A bot of this file by a name that says what it learned from."""
    import torch
    shards = torch.load(path, map_location="cpu", weights_only=True).get("shards")
    return f"{name}{f' {len(shards)} shards' if shards else ''} {rows_seen(path) / 1e6:.0f}M rows"


def parse(words=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="Learn from all shards but one, for a night, instead of from the first ten")
    p.add_argument("--scores", action="store_true", help="No training and no viewer: wait for the bot, then play its matches")
    p.add_argument("--watch", action="store_true", help="No training: the viewer with the bot of every pass that is done, the last one first, against the ten-shard bot. "
                   "Another size or kind of network than the big run bot's comes as it is now, and against that one")
    p.add_argument("--no-viewer", action="store_true", help="End once the bot is trained, so that in_turn.py can go on with the next trial")
    p.add_argument("--fix", default="", help="The name of a change on trial. The bot gets it too, and is compared with the ten-shard bot without the change")
    p.add_argument("--before", default="", help="The fix of the ten-shard bot that it is compared with. Without it: the one that had none")
    p.add_argument("--nexto", type=int, nargs="?", const=NEXTO, default=0, metavar="ROWS", help=f"So many rows of every batch come from Nexto's own play, {NEXTO} without a number")
    p.add_argument("--more", type=int, default=more_nexto.ROWS, metavar="ROWS", help="With --all and --nexto: so many more rows of Nexto's play are made first, once")
    p.add_argument("--plain", action="store_true", help="With --nexto: the labels are what Nexto does when it sees only what our bot sees (plain_nexto.py)")
    p.add_argument("--quick", type=int, nargs="?", const=QUICK, default=0, metavar="WIDTH", help=f"A small plain network for PPO, {QUICK} wide without a number")
    p.add_argument("--width", type=int, default=WIDTH, help="Numbers per token of the network, a multiple of 64")
    p.add_argument("--ffn", choices=FFNS, default="shared", help="Feed-forward networks of its own for each entity, or for each a part or a correction of its own")
    p.add_argument("--passes", type=int, default=PASSES, help="With --all: how many times it sees the best plays")
    p.add_argument("--fewest", type=int, default=FEWEST, help="With --all: how many shards it needs")
    p.add_argument("--shards", type=int, default=SHARDS, help="It learns from the shards before this one, or with --all from all others. This one checks it")
    p.add_argument("--lessons", type=int, default=0, help="Steps of the training, for testing only")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(words)
    if args.plain and not args.nexto:
        p.error("--plain is for --nexto")
    if args.width % 64 or args.quick and (args.width != WIDTH or FFNS[args.ffn]):
        p.error("--width is a multiple of 64, and --quick goes with neither --width nor --ffn")
    args.size = f"quick {args.quick}" if args.quick else (f"{args.width} wide " * (args.width != WIDTH) + FFNS[args.ffn]).strip()
    return args


def name_of(args):
    """The bot's name, without the size of its network."""
    return " ".join(word for word in (NAME, args.fix, "with Nexto" * bool(args.nexto), "plain" * args.plain, str(args.nexto) if args.nexto not in (0, NEXTO) else "") if word)


def checkpoints(home, name, what, count):
    return [home / f"checkpoint_v4_{name.replace(' ', '-')}_{what}-mean_{n}.pt" for n in range(1, count + 1)]


def main():
    from retrain_v4 import find_data

    args = parse()

    C.stage("Rows the older bots learned from, repeats included")
    data = find_data()
    home = data.parent
    files, _ = line_up()
    nexto = [name for name in files if name.startswith("Nexto bot")][-1]
    before = next((name for name, path in files.items() if name.startswith("no spin on time") and path.stem.endswith(f"_{C.PASSES}")), None)
    if not before:
        C.stop("the bot that this one is compared with is missing (no spin on time after 4 passes, job 007).")

    name = name_of(args)
    big = checkpoints(home, name, "all", args.passes * PIECES)
    name = f"{name} {args.size}".strip()
    called = name if not args.all else f"quick bot {args.quick}" if args.quick else f"{BIG} {args.size}".strip()
    paths = checkpoints(home, name, "all" if args.all else args.shards, args.passes * PIECES if args.all else PIECES)
    older = f"{NAME} {args.before}".strip()
    ten = checkpoints(home, older, args.shards, PIECES)[-1]
    if ten != paths[-1] and ten.exists():
        before = title(ten, BEST if args.all else older)
        files[before] = ten
    alive = home / "all_improvements.alive"

    def bouts(new):
        return [(before + C.COOL, new + C.COOL), (nexto + C.COOL, new + C.COOL), (nexto + C.FLICKS, new + C.FLICKS)]  # before v nexto: job 018

    def big_run(bot, after):
        """This bot against the big run bot after so many quarters of a pass, if it's another one and is here."""
        if not (args.all and args.size and big[after - 1].exists()):
            return []
        files[same := title(big[after - 1], BIG)] = big[after - 1]
        return [(same + C.COOL, bot + C.COOL)]

    if args.watch:
        import compare_bots
        done = [(n, paths[n - 1]) for n in range(len(paths), 0, -1) if paths[n - 1].exists()]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            matches, last = [], len(paths)
            if done and args.all and args.size:
                # A copy, since the training deletes a quarter in the middle of a pass once the next one is done, and on Windows it can't while the file is open.
                now = title(copy := Path(shutil.copy(done[0][1], tmp)), called)
                files[now] = copy
                matches = [*big_run(now, last), bouts(now)[0]]
            for n, path in done:
                if n % PIECES == 0:
                    files[new := title(path, called)] = path
                    matches += big_run(new, n) or bouts(new)[:1]
            if not matches:
                C.stop("no pass of the training is done yet.")
            book = C.Book(home / "all_improvements-matches.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)
            C.stage("The viewer")
            subprocess.run([sys.executable, str(HERE / "watch.py"), "--steps", str(args.steps), *book.menu(dict.fromkeys(matches), args.games)], check=True)
        return

    if args.scores:
        import compare_bots
        results = []
        for n in range(PIECES, len(paths) + 1, PIECES):  # after each pass, and without --all only at the end
            path = paths[n - 1]
            if not path.exists() and any(later.exists() for later in paths[n:]):
                continue  # it learned that pass elsewhere
            wait_for(path, alive)
            new, last = title(path, called), path == paths[-1]
            files[new] = path
            matches = [*bouts(new), (before + C.COOL, new + C.BOTH)] if last else bouts(new)[:1]  # a match beside it halves the speed of the training
            if args.all and n > PASSES * PIECES and (finished := paths[PASSES * PIECES - 1]).exists():  # do more passes still make it better?
                files[title(finished, called)] = finished
                matches = [(title(finished, called) + C.COOL, new + C.COOL), *(matches if last else [])]
            if same := big_run(new, n):
                matches = same + (bouts(new)[:1] if last else [])
            book = C.Book(home / "all_improvements-matches.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)
            results += [r["line"] for r in book.play(matches, args.games)]
            print("\n" + "\n".join(results), flush=True)
        C.stage("Summary")
        print("\n".join(results), flush=True)
        return

    show_life(alive)
    fetch(paths)
    if not paths[-1].exists():
        if args.all and args.nexto and args.more:
            subprocess.run([sys.executable, str(HERE / "more_nexto.py"), "--rows", str(args.more)], check=True)
        if args.plain:
            subprocess.run([sys.executable, str(HERE / "plain_nexto.py")], check=True)
        train(args, data, str(paths[-1]).removesuffix(f"_{len(paths)}.pt"), paths)
    if args.no_viewer:
        return
    C.stage("The viewer")
    new = title(paths[-1], called)
    files[new] = paths[-1]
    pairs = [*bouts(new), (nexto + C.STEADY, new + C.STEADY)]
    first = [x for theirs, ours in pairs for x in ("--first", ours, str(files[C.plain(ours)]), theirs, str(files[C.plain(theirs)]), "")]
    subprocess.run([sys.executable, str(HERE / "watch.py"), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
