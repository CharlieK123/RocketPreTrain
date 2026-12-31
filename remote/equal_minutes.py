"""Which of four networks is the best if each may learn for the same minutes on this card?

1 + 3 and 2 + 4 are split into an encoder, whose blocks work on all five tokens, and a decoder, in which the own car's token asks for what it needs to pick the
move. The blocks of a decoder share one set of keys and values. In EiT-3 and EiT-4 all 3 or 4 blocks work on all tokens. All four get the same numbers in the
same tokens and learn by the same recipe.

They learn on our own kernels in float16 (model/card.py) from batches that cost almost nothing (stream.py). First the card shows how fast it learns with each
network. Then each gets as many batches as it can learn in --minutes, so a fast one sees more plays. They come in the same order for all. After that everyone
plays everyone, by the network alone at temperature 0.5 (quick_matches.py). Then all of it once more from other weights and with the plays in another order, and
all eight bots play each other. How far apart two trainings of the same network end up says how far apart two networks have to be to count as different.

Before anything counts, two things are checked. The matches: in the beginning of a real match our kernels have to pick the moves that PyTorch would, or PyTorch plays
instead of them, and then bots of earlier tests play each other again, and each of these matches has to end as it did the usual way. If they don't, the four networks
play each other the usual way, which takes minutes for each match. And the learning: each network learns the same few batches as usual and on our kernels. After two
steps ours may be at most twice as far from exact ones, which the processor works out, as the usual ones are, and the loss after 120 has to be the same. If it isn't
so, our kernels get their batches as in job 053, and if they still learn something else, all four learn the usual way.

It can be closed at any time. Finished trainings and matches stay, a training that was under way begins again. If all trainings are there, only the matches are played.

    python remote/equal_minutes.py
"""
import argparse
import contextlib
import dataclasses
import gc
import io
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent), str(HERE)) if p not in sys.path]

FOUR = "1 + 3", "2 + 4", "EiT-3", "EiT-4"
EARLIER = "1-and-3", "2-and-4", "EiT-with-3-blocks", "EiT-with-4-blocks"  # what they are called in the checkpoints of ffn_test.py
APART = .4  # goals a game. Networks that are closer than this can't be told apart by two trainings each, because one training can be off by 0.2 to 0.3
CARS = 64, 1024, 4096  # moves in one go, for the playing speed
WAYS = {"recorded": "Our kernels with recorded batches", "kernels": "Our kernels"}  # to learn fast. The second ones get their batches as they always came
FEW, SAME = 120, .02  # batches after which the loss has to be the same as with usual training, as far as rounding may take it
TWICE = 2  # so many times as far off as usual two steps on our kernels may be


def standings(played):
    """played: the goals a game that the first bot scored more, by pair of bots (network, training). Returns the networks from the best to the worst, by pair of
    networks the goals a game that the first scored more, by network that against all others together, and how much one training more or less changes a bot, if it's
    known."""
    import numpy as np

    bots = sorted({bot for pair in played for bot in pair})
    gap = {pair[::sign]: sign * more for pair, more in played.items() for sign in (1, -1)}
    names = list(dict.fromkeys(name for name, _ in bots))
    direct = {(a, b): float(np.mean([gap[x, y] for x, y in gap if (x[0], y[0]) == (a, b)])) for a in names for b in names if a != b}
    total = {a: float(np.mean([direct[a, b] for b in names if b != a])) for a in names}
    strength = {bot: sum(met := [more for (one, _), more in gap.items() if one == bot]) / (len(met) + 1) for bot in bots}  # next to all in its matches, itself too
    both = [[strength[bot] for bot in bots if bot[0] == name] for name in names]
    chance = float(np.mean([np.var(some, ddof=1) for some in both]) ** .5) if min(map(len, both)) > 1 else None
    return sorted(names, key=total.get, reverse=True), direct, total, chance


def near_enough(kind, off):
    """Says how far two steps end up from exact ones, and returns whether ours are near enough. off: works that out for the usual steps and for those on our
    kernels, each for the slopes and for the weights. If it can't, that says nothing about our kernels, and the loss after more steps has to decide."""
    from side_by_side import said

    try:
        usually, ours = off(kind)
        if not all(map(math.isfinite, usually)):
            raise ValueError("the usual ones aren't numbers")
    except Exception as error:
        print(f"{kind}: two steps can't be compared with exact ones here: {said(error)}", flush=True)
        return True
    print("{}: two steps are off by {:.2%} in the slopes and {:.2%} in the weights as usual, {:.2%} and {:.2%} on our kernels".format(kind, *usually, *ours), flush=True)
    if not all(one <= TWICE * other for one, other in zip(ours, usually)):
        return False
    if any(one > other for one, other in zip(ours, usually)):
        print(f"{kind}: ours are further off than the usual ones, but not twice as far, so our kernels stay", flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=float, default=10, help="that each training lasts")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--steps", type=int, default=0, help="Batches for each training, whatever the minutes. For testing only")
    p.add_argument("--match-steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", choices=WAYS, help=argparse.SUPPRESS)  # only whether they can learn this way here, and how fast. This script starts itself with it
    args = p.parse_args()

    import numpy as np
    import torch
    import all_improvements as A
    import clean_shards as C
    import compare_bots
    from every_play import Plays
    from ffn_test import ROOM, UNSEEN
    from model.entity import network
    from model.train import Optimise
    from prepare_shards import FOLDER
    from quick_matches import PLAIN, RECORDED, Book, far_off, picker, proven
    from retrain_v4 import find_data
    from same_training import falling
    from side_by_side import NETWORKS, said
    from stream import Stream

    if not args.check:
        C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data, clock, cuda = find_data(), time.perf_counter, args.device == "cuda"
    home, free = data.parent, shutil.disk_usage(data).free
    big = home / f"checkpoint_v4_{A.NAME.replace(' ', '-')}-with-Nexto-plain_all-mean_{A.PASSES * A.PIECES}.pt"
    if not big.exists():
        C.stop(f"the big run bot is missing ({big.name}).")
    if not args.check:
        print(f"{free / 1e9:.0f} GB of the disk are free. This needs about 1.", flush=True)
    if free < ROOM:
        C.stop(f"it needs {ROOM / 1e9:.0f} GB, to be safe.")
    big = torch.load(big, map_location="cpu", weights_only=True)
    about = {"tanks": big["tanks"], "shards": big["shards"]}  # the small network that draws the next full tank is the same for all
    few, warm, stretch = (args.steps, 1, 1) if args.steps else (FEW, 40, 350)  # batches. The next plays are brought to the card every 340

    def path(kind, turn):
        return home / f"checkpoint_equal-minutes_{args.minutes:g}_{kind.replace(' + ', '-and-')}_{turn}-mean_1.pt"

    notes, known = home / f"equal_minutes_{args.minutes:g}-notes.json", {"losses": {}, "minutes": {}}  # and once they are known: fast, learns, plays

    def read():
        if notes.exists():
            known.update(json.loads(notes.read_text()))

    def note(**new):
        known.update(new)
        notes.write_text(json.dumps(known, indent=1))

    turns = range(1, args.rounds + 1)
    bots = {(kind, turn): path(kind, turn) for turn in turns for kind in FOUR}  # and as training 0 those of earlier tests
    steps = args.match_steps or compare_bots.STEPS
    book = Book(home / "equal_minutes-repaired-matches.json", bots, args.device, args.workers, steps)

    def named(bot):
        kind, turn = bot
        return f"{kind} (training {turn})" if turn else f"{kind} (earlier test)"

    def matches(pairs, before={}):
        """The goals of both bots in each game of these quick matches. before: the goals a game that the first bot of some pairs scored more the usual way."""
        gc.collect(), torch.cuda.empty_cache()  # the processes that play need the room
        def tell(pair, goals):
            won, lost = ((goals[:, k] > goals[:, 1 - k]).sum() for k in (0, 1))
            print(f"  {named(pair[0])} v {named(pair[1])}: won {won}, drew {len(goals) - won - lost}, lost {lost}, {(goals[:, 0] - goals[:, 1]).mean():+.2f} goals a game, "
                  + (f"{before[pair]:+.2f} the usual way, " if pair in before else "") + f"{goals.sum(1).mean():.1f} in all, after {(clock() - start) / 60:.1f} minutes", flush=True)
        start = clock()
        return {pair: goals for pair, (goals, _) in zip(pairs, book.play(pairs, args.games, tell))}

    def earlier():
        """The matches that bots of earlier tests played the usual way, if both are still here: the goals a game that the first of them scored more."""
        file, called, found = home / "five_tokens-matches.json", dict(zip(EARLIER, FOUR)), {}
        for key, match in (json.loads(file.read_text()) if file.exists() else {}).items():
            *names, games, length = key.split(" | ")
            kinds = [re.fullmatch(rf"checkpoint_five-tokens_(.+)_1-mean_8\.pt{re.escape(C.COOL)}", name) for name in names]
            files = [home / name.removesuffix(C.COOL) for name in names]
            if (games, length) == (str(args.games), str(steps)) and all(kinds) and all(file.exists() for file in files):
                pair = tuple((called.get(kind[1], kind[1].replace("-", " ")), 0) for kind in kinds)
                bots.update(zip(pair, files))
                found[pair] = -match["goals"]
        return found

    def as_before(usual):
        """Whether these matches end again as they did the usual way, first those of the four networks and then the others."""
        done = []
        for ours in True, False:
            some = [pair for pair in usual if all(kind in FOUR for kind, _ in pair) == ours]
            for pair, goals in matches(some, usual).items():
                more = goals[:, 0] - goals[:, 1]
                done.append((usual[pair], more.mean(), (2 * more.var() / len(more)) ** .5))
            if some:
                far, fits = far_off(done)
                print(f"{len(done)} matches are {np.mean(np.square(far)) ** .5:.1f} times as far from the usual ones as chance makes it, the furthest {max(map(abs, far)):.1f} times. "
                      + ("That fits." if fits else "That isn't chance."), flush=True)
                if not fits:
                    return False
        return True

    def right_way():
        """The fastest way in which quick matches are right on this card, or nothing, and in which ways our kernels pick the moves that PyTorch would."""
        C.stage("Are quick matches right on this card? That takes about 10 minutes")
        usual, ways = earlier(), []
        if cuda:
            try:
                ways = proven({named(bot): file for bot, file in bots.items() if file.exists()}, args.games, args.workers, min(300, steps))
                print("Our kernels pick the moves that PyTorch would." if RECORDED in ways else "Our kernels pick the moves that PyTorch would only if each job is started on its own."
                      if ways else "Our kernels don't pick the moves that PyTorch would, so they don't play here.", flush=True)
            except Exception as error:
                print(f"Our kernels don't play here: {said(error)}", flush=True)
        if not usual:
            print("No bots of an earlier test are here to compare the matches with.")
        for book.way in [*ways[:1], PLAIN]:
            try:
                if as_before(usual):
                    print(f"The matches are played with {book.way}.", flush=True)
                    return dict(way=book.way, proven=ways)
                why = "they don't end as the usual ones did"
            except Exception as error:
                why = said(error)
            print(f"Quick matches with {book.way} don't count: {why}", flush=True)
        test = subprocess.run([sys.executable, str(HERE / "test_many_matches.py")], capture_output=True, encoding="utf-8", errors="replace")
        print(f"The simulator of the quick matches {'does what the usual one does' if not test.returncode else 'does something else than the usual one'} on this computer.\n"
              "So the four networks play each other the usual way, about 8 minutes for a match. The first table comes after about 50.", flush=True)
        return dict(way=None, proven=ways)

    def met(turn):
        """The goals a game that the first bot of each pair scored more, in all matches up to this round. The usual way only bots of the same round meet."""
        if known["quick"]["way"]:
            book.way = known["quick"]["way"]
            some = [(kind, n) for n in range(1, turn + 1) for kind in FOUR]
            return {pair: float((goals[:, 0] - goals[:, 1]).mean()) for pair, goals in matches(list(itertools.combinations(some, 2))).items()}
        slow = C.Book(home / "equal_minutes-usual-matches.json", {named(bot): file for bot, file in bots.items()}, args.device, steps, args.workers)
        pairs = [((a, n), (b, n)) for n in range(1, turn + 1) for a, b in itertools.combinations(FOUR, 2)]
        return {pair: -slow.play([tuple(named(bot) + C.COOL for bot in pair)], args.games)[0]["goals"] for pair in pairs}

    read()
    if not args.check and "learns" not in known:
        C.stage(f"Do they learn the same on our kernels as usual, and how fast? The loss after {few} batches")
        for way, what in WAYS.items():
            job = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--check", way], stderr=subprocess.PIPE, encoding="utf-8", errors="replace")  # a kernel that fails spoils the card for its process
            read()
            if "learns" in known:
                break
            print(f"{what} don't work here: {(job.stderr.strip() or f'exit code {job.returncode}').splitlines()[-1]}", flush=True)
        else:
            print("So all four learn the usual way, which gives them less than half as many plays in the same minutes.", flush=True)
    if learning := args.check or "learns" not in known or not all(file.exists() and file.name in known["losses"] for file in bots.values()):
        if not args.check:
            C.stage("Kick-offs: the run-ups that win the ball drive against each other in the simulator")
        folders, new_games = [data / FOLDER / f"shard_{i:05d}" for i in big["shards"]], [data / FOLDER / f"shard_{A.SHARDS:05d}"]
        plays = A.Lessons(folders, args.device, min(A.MORE_KICK_OFFS, args.steps * A.BATCH or A.MORE_KICK_OFFS), A.NEXTO, plain=True)
        check, unseen = Plays(new_games, best=True, plans=(True, False), air=False, device=args.device), A.NextoPlay("validation", plays, A.BATCH, plain=True)
        usual = A.some_rows(plays, args.device).cpu()

    def train(kind, turn, count, to, fast, watched=None, device=args.device):
        """fast: one of WAYS, or nothing. watched: a short try, and what its batches go through on their way."""
        torch.manual_seed(66 + turn)
        gc.collect(), torch.cuda.empty_cache()
        batches = Stream(plays, turn, fast in ("recorded", True))  # True: in notes from before there were two ways
        with contextlib.redirect_stdout(io.StringIO() if watched else sys.stdout):
            Optimise(epochs=1, minibatch_size=A.BATCH, shards=lambda epoch: (watched or iter)(batches(count)), model=network(**NETWORKS[kind]).scale_to(usual), device=device,
                     log_every=max(1, count // 5), checkpoint_prefix=str(to), label_version="v2", average=C.AVERAGE, muon=True, lr=A.RATE, rate=falling(count * A.BATCH), about=about,
                     card=fast and cuda and {"half": torch.float16})

    def off(kind):
        """How far two steps end up from exact ones, as usual and in the way that is checked: the slopes, and what became of the weights. As a share of the exact
        ones, for the weight of the network where that is largest. The exact ones are PyTorch's on the processor, in full precision."""
        torch.manual_seed(66)
        start = {name: w.detach() for name, w in network(**NETWORKS[kind]).scale_to(usual).named_parameters()}
        names = sorted(start, key=lambda name: start[name].ndim != 2)  # as the optimiser has them

        def after_two(*how):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                train(kind, 0, 2, f"{tmp}/try", *how)
                bot = torch.load(f"{tmp}/try_1.pt", map_location="cpu", weights_only=True)
            return [bot["optimizer"]["state"][k]["mean"] for k in range(len(names))], [bot["model"][name] - start[name] for name in names]

        def to_processor(batches):
            for batch in batches:
                yield dataclasses.replace(batch, objects=[v.cpu() for v in batch.objects], **{name: getattr(batch, name).cpu() for name in ("top1", "topk_ids", "topk_probs")})
        exact = after_two("", to_processor, "cpu")
        return [[torch.stack([(a - b).norm() / b.norm().clamp_min(1e-12) for a, b in zip(*both)]).max().item() for both in zip(after_two(way, iter), exact)] for way in ("", args.check)]

    def after_a_few(kind, fast):
        """The loss on unseen plays after a short training."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            train(kind, 0, few, f"{tmp}/try", fast, iter)
            return A.foresight(Path(tmp) / "try_1.pt", itertools.islice(check(0), 16))[1][0]

    def learns(kind, fast):
        """How many rows a second it learns, in the faster of two stretches."""
        marks = []

        def watched(batches):
            for k, batch in enumerate(batches):
                if k in (warm, warm + stretch):
                    mark()
                yield batch
            mark()

        def mark():
            if cuda:
                torch.cuda.synchronize()
            marks.append(clock())
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            train(kind, 0, warm + 2 * stretch, f"{tmp}/try", fast, watched)
        return A.BATCH * stretch / min(np.diff(marks))

    def moves(kind, fast):
        """How many moves a second it plays with so many cars at once, the fastest of four tries each."""
        net, out = network(**NETWORKS[kind]).scale_to(usual).to(args.device).eval(), []
        for cars in CARS:
            pick, rows, tries = picker(net, cars, args.device, RECORDED if fast else PLAIN), usual[:cars].to(args.device), []
            for _ in range(5):
                start, calls = clock(), 0
                while not calls or clock() - start < .2 * cuda:
                    pick(rows).cpu()
                    calls += 1
                tries.append(calls * cars / (clock() - start))
            out.append(max(tries[1:]))
        return out

    def measure(fast):
        found = [(learns(kind, fast), moves(kind, fast)) for _ in range(2) for kind in FOUR]  # twice, because the card can be a fifth slower for a minute
        found = {kind: (first, second, list(map(max, one, other))) for kind, (first, one), (second, other) in zip(FOUR, found, found[len(FOUR):])}
        for kind, (first, second, _) in found.items():
            print(f"{kind}: learns {first:,.0f} and {second:,.0f} rows a second", flush=True)
        note(fast=fast, learns={kind: max(first, second) for kind, (first, second, _) in found.items()}, plays={kind: speeds for kind, (*_, speeds) in found.items()})

    if args.check:
        try:
            for kind in FOUR:
                if not near_enough(kind, off):
                    sys.exit(f"{kind} takes other steps on them, more than twice as far off as usual.")
                usually, ours = after_a_few(kind, ""), after_a_few(kind, args.check)
                print(f"{kind}: the loss is {usually:.4f} as usual, {ours:.4f} on our kernels", flush=True)
                if not abs(ours - usually) < SAME:
                    sys.exit(f"{kind} learns something else on them.")
            return measure(args.check)
        except Exception as error:
            sys.exit(said(error))
    if learning:
        print(f"{plays.rows:,} best plays from {len(folders)} shards and {plays.nexto.rows:,} rows of Nexto's own play. A quarter of each batch is Nexto's.", flush=True)
    if "learns" not in known:
        C.stage("How fast this card learns and plays with each of them the usual way")
        measure("")
    count = {kind: args.steps or round(args.minutes * 60 * known["learns"][kind] / A.BATCH) for kind in FOUR}

    print("\nEach network learns for {:g} minutes: {}.".format(args.minutes, ", ".join(f"{kind} {n * A.BATCH / 1e6:.0f}M rows" for kind, n in count.items())))
    left = 10 * ("quick" not in known)  # that the check of the matches takes
    for turn in turns:
        left += sum(not path(kind, turn).exists() for kind in FOUR) * (args.minutes + .7) + .5 * (math.comb(4 * turn, 2) - math.comb(4 * turn - 4, 2))
        print(f"  round {turn}, trainings and matches: done after about {left:.0f} minutes, if quick matches are right here")
    print("Close this window whenever you like. What is finished stays, and the next double-click goes on.", flush=True)

    def report(turn, played):
        rank, direct, total, chance = standings(played)
        C.stage(f"Result after round {turn}: {args.minutes:g} minutes of learning for each network, {turn} training{'s' * (turn > 1)} of each")
        print("Goals a game that each scored more than the others:\n" + f"{'':10}" + "".join(f"{f'v {kind}':>10}" for kind in rank) + f"{'all':>10}")
        for a in rank:
            print(f"{a:10}" + "".join(f"{f'{direct[a, b]:+.2f}' if a != b else '':>10}" for b in rank) + f"{total[a]:>+10.2f}")
        apart = max(APART, 2 * (chance or 0))
        print(f"\n{'':8}{'learned':>10}{'':8}{'loss in unseen games':>22}{'learns rows':>13}{'plays moves a second with':>29}\n"
              f"{'':8}{'rows':>10}{'minutes':>8}{'people':>12}{'Nexto':>10}{'a second':>13}{f'{CARS[0]} cars':>11}" + "".join(f"{cars:>12,}" for cars in CARS[1:]))
        for kind in rank:
            names = [path(kind, n).name for n in range(1, turn + 1)]
            people, nexto = np.mean([[loss for loss, _ in known["losses"][name]] for name in names], 0)
            took = [known["minutes"][name] for name in names if name in known["minutes"]]  # unknown if the window was closed right after a training
            print(f"{kind:8}{f'{count[kind] * A.BATCH / 1e6:.1f}M':>10}{f'{np.mean(took):.1f}' if took else '?':>8}{people:>12.4f}{nexto:>10.4f}{known['learns'][kind]:>13,.0f}{known['plays'][kind][0]:>11,.0f}"
                  + "".join(f"{speed:>12,.0f}" for speed in known["plays"][kind][1:]))
        if not known["fast"]:
            print("They learned the usual way, not on our kernels.")
        elif cuda and RECORDED not in known["quick"]["proven"]:
            print("The moves a second are those of our kernels recorded in one job, which don't pick the right moves here. So they don't count until that is repaired.")
        if not known["quick"]["way"]:
            print("They played each other the usual way, and only bots of the same round met.")
        if chance is not None:
            print(f"\nOne training more or less changes a bot by about {chance:.2f} goals.", end="")
        level = [kind for kind in rank if total[rank[0]] - total[kind] < apart]
        fastest = [max(level, key=how) for how in (known["learns"].get, lambda kind: known["plays"][kind][-1])]
        print(f"\nNetworks less than {apart:.2f} goals apart count as equal. Level with the best: {', '.join(level)}.\nOf these {fastest[0]} learns fastest and {fastest[1]} plays fastest.", flush=True)

    why = ""  # the matches stopped
    for turn in turns:
        for kind in FOUR:
            to = path(kind, turn)
            if not to.exists():
                C.stage(f"Training: {kind}, round {turn}, about {args.minutes:g} minutes")
                start = clock()
                train(kind, turn, count[kind], str(to).removesuffix("_1.pt"), known["fast"])
                note(minutes={**known["minutes"], to.name: (clock() - start) / 60})
                print(f"{kind}, round {turn}: learned {count[kind] * A.BATCH / 1e6:.1f}M rows in {known['minutes'][to.name]:.1f} minutes", flush=True)
            if to.name not in known["losses"]:
                losses = [A.foresight(to, itertools.islice(rows(0), many))[1][:2] for rows, many in ((check, UNSEEN), (unseen, UNSEEN // 4))]  # after the first touch
                note(losses={**known["losses"], to.name: losses})
                print("Loss in games that no bot learned from: people's {:.4f}, Nexto's {:.4f}".format(*(loss for loss, _ in known["losses"][to.name])), flush=True)
        if not why:
            if "quick" not in known:
                note(quick=right_way())
            C.stage("Matches, everyone against everyone")
            try:
                played = met(turn)
            except Exception as error:
                why = said(error)
                print(f"The matches stopped: {why}", flush=True)
            else:
                report(turn, played)
    if why:
        C.stop("the trainings are done, but not all matches.")


if __name__ == "__main__":
    main()
