"""Should each entity have a feed-forward network of its own? Bots that differ only in that, after equal training.

main.Model's transformer looks at five entities: own car, other car, ball, game and pads. Attention lets them look at
each other, then one feed-forward network (FFN) works on each of them, the same weights for all five. Here five networks
learn the same plays in the same order with the same recipe, that of the big run (all_improvements.py):

  shared FFN              as it is now, 7.1M weights
  own FFNs                five of them, 23.9M weights. Each entity still passes only one, so a move costs as many sums as now
  own and common          the same, but own car, other car and ball have a quarter of their hidden units in common, because
                          they obey the same physics. 21.8M
  shared FFN and low rank one for all, and for each entity a small correction of low rank (32 of 256). 10.4M
  shared FFN 448 wide     about as many weights as own FFNs, for three times the sums. If it's as good as they are, the
                          weights did it, not that they are apart. 21.4M

Each learns from STEPS batches, as many as the ten-shard bot "current best" had, but from all shards of the big run, so
no play comes twice. After each round every bot foresees the same unseen games, which tells small differences apart, and
plays the shared one by the network alone, which is what counts. It ends after the first three, about two hours. --more goes
on with the last two, and --rounds 2 does all of it again from other random weights and with other plays, because one
training can be off by some tenths of a goal. --trial first3 split takes two more kinds, in which cars and ball share
something in another way. The first plays own FFNs, the second that one and own FFNs. --fitted does the same with the
network of model/entity.py, in which attention, inputs and the last block are fitted to the game too: with 4 blocks,
17.2M weights, and with 8, 36.0M.

It can be stopped at any time: run again, it goes on after the last eighth of a training, and plays no match twice.
Nothing is downloaded or deleted but its own unfinished checkpoints.
"""
import argparse
import itertools
import json
import os
import shutil
import time

import all_improvements as A
import clean_shards as C
from every_play import Plays
from prepare_shards import FOLDER

SHARED, OWN, COMMON, LOW, WIDE = "shared FFN", "own FFNs", "own and common", "shared FFN and low rank", "shared FFN 448 wide"
FITTED = {f"fitted with {blocks} blocks": {"fitted": blocks} for blocks in (4, 8)}
KINDS = {SHARED: {}, OWN: {"ffn": "own"}, COMMON: {"ffn": "bodies"}, LOW: {"ffn": "corrected"}, WIDE: {"width": 448},
         **{name: {"ffn": kind} for kind, name in A.FFNS.items() if kind not in ("shared", "own", "bodies", "corrected")}, **FITTED}  # what network of model/entity.py is told
TURNS = ([SHARED, OWN], [(SHARED, OWN)]), ([COMMON], [(SHARED, COMMON)])
MORE = ([LOW, WIDE], [(OWN, COMMON), (SHARED, LOW), (OWN, LOW), (SHARED, WIDE), (OWN, WIDE)]),
STEPS, PIECES = 18_944, 8  # of BATCH rows, for each bot. It leaves a checkpoint after each piece
UNSEEN = 256  # batches of rows from games that no bot learns from
ROOM = 5e9  # bytes of the disk that have to be free. All it writes takes about 2.5
MATCH = 10  # minutes, about


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--more", action="store_true", help="Also the one with a low rank for each entity and the wide one")
    p.add_argument("--trial", choices=[kind for kind, name in A.FFNS.items() if name in KINDS and name != OWN], nargs="+", default=[], help="Also these (ffn_of in model/modules.py), each against those before it and own FFNs")
    p.add_argument("--fitted", action="store_true", help="Also the network of model/entity.py, against own FFNs")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--steps", type=int, default=STEPS, help="Batches for each bot")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--match-steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    from model.entity import network
    from model.train import Optimise
    from retrain_v4 import find_data
    from same_training import falling

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    home, free = data.parent, shutil.disk_usage(data).free
    big = home / f"checkpoint_v4_{A.NAME.replace(' ', '-')}-with-Nexto-plain_all-mean_{A.PASSES * A.PIECES}.pt"
    if not big.exists():
        C.stop(f"the big run bot is missing ({big.name}).")
    print(f"{free / 1e9:.0f} GB of the disk are free. This needs about 2.5.", flush=True)
    if free < ROOM:
        C.stop(f"it needs {ROOM / 1e9:.0f} GB, to be safe.")
    big = torch.load(big, map_location="cpu", weights_only=True)
    about = {"tanks": big["tanks"], "shards": big["shards"]}  # the small network that draws the next full tank is the same for all
    folders, new_games = [data / FOLDER / f"shard_{i:05d}" for i in big["shards"]], [data / FOLDER / f"shard_{A.SHARDS:05d}"]

    def path(kind, turn, piece=PIECES):
        return home / f"checkpoint_ffn-test_{kind.replace(' ', '-')}_{turn}-mean_{piece}.pt"

    C.stage("Kick-offs: the run-ups that win the ball drive against each other in the simulator")
    plays = A.Lessons(folders, args.device, min(A.MORE_KICK_OFFS, args.steps * A.BATCH), A.NEXTO, plain=True)
    size = args.steps // PIECES
    seen = size * PIECES * A.BATCH
    print(f"{plays.rows:,} best plays from {len(folders)} shards and {plays.nexto.rows:,} rows of Nexto's own play. "
          f"Each bot learns from {seen / 1e6:.0f}M rows, a quarter of them Nexto's.", flush=True)
    check, unseen = Plays(new_games, best=True, plans=(True, False), air=False, device=args.device), A.NextoPlay("validation", plays, A.BATCH, plain=True)
    usual, order = A.some_rows(plays, args.device).cpu(), A.lessons(plays, size, PIECES)

    def train(kind, turn, epochs, batches, to, go_on=None, log_every=1000):
        torch.manual_seed(66 + turn)
        model = network(**KINDS[kind]).scale_to(usual)
        Optimise(epochs=epochs, minibatch_size=A.BATCH, shards=batches, model=model, device=args.device, log_every=log_every, checkpoint_prefix=str(to),
                 label_version="v2", average=C.AVERAGE, mirror=True, go_on=go_on, muon=True, lr=A.RATE, rate=falling(seen), about=about)

    def finished(kind, turn):
        """How many pieces of its training a bot has behind it."""
        return max((n for n in range(1, PIECES + 1) if path(kind, turn, n).exists()), default=0)

    notes = home / "ffn_test-notes.json"
    known = json.loads(notes.read_text()) if notes.exists() else {"rows a second": {}, "losses": {}}
    speed, losses = known["rows a second"], known["losses"]
    turns = TURNS + MORE * args.more
    trials = [A.FFNS[kind] for kind in args.trial] + list(FITTED) * args.fitted
    turns += tuple(([kind], [(other, kind) for other in (*trials[:n], OWN)]) for n, kind in enumerate(trials))
    for kind in [kind for kinds, _ in turns for kind in kinds if kind not in speed]:
        C.stage(f"Short training test: {kind}")
        speed[kind] = A.BATCH / A.try_out(lambda epochs, batches, to, muon, **more: train(kind, 1, epochs, batches, to, **more), plays, True, min(60, args.steps))
        notes.write_text(json.dumps(known, indent=1))
    book = C.Book(home / "ffn_test-matches.json", {f"{kind} {turn}": path(kind, turn) for turn in range(1, args.rounds + 1) for kind in KINDS},
                  args.device, args.match_steps or compare_bots.STEPS, args.workers)

    hours, plan = 0, []
    for turn in range(1, args.rounds + 1):
        for kinds, pairs in turns:
            left = sum((PIECES - finished(kind, turn)) * size * A.BATCH / speed[kind] for kind in kinds)
            pairs = [tuple(f"{kind} {turn}{C.COOL}" for kind in pair) for pair in pairs]
            hours += left / 3600 + sum(book.key(pair, args.games) not in book.played for pair in pairs) * MATCH / 60
            plan.append((turn, kinds, pairs))
            print(f"  round {turn}, {', '.join(kinds)}, and their matches: done after about {hours:.1f} hours", flush=True)
    print("Close this window whenever you like. What is finished stays, and the next double-click goes on.", flush=True)

    results = []
    for turn, kinds, pairs in plan:
        for kind in kinds:
            done = finished(kind, turn)
            if done < PIECES:
                C.stage(f"Training: {kind}, round {turn}, about {(PIECES - done) * size * A.BATCH / speed[kind] / 60:.0f} minutes")
            for n in range(done, PIECES):
                start = time.perf_counter()
                train(kind, turn, n + 1, lambda epoch: order(epoch + PIECES * (turn - 1)), str(path(kind, turn)).removesuffix(f"_{PIECES}.pt"),
                      go_on=path(kind, turn, n) if n else None)
                speed[kind] = size * A.BATCH / (time.perf_counter() - start)
                for old in range(1, n + 1):
                    path(kind, turn, old).unlink(missing_ok=True)
            for old in range(1, PIECES):  # left if the window was closed between the last save and this
                path(kind, turn, old).unlink(missing_ok=True)
            name = path(kind, turn).name
            if name not in losses:
                losses[name] = [A.foresight(path(kind, turn), itertools.islice(rows(0), many))[1][:2]  # after the first touch
                                for rows, many in ((check, UNSEEN), (unseen, UNSEEN // 4))]
                notes.write_text(json.dumps(known, indent=1))
            if KINDS[kind].get("ffn") == "split":
                results.append(f"{kind} {turn}: {A.own_parts(path(kind, turn), itertools.islice(check(0), 8))}")
        results += [match["line"] for match in book.play(pairs, args.games)]
        C.stage(f"Results so far, {seen / 1e6:.0f}M rows of training each")
        print(f"{'':26}{'weights':>9}{'rows a second':>15}   people's unseen games       Nexto's unseen games")
        for kind, other in itertools.product(KINDS, range(1, turn + 1)):
            if (name := path(kind, other).name) in losses:
                weights = sum(w.numel() for w in torch.load(path(kind, other), map_location="cpu", weights_only=True)["average"].values())
                (a, x), (b, y) = losses[name]
                print(f"{f'{kind} {other}':26}{weights / 1e6:>8.1f}M{speed[kind]:>15,.0f}   loss {a:.4f}, agreed {x:.1%}   loss {b:.4f}, agreed {y:.1%}")
        print("A lower loss is better.\n\n" + "\n".join(results), flush=True)


if __name__ == "__main__":
    main()
