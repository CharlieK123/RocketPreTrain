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
13.9M weights, and with 8, 29.7M.

--decoders is a test of its own: which network is the best? The EiT with 4 blocks against the kind of the best bot so far and against
networks that split the EiT into an encoder, whose blocks work on every entity, and a decoder, in which one token asks for what it
needs to pick the move, with several numbers of blocks for both (DECODERS). All get the same numbers in the same five tokens, the same
plays in the same order and the same recipe. Each learns half as long as those above and plays the EiT. Then the final: the best one
plays the kind of the best bot, and if the second is close, both learn once more from other weights and play each other. At the end the
best of the faster ones learns for as many minutes as the EiT took. What comes out is one ranking: goals, learning speed, playing speed.
--card with the name of a network asks something else: is it as good if it learns on kernels of our own (model/card.py)? It learns once more on
them in float16, the fastest way, and then once in bfloat16, from the same weights and the same plays, and both play the one that has learned as
usual. Only the learned kick-offs that stand in for people's, about 8% of the rows, are drawn anew for each training.

It can be stopped at any time: run again, it goes on after the last eighth of a training, and plays no match twice.
Nothing is downloaded or deleted but its own unfinished checkpoints.
"""
import argparse
import itertools
import json
import os
import re
import shutil
import time
import traceback

import all_improvements as A
import clean_shards as C
import faster
from every_play import Plays
from prepare_shards import FOLDER

SHARED, OWN, COMMON, LOW, WIDE = "shared FFN", "own FFNs", "own and common", "shared FFN and low rank", "shared FFN 448 wide"
FITTED = {f"fitted with {blocks} blocks": {"fitted": blocks} for blocks in (4, 8)}
KINDS = {SHARED: {}, OWN: {"ffn": "own"}, COMMON: {"ffn": "bodies"}, LOW: {"ffn": "corrected"}, WIDE: {"width": 448},
         **{name: {"ffn": kind} for kind, name in A.FFNS.items() if kind not in ("shared", "own", "bodies", "corrected")}, **FITTED}  # what network of model/entity.py is told
EIT, SEPARATE = "EiT with 4 blocks", "separate FFN"
DECODERS = {EIT: {"fitted": 4},  # model/entity.py says what these mean. The most important ones come first
            SEPARATE: {"ffn": "own", "fitted_inputs": True},
            "1 and 3": {"fitted": (5,), "decoder": 3},
            "1 and 3 that writes 4 moves": {"fitted": (5,), "decoder": 3, "moves": 4},
            "1 and 5": {"fitted": (5,), "decoder": 5},
            "1 and 7": {"fitted": (5,), "decoder": 7},
            "2 and 4": {"fitted": (5, 5), "decoder": 4},
            "1 and 3 with own keys": {"fitted": (5,), "decoder": 3, "own_keys": True},
            "2 and 4 with own keys": {"fitted": (5, 5), "decoder": 4, "own_keys": True},
            "1 and 2": {"fitted": (5,), "decoder": 2},
            "EiT with 3 blocks": {"fitted": 3},
            "1 and 3 by an action token": {"fitted": (5,), "decoder": 3, "action": True},
            "2 and 2": {"fitted": (5, 5), "decoder": 2},
            "1 and 3 by four tokens": {"fitted": (5,), "decoder": 3, "thinkers": 4}}
ON_OUR_KERNELS = {" on our kernels in float16": "float16", " on our kernels": "bfloat16"}
DEEPER = {"2 and 5": {"fitted": (5, 5), "decoder": 5}, "2 and 7": {"fitted": (5, 5), "decoder": 7}}  # faster.py measures them, they learn only with --deeper
WHAT = """All work on five tokens: own car, other car, ball, game and pads, and get the same numbers.
"separate FFN" is the network of the best bot so far, with 8 blocks. Only its inputs are those of the others now.
In "1 and 3" and the like the first number is how many blocks the encoder has, the second how many the decoder has, where the own car's
token asks unless it says otherwise.
"1 and 3 that writes 4 moves": the decoder also learns to write the next 3 moves, one after another. In the matches it plays only the first one
and then decides again, as all others.
"... with own keys": each block of the decoder works out keys and values of its own from what the encoder has left. In the others its blocks
share one set."""
TURNS = ([SHARED, OWN], [(SHARED, OWN)]), ([COMMON], [(SHARED, COMMON)])
MORE = ([LOW, WIDE], [(OWN, COMMON), (SHARED, LOW), (OWN, LOW), (SHARED, WIDE), (OWN, WIDE)]),
STEPS, PIECES = 18_944, 8  # of BATCH rows, for each bot, half as many with --decoders. It leaves a checkpoint after each piece
UNSEEN = 256  # batches of rows from games that no bot learns from
ROOM = 5e9  # bytes of the disk that have to be free. All it writes takes about 2.5
# These play each other too. The first two cost about the same, the others differ only in the keys and values. The second one comes later in DECODERS
RIVALS = ("1 and 3", "EiT with 3 blocks"), ("1 and 3", "1 and 3 with own keys"), ("2 and 4", "2 and 4 with own keys")
MATCH = 10  # minutes, about
CLOSE = .5  # goals a game. One training and one match each can't tell networks apart that are closer than this
CARS = 64, 1024  # moves in one go, for the playing speed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--more", action="store_true", help="Also the one with a low rank for each entity and the wide one")
    p.add_argument("--trial", choices=[kind for kind, name in A.FFNS.items() if name in KINDS and name != OWN], nargs="+", default=[], help="Also these (ffn_of in model/modules.py), each against those before it and own FFNs")
    p.add_argument("--fitted", action="store_true", help="Also the network of model/entity.py, against own FFNs")
    p.add_argument("--decoders", action="store_true", help="Only the networks of DECODERS")
    p.add_argument("--deeper", action="store_true", help="With --decoders, also those of DEEPER")
    p.add_argument("--card", choices=[kind.replace(" ", "-") for kind in DECODERS if kind != SEPARATE], help="Only this network, trained on our own kernels, against the same trained as usual")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--steps", type=int, help="Batches for each bot")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--match-steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.decoders |= bool(args.card)
    if args.decoders and args.rounds > 1:
        p.error("--decoders trains the best two a second time by itself.")
    args.steps = args.steps or STEPS // (1 + args.decoders)
    if args.deeper:
        DECODERS.update(DEEPER)
    twin = (args.card or "").replace("-", " ")
    ours = {twin + name: half for name, half in ON_OUR_KERNELS.items()} if twin else {}
    kinds_of = dict.fromkeys((twin, *ours), DECODERS[twin]) if twin else dict(DECODERS if args.decoders else KINDS)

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
        return home / f"checkpoint_{'five-tokens' if args.decoders else 'ffn-test'}_{kind.replace(' ', '-')}_{turn}-mean_{piece}.pt"

    C.stage("Kick-offs: the run-ups that win the ball drive against each other in the simulator")
    plays = A.Lessons(folders, args.device, min(A.MORE_KICK_OFFS, args.steps * A.BATCH), A.NEXTO, plain=True)
    size = args.steps // PIECES
    seen, longer = size * PIECES * A.BATCH, {}  # those that learn from more batches in a piece than size
    print(f"{plays.rows:,} best plays from {len(folders)} shards and {plays.nexto.rows:,} rows of Nexto's own play. "
          f"Each bot learns from {seen / 1e6:.0f}M rows, a quarter of them Nexto's.", flush=True)
    check, unseen = Plays(new_games, best=True, plans=(True, False), air=False, device=args.device), A.NextoPlay("validation", plays, A.BATCH, plain=True)
    usual = A.some_rows(plays, args.device).cpu()

    def train(kind, turn, epochs, batches, to, go_on=None, log_every=1000):
        torch.manual_seed(66 + turn)
        model = network(**kinds_of[kind]).scale_to(usual)
        card = kind in ours and {"half": getattr(torch, ours[kind])}
        Optimise(epochs=epochs, minibatch_size=A.BATCH, shards=batches, model=model, device=args.device, log_every=log_every, checkpoint_prefix=str(to),
                 label_version="v2", average=C.AVERAGE, mirror=True, go_on=go_on, muon=True, lr=A.RATE, rate=falling(longer.get(kind, size) * PIECES * A.BATCH), about=about, card=card)

    def prepare_for(kind):
        """Only a network that writes several moves gets the next ones along with a row."""
        plays.later = kinds_of[kind].get("moves", 1) - 1

    def finished(kind, turn):
        """How many pieces of its training a bot has behind it."""
        return max((n for n in range(1, PIECES + 1) if path(kind, turn, n).exists()), default=0)

    notes = home / f"{'five_tokens' if args.decoders else 'ffn_test'}-notes.json"
    known = json.loads(notes.read_text()) if notes.exists() else {"rows a second": {}, "losses": {}}
    speed, losses = known["rows a second"], known["losses"]
    if "longer 1" in known:  # chosen before networks were added to the list
        known.setdefault("longer 1 of", [kind for kind in speed if kind in DECODERS and kind != EIT])
    turns = [([EIT], [])] + [([kind], [(EIT, kind)] + [pair for pair in RIVALS if kind == pair[1]]) for kind in DECODERS if kind != EIT] if args.decoders else TURNS + MORE * args.more
    if twin:
        turns = [([twin], [])] + [([kind], [(twin, kind)]) for kind in ours]
    trials = [A.FFNS[kind] for kind in args.trial] + list(FITTED) * args.fitted
    turns += tuple(([kind], [(other, kind) for other in (*trials[:n], OWN)]) for n, kind in enumerate(trials))
    for kind in [kind for kinds, _ in turns for kind in kinds if kind not in speed]:
        C.stage(f"Short training test: {kind}")
        prepare_for(kind)
        speed[kind] = A.BATCH / A.try_out(lambda epochs, batches, to, muon, **more: train(kind, 1, epochs, batches, to, **more), plays, True, min(60, args.steps))
        notes.write_text(json.dumps(known, indent=1))
    book = C.Book(home / notes.name.replace("notes", "matches"), {f"{kind} {turn}": path(kind, turn) for turn in range(1, args.rounds + 1 + args.decoders) for kind in kinds_of},
                  args.device, args.match_steps or compare_bots.STEPS, args.workers)

    def named(pairs, turn):
        return [tuple(f"{kind} {turn}{C.COOL}" for kind in pair) for pair in pairs]

    print(WHAT * (args.decoders and not twin), flush=True)
    hours, plan = 0, []
    for turn in range(1, args.rounds + 1):
        for kinds, pairs in turns:
            left = sum((PIECES - finished(kind, turn)) * size * A.BATCH / speed[kind] for kind in kinds)
            pairs = named(pairs, turn)
            hours += left / 3600 + sum(book.key(pair, args.games) not in book.played for pair in pairs) * MATCH / 60
            plan.append((turn, kinds, pairs))
            print(f"  round {turn}, {', '.join(kinds)}, and their matches: done after about {hours:.1f} hours", flush=True)
    if args.decoders and not twin:
        once = size * PIECES * A.BATCH / speed[EIT] / 3600
        for what, trainings, matches in ("the final", 2, 3), (f"the best of the faster ones for as long as the {EIT}", 1, 1):
            hours += trainings * once + matches * MATCH / 60
            print(f"  {what}: done after about {hours:.1f} hours, less if it has begun", flush=True)
    print("Close this window whenever you like. What is finished stays, and the next double-click goes on.", flush=True)

    results = []

    def go(turn, kinds, pairs):
        for kind in kinds:
            prepare_for(kind)
            done, size_ = finished(kind, turn), longer.get(kind, size)
            order = A.lessons(plays, size_, PIECES)
            if done < PIECES:
                C.stage(f"Training: {kind}, round {turn}, about {(PIECES - done) * size_ * A.BATCH / speed[kind] / 60:.0f} minutes")
            for n in range(done, PIECES):
                start = time.perf_counter()
                train(kind, turn, n + 1, lambda epoch: order(epoch + PIECES * (turn - 1)), str(path(kind, turn)).removesuffix(f"_{PIECES}.pt"),
                      go_on=path(kind, turn, n) if n else None)
                speed[kind] = size_ * A.BATCH / (time.perf_counter() - start)
                for old in range(1, n + 1):
                    path(kind, turn, old).unlink(missing_ok=True)
            for old in range(1, PIECES):  # left if the window was closed between the last save and this
                path(kind, turn, old).unlink(missing_ok=True)
            name = path(kind, turn).name
            if name not in losses:
                losses[name] = [A.foresight(path(kind, turn), itertools.islice(rows(0), many))[1][:2]  # after the first touch
                                for rows, many in ((check, UNSEEN), (unseen, UNSEEN // 4))]
                notes.write_text(json.dumps(known, indent=1))
            if kinds_of[kind].get("ffn") == "split":
                results.append(f"{kind} {turn}: {A.own_parts(path(kind, turn), itertools.islice(check(0), 8))}")
        played = book.play(pairs, args.games)
        results.extend(match["line"] for match in played if match["line"] not in results)
        C.stage(f"Results so far, {seen / 1e6:.0f}M rows of training each" + ", more for longer" * bool(longer))
        print(f"{'':26}{'weights':>9}{'rows a second':>15}   people's unseen games       Nexto's unseen games")
        for kind, other in itertools.product(kinds_of, range(1, args.rounds + 1 + args.decoders)):
            if (name := path(kind, other).name) in losses:
                weights = sum(w.numel() for w in torch.load(path(kind, other), map_location="cpu", weights_only=True)["average"].values())
                (a, x), (b, y) = losses[name]
                print(f"{f'{kind} {other}':26}{weights / 1e6:>8.1f}M{speed[kind]:>15,.0f}   loss {a:.4f}, agreed {x:.1%}   loss {b:.4f}, agreed {y:.1%}")
        print("A lower loss is better.\n\n" + "\n".join(results), flush=True)
        return played

    goals = {}
    for turn, kinds, pairs in plan:
        if (played := go(turn, kinds, pairs)):
            goals[kinds[-1]] = played[0]["goals"]  # against the EiT, with --decoders
    if not args.decoders or twin:
        return

    def pair_of(a, b):
        return tuple(sorted((a, b), key=list(DECODERS).index))  # always the same way round, so that a match is found again

    def match(a, b, turn=1):
        return named([pair_of(a, b)], turn)[0]

    def score(pairs):
        """The goals a game of the second bot over these matches, and their error."""
        played = [book.played[book.key(pair, args.games)] for pair in pairs]
        errors = [float(re.search(r"\(SE ([\d.]+|nan)\)", one["line"])[1]) for one in played]
        return sum(one["goals"] for one in played) / len(played), sum(e * e for e in errors) ** .5 / len(errors)

    def playing(kind):
        """Moves a second with so many cars at once, as a CUDA graph if there is a graphics card."""
        net, out = network(**kinds_of[kind]).scale_to(usual).to(args.device).eval(), []
        for cars in CARS:
            for record in (True, False)[args.device != "cuda":]:
                try:
                    out.append(round(faster.moves(net, usual, cars, 1, record)))
                    break
                except Exception:
                    if not record:
                        raise
                    traceback.print_exc()
        return out

    def add_longer():
        """The network of the longer training, which is chosen once. Returns its name and how many times as many plays it gets."""
        best, more = known["longer 1"]
        kind = f"{best} for longer"
        kinds_of[kind], longer[kind], speed[kind], book.files[f"{kind} 1"] = kinds_of[best], more, speed[best], path(kind, 1)
        return best, kind, more / size

    ranks = sorted((EIT, *goals), key=lambda kind: goals.get(kind, 0), reverse=True)
    direct = {pair: [1] for pair in RIVALS}  # who else has met, and in which rounds

    def short(kind):
        return kind.replace("EiT with 3 blocks", "EiT-3").replace(EIT, "EiT-4")

    def ranking(note=""):
        moves = known.setdefault("moves a second", {})
        for kind in ranks:
            if kind not in moves:
                moves[kind] = playing(kind)
                notes.write_text(json.dumps(known, indent=1))
        C.stage(f"Ranking, {seen / 1e6:.0f}M rows of training each{note}")
        print(f"{'':34}{f'goals against {short(EIT)}':>21}{'learns, rows/s':>17}" + "".join(f"{f'plays {cars:,} cars':>18}" for cars in CARS))
        for n, kind in enumerate(ranks, 1):
            mean, error = score([match(EIT, kind)]) if kind in goals else (0, 0)
            print(f"{n:>3}. {short(kind):29}{f'{mean:+.2f} ({error:.2f})' if kind in goals else 'the opponent':>21}{speed[kind]:>17,.0f}" + "".join(f"{one:>18,}" for one in moves[kind]))
        level = [kind for kind in ranks if goals.get(ranks[0], 0) - goals.get(kind, 0) <= CLOSE]
        fastest = [short(max(level, key=how)) for how in (speed.get, *(lambda kind, i=i: moves[kind][i] for i in range(len(CARS))))]
        print(f"In brackets the error of the {args.games} games. How a training turns out is chance too, so networks less than {CLOSE} goals apart count as equal.")
        print(f"Level with the best: {', '.join(map(short, level))}. Fastest of these: {fastest[0]} learns, " + ", ".join(f"{kind} plays {cars:,} cars" for kind, cars in zip(fastest[1:], CARS)) + ".")
        for (first, second), turns in direct.items():
            mean, error = score([match(first, second, turn) for turn in turns])
            ahead, behind = (second, first) if mean > 0 else (first, second)
            print(f"Against each other{', two trainings of both' * (len(turns) > 1)}: {short(ahead)} v {short(behind)} {abs(mean):+.2f} ({error:.2f})" + ", which is level" * (abs(mean) <= 2 * error))
        if longer and book.key(pair := named([(EIT, *longer)], 1)[0], args.games) in book.played:
            print("{} after as many minutes of training as {}: {:+.2f} ({:.2f}) against it.".format(short(known["longer 1"][0]), short(EIT), *score([pair])) + (
                f" It was chosen from these alone: {', '.join(map(short, known['longer 1 of']))}." if {*goals} - {*known["longer 1 of"]} else ""))
        print(flush=True)

    if "longer 1" in known:
        add_longer()
    ranking(", before the final")
    best, second = ranks[:2]
    if best != SEPARATE:
        go(1, [], [match(best, SEPARATE)])
        direct[pair_of(best, SEPARATE)] = [1]
    if goals.get(best, 0) - goals.get(second, 0) <= CLOSE:
        C.stage(f"{best} and {second} are less than {CLOSE} goals apart, so both learn once more, from other weights and with other plays")
        go(2, [best, second], [match(best, second, turn) for turn in (1, 2)])
        direct[pair_of(best, second)] = [1, 2]
    ranking(", after the final")

    if "longer 1" not in known:  # so that it stays the same one when it goes on after a stop
        fast = [kind for kind in goals if speed[kind] > 1.1 * speed[EIT]] or list(goals)
        best = max(fast, key=goals.get)
        known["longer 1"], known["longer 1 of"] = [best, round(size * max(1, speed[best] / speed[EIT]))], list(goals)
        notes.write_text(json.dumps(known, indent=1))
    best, kind, times = add_longer()
    C.stage(f"Of the networks that learn faster than the {EIT}, or of all if none does, {best} did best. Now it learns as many minutes as that did, "
            f"{times:.2f} times as many plays")
    go(1, [kind], named([(EIT, kind)], 1))
    ranking()


if __name__ == "__main__":
    main()
