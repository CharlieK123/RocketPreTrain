"""Did the bot with all improvements learn its games by heart?

all_improvements.py prints a loss in games that the bot hasn't seen, and it rose from quarter to quarter. That number
holds every row, also those before the first touch of a kick-off. There the bot learned run-ups from the simulator in
place of the replays' own, so it's sure of moves that these replays don't have. Here the two kinds of rows are counted
apart, in a shard it learned from and in the one it has never seen, next to the older bots. Writes nothing.
"""
import argparse
import itertools
import time


def losses(model, batches):
    """The loss of rows before the first touch and after it, how often the likeliest move is the person's, and the rows."""
    import torch
    from tanks import HIT

    kinds = torch.zeros(2, 3, dtype=torch.double)
    with torch.inference_mode():
        for batch in batches:
            odds, p = model(*batch.objects).float().log_softmax(1), batch.soft_target_probs
            loss = -(p / p.sum(1, keepdim=True) * odds.gather(1, batch.topk_ids)).sum(1)
            same, hit = odds.argmax(1) == batch.top1, torch.cat(batch.objects, 1)[:, HIT] > .5
            for k, rows in enumerate((~hit, hit)):
                kinds[k] += torch.stack([loss[rows].sum(), same[rows].sum(), rows.sum()]).double().cpu()
    return [(a / max(n, 1), b / max(n, 1), int(n)) for a, b, n in kinds.tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=10)
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import clean_shards as C
    from all_improvements import NAME, PIECES
    from equal_training import line_up
    from every_play import Plays, unfold
    from loader import OBJ_LENGTHS, ObservationBatch
    from prepare_shards import FOLDER
    from retrain_v4 import find_data

    data, start = find_data(), time.monotonic()
    files, _ = line_up()
    new = data.parent / f"checkpoint_v4_{NAME.replace(' ', '-')}_{args.shards}-mean_{PIECES}.pt"
    bots = {name: path for name, path in files.items() if name.startswith("no spin on time")}
    bots = {name: bots[name] for name in list(bots)[3::12]} | {NAME: new}  # after 39M rows and 155M rows
    rows = {}
    for kind, i in ("learned from", 0), ("never seen", args.shards):
        for told in (True, False):
            plays = Plays([data / FOLDER / f"shard_{i:05d}"], best=True, plans=(told, False), air=False, device=args.device)
            if not told:  # the older bots see the row as it is. open_bot hides their own turning
                plays.batch = lambda x, moves, odds, *_: ObservationBatch(
                    unfold(x.float()).split(OBJ_LENGTHS, 1), moves[:, 0].long(), moves.long(), odds.float(), *[None] * 5)
            rows[kind, told] = list(itertools.islice(plays(0), args.batches))
    print(f"\n{'':28s}{'':14s}  before the first touch       after it", flush=True)
    for name, path in bots.items():
        model = C.open_bot(name, path, args.device).model
        for kind in "learned from", "never seen":
            (a, x, n), (b, y, m) = losses(model, rows[kind, name == NAME])
            print(f"{name:28s}{kind:14s}  loss {a:7.4f}, agreed {x:5.1%}   loss {b:.4f}, agreed {y:5.1%}   ({n:,} and {m:,} rows)", flush=True)
    print(f"\n{C.minutes(start)}. A lower loss is better.", flush=True)


if __name__ == "__main__":
    main()
