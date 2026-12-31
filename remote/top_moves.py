"""Is the move that was played among a bot's 1, 3, 5 or 16 likeliest, and how sure is the bot of those?

For the best bot of ten shards and for every bot that learned from all shards (all_improvements.py --all), as far as its
training is. The rows are those of the training's own lines on unseen games, so the losses are the same as there:
people's best plays of the shard that none learned from, and Nexto's own play in matches that none has seen, both after
the first touch. "Played" is the likeliest move of the label. The labels have an entropy of their own, and no loss gets
below that. Takes about a minute on the graphics card and writes nothing.
"""
import argparse
import itertools
import time
from types import SimpleNamespace

import all_improvements as A
import clean_shards as C
from every_play import Plays
from prepare_shards import FOLDER
from tanks import HIT

LIKELIEST = 1, 3, 5, 16
PLAYED_AT = .5  # the temperature in matches
BATCHES = 64  # as in all_improvements.py


def look(model, batches):
    """Means over the rows after the first touch: the loss, the entropy of the labels, and for each of LIKELIEST how often
    the played move is among them, the odds they have together, the same in play, and the odds that the label gives its own."""
    import torch

    k, total, count = torch.tensor(LIKELIEST) - 1, 0, 0
    with torch.inference_mode():
        for batch in batches:
            hit = torch.cat(batch.objects, 1)[:, HIT] > .5
            x, moves, p, played = (v[hit] for v in (model(*batch.objects).float(), batch.topk_ids, batch.soft_target_probs.float(), batch.top1))
            p = p / p.sum(1, keepdim=True)
            likeliest = x.topk(max(LIKELIEST)).indices
            among = [(likeliest == played[:, None]).float(), *(v.softmax(1).gather(1, likeliest) for v in (x, x / PLAYED_AT)),
                     torch.nn.functional.pad(p.sort(1, descending=True).values, (0, max(LIKELIEST) - p.shape[1]))]
            loss, entropy = -(p * x.log_softmax(1).gather(1, moves)).sum(1), torch.special.entr(p).sum(1)
            total = total + torch.cat([torch.stack([loss, entropy], 1), *(v.cumsum(1)[:, k.to(v.device)] for v in among)], 1).double().sum(0).cpu()
            count += len(x)
    loss, entropy, *rest = (total / count).tolist()
    n = len(LIKELIEST)
    return loss, entropy, *(rest[i:i + n] for i in range(0, len(rest), n)), count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    from model.light import network_of
    from retrain_v4 import find_data

    start, data = time.monotonic(), find_data()
    bots = {}
    for pattern in "with-Nexto_10", "with-Nexto-plain*_all":
        found = [(*path.stem.rsplit("_", 1), path) for path in data.parent.glob(f"checkpoint_v4_{A.NAME.replace(' ', '-')}-{pattern}-mean_*.pt")]
        for name, _, path in sorted(found, key=lambda v: (len(v[0]), v[0], int(v[1]))):
            bots[name] = path  # the last one of each training stays
    if not bots:
        C.stop("there is no bot of all_improvements.py --nexto.")
    people = Plays([data / FOLDER / f"shard_{A.SHARDS:05d}"], best=True, plans=(True, False), air=False, device=args.device)
    nexto = A.NextoPlay("validation", SimpleNamespace(device=args.device, kick_offs=lambda rows: rows), A.BATCH, plain=True)
    for title, plays in ("People's play in games that none has seen", people), ("Nexto's own play in matches that none has seen", nexto):
        batches = list(itertools.islice(plays(0), BATCHES))
        C.stage(title)
        for name, path in bots.items():
            weights = torch.load(path, map_location="cpu", weights_only=True)["average"]
            model = network_of(weights)
            model.load_state_dict(weights)
            loss, entropy, among, sure, in_play, label, rows = look(model.to(args.device).eval(), batches)
            if name == next(iter(bots)):
                print(f"{rows:,} rows. The labels' own entropy is {entropy:.4f}, no loss gets below that.\n\n"
                      f"{'':44}{'loss':>8}" + "".join(f"{f'top {k}':>9}" for k in LIKELIEST))
                print(f"{'the odds that the labels give their own':52}" + "".join(f"{v:9.1%}" for v in label))
            called = A.BIG + name.partition("plain")[2].partition("_")[0].replace("-", " ") if name.endswith("all-mean") else A.BEST
            print(f"\n{A.title(path, called):44}{loss:8.4f}")
            for what, values in ("the played move is among them", among), ("the odds it gives them", sure), (f"the same in matches, at temperature {PLAYED_AT}", in_play):
                print(f"  {what:50}" + "".join(f"{v:9.1%}" for v in values), flush=True)
    print(f"\n{C.minutes(start)}.", flush=True)


if __name__ == "__main__":
    main()
