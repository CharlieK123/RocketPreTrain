"""Do the feed-forward networks (FFNs) that a bot has for its own car, the opponent, the ball, the game and the pads do the same thing?

For the big run with own FFNs, after its first save and after its last. The rows are people's best plays of the shard that
none learned from, and Nexto's own play in matches that none has seen, both after the first touch. Block by block:
  alike    the same inputs go through two entities' FFNs, those of the one and those of the other. How much the outputs point
           the same way, around their means: 1 is the same, 0 is nothing in common.
  constant how much the loss rises when an entity's FFN gives its mean output for every row, so what the FFN is worth. "others" are
           all but the own car's together. A small rise can still cost many goals in matches.
  swapped  how much it rises when an entity goes through another one's FFN.
Two FFNs with other weights can still do the same, so the weights themselves are not compared. Takes a few minutes on the
graphics card and writes nothing.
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

ENTITIES = "own car", "opponent", "ball", "game", "pads"
PAIRS = tuple(itertools.combinations(range(5), 2))
BATCH = 2048


def inputs(model, batches):
    """For each block the inputs of its FFNs, batch by batch, each [rows, entities, width]."""
    import torch

    blocks, seen = model.transformer.blocks, []
    hooks = [block.fwd.register_forward_pre_hook(lambda _, args: seen.append(args[0])) for block in blocks]
    with torch.inference_mode():
        for objects, *_ in batches:
            model(*objects)
    for hook in hooks:
        hook.remove()
    return [seen[i::len(blocks)] for i in range(len(blocks))]


def alike(ffn, seen):
    """The mean output of each entity's own FFN [entities, width], and [i, j]: entity i's inputs through i's and j's FFN."""
    import torch

    n = len(ENTITIES)
    sums = {}
    with torch.inference_mode():
        for x in seen:
            for i in range(n):
                through = ffn(x[:, i:i + 1].expand(-1, n, -1)).double()  # entity i's inputs through everyone's
                own = through[:, i:i + 1]
                parts = through.sum(0), (through * own).sum((0, 2)), through.square().sum((0, 2))
                sums[i] = [a + b for a, b in zip(sums[i], parts)] if i in sums else list(parts)
    rows, table = sum(map(len, seen)), torch.zeros(n, n)
    for i, (total, both, squares) in sums.items():
        mean = total / rows
        both, squares = both - rows * (mean * mean[i]).sum(1), squares - rows * mean.square().sum(1)
        table[i] = both / (squares * squares[i]).sqrt()
    return torch.stack([sums[i][0][i] / rows for i in range(n)]).float(), table


def loss_of(model, batches):
    import torch

    total = rows = 0
    with torch.inference_mode():
        for objects, moves, p in batches:
            total -= (p * model(*objects).float().log_softmax(1).gather(1, moves)).sum().double()
            rows += len(p)
    return (total / rows).item()


def changed(model, batches, where, entities, by):
    """The loss when in these blocks these entities go through the FFN of another one, or get constants, each [entities, width]."""
    ffns, hooks = [model.transformer.blocks[i].fwd for i in where], []
    whose = [ffn.whose for ffn in ffns]
    for k, ffn in enumerate(ffns):
        if isinstance(by, int):
            ffn.whose = [by if i in entities else i for i in range(len(ENTITIES))]
        else:
            def constant(_, args, out, value=by[k]):
                out = out.clone()
                out[:, entities] = value[entities]
                return out
            hooks.append(ffn.register_forward_hook(constant))
    loss = loss_of(model, batches)
    for ffn, before in zip(ffns, whose):
        ffn.whose = before
    for hook in hooks:
        hook.remove()
    return loss


def look(model, batches):
    """The loss, per block the table of alike(), and how much the loss rises: {(block, "later" or "all", entity or "others", other or "constant")}."""
    blocks, n = range(len(model.transformer.blocks)), len(ENTITIES)
    means, tables = zip(*(alike(block.fwd, seen) for block, seen in zip(model.transformer.blocks, inputs(model, batches))))
    base, rises = loss_of(model, batches), {}
    for name, where in *((i, [i]) for i in blocks), ("later", blocks[1:]), ("all", blocks):
        for i, some in *((i, [i]) for i in range(n)), ("others", list(range(1, n))):
            rises[name, i, "constant"] = changed(model, batches, where, some, [means[k] for k in where]) - base
        for i in range(n if name != "later" else 0):
            for j in range(n):
                if j != i:
                    rises[name, i, j] = changed(model, batches, where, [i], j) - base
    return base, tables, rises


def show(base, tables, rises):
    blocks, called = range(len(tables)), {"later": "from 2 on", "all": "all blocks"}
    print(f"loss {base:.4f}\n\nalike" + " " * 7 + "".join(f"{f'{ENTITIES[i]} / {ENTITIES[j]}':>20}" for i, j in PAIRS))
    for k in blocks:
        print(f"  block {k + 1:<4}" + "".join(f"{(tables[k][i, j] + tables[k][j, i]) / 2:20.2f}" for i, j in PAIRS))
    print("\nconstant" + " " * 4 + "".join(f"{name:>12}" for name in (*ENTITIES, "others")))
    for k in *blocks, "later", "all":
        print(f"  {called.get(k) or f'block {k + 1}':10}" + "".join(f"{rises[k, i, 'constant']:+12.4f}" for i in (*range(len(ENTITIES)), "others")))
    for k in *blocks, "all":
        print(f"\nswapped in {called.get(k) or f'block {k + 1}'}, down: whose inputs, across: whose FFN\n" + " " * 12 + "".join(f"{name:>12}" for name in ENTITIES))
        for i, name in enumerate(ENTITIES):
            print(f"  {name:10}" + "".join(f"{'-':>12}" if i == j else f"{rises[k, i, j]:+12.4f}" for j in range(len(ENTITIES))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rows", type=int, default=8 * BATCH, help="so many of them, before those ahead of the first touch are left out")
    args = p.parse_args()

    import torch
    from model.light import network_of
    from retrain_v4 import find_data

    start, data = time.monotonic(), find_data()
    found = sorted(data.parent.glob(f"checkpoint_v4_{A.NAME.replace(' ', '-')}-with-Nexto-plain-own-FFNs_all-mean_*.pt"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if not found:
        C.stop("there is no bot of all_improvements.py --ffn own.")
    size = min(BATCH, args.rows)
    people = Plays([data / FOLDER / f"shard_{A.SHARDS:05d}"], best=True, plans=(True, False), size=size, air=False, device=args.device)
    nexto = A.NextoPlay("validation", SimpleNamespace(device=args.device, kick_offs=lambda rows: rows), size, plain=True)
    rows = {}
    for title, plays in ("people's play in games that none has seen", people), ("Nexto's own play in matches that none has seen", nexto):
        rows[title] = batches = []
        for batch in itertools.islice(plays(0), args.rows // size):
            hit = torch.cat(batch.objects, 1)[:, HIT] > .5
            p = batch.soft_target_probs[hit].float()
            batches.append(([v[hit] for v in batch.objects], batch.topk_ids[hit], p / p.sum(1, keepdim=True)))
    for path in dict.fromkeys((found[0], found[-1])):
        weights = torch.load(path, map_location="cpu", weights_only=True)["average"]
        model = network_of(weights)
        model.load_state_dict(weights)
        model.to(args.device).eval()
        for title, batches in rows.items():
            C.stage(f"{A.title(path, A.BIG + ' own FFNs')} on {sum(len(moves) for _, moves, _ in batches):,} rows of {title}")
            show(*look(model, batches))
    print(f"\n{C.minutes(start)}.", flush=True)


if __name__ == "__main__":
    main()
