"""How well each checkpoint of a training foresees people's moves, in games it learned from and in games it has never seen.

The loss that a training prints comes from its own games. It keeps falling while a bot learns them by heart, and only
the loss on new games says whether the bot still learns something that holds elsewhere. Reads shards as they were
downloaded and writes nothing.
"""
import time
from types import SimpleNamespace

import numpy as np

SHARDS, GAMES = 4, 40  # of each kind, and of each shard


def plays_of(data, i, games, tools, judge):
    """Inputs [n, 98], moves and odds [n, 12] of the best quarter of the plays in a shard's first games."""
    import bc_loader as L
    from fast_rows import best_plays
    from prepare_shards import files_of, view

    states, _, labels, _ = files_of(data, i)
    meta = L.read_meta(states)
    raw = np.frombuffer(L.decompress(states), "<f2").reshape(meta["shape"])
    y = L.read_targets(labels, len(raw), source=states.name, replays=len(meta["replays"]))
    replays = meta["replays"][:games]
    n = replays[-1]["start"] + replays[-1]["length"]
    room = SimpleNamespace(buf=bytearray(2 * n * (4 + 98 * 2)))  # as prepare_shards.py shares it with its processes

    def value_of(count):
        judge(room, n, count)
        return view(room, n)[0][:count].copy()

    kept, _ = best_plays(raw[:n], replays, {name: v[:n] for name, v in y.items()}, tools, view(room, n)[1], value_of, as_before=True)
    return [kept[name] for name in ("inputs", "moves", "odds")]


def loss(name, path, plays, device, size=8192):
    """A bot's mean loss over plays, as in its training, and how often its likeliest move is the label's."""
    import torch
    import clean_shards as C
    from every_play import unfold
    from loader import OBJ_LENGTHS

    model, total, right, rows = C.open_bot(name, path, device).model, 0., 0, 0
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
        for inputs, moves, odds in plays:
            for s in range(0, len(inputs), size):
                x, y, p = (torch.from_numpy(v[s:s + size]).to(device) for v in (inputs, moves, odds))
                y, p = y.long(), p.float()
                logits = model(*unfold(x.float()).split(OBJ_LENGTHS, 1)).float()
                total -= (p / p.sum(1, keepdim=True) * logits.log_softmax(1).gather(1, y)).sum().item()
                right += (logits.argmax(1) == y[:, 0]).sum().item()
                rows += len(x)
    return total / rows, right / rows


def compare(bots, data, device, learned, shards=SHARDS, games=GAMES):
    """Prints a table for bots {name: checkpoint} that learned from the shards numbered `learned`.
    Returns the name of the one with the lowest loss on new games, or None if there are no such games."""
    from fast_rows import Tools
    from prepare_shards import Judge, files_of

    there = sorted(int(p.stem[6:]) for p in (data / "gc/states").glob("shard_*.zst") if p.stem[6:].isdigit())
    there = [i for i in there if all(f.is_file() for f in files_of(data, i))]
    kinds = [[i for i in there if (i in learned) == known][:shards] for known in (True, False)]
    if not all(kinds):
        print("There are no shards here that it hasn't learned from, so this check is left out.")
        return None
    start, tools, judge = time.monotonic(), Tools(), Judge(device)
    plays = [[plays_of(data, i, games, tools, judge) for i in kind] for kind in kinds]
    print(f"First {games} games of shards {kinds[0]}, which it learned from, and of shards {kinds[1]}, which it has never seen. "
          f"{' and '.join(f'{sum(len(x[0]) for x in some):,}' for some in plays)} good plays. A lower loss is better.\n\n"
          f"{'':28s}  its own games      new games\n{'':28s}  loss    agreed    loss    agreed", flush=True)
    result = {}
    for name, path in bots.items():
        (a, x), (b, y) = (loss(name, path, some, device) for some in plays)
        result[name] = b
        print(f"{name:28s}  {a:.4f}  {x:5.1%}     {b:.4f}  {y:5.1%}", flush=True)
    best = min(result, key=result.get)
    print(f"\nLowest loss on new games: {best}. ({(time.monotonic() - start) / 60:.1f} minutes)", flush=True)
    return best
