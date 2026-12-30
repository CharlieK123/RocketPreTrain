"""All plays of a shard in two fifths of the space, with what the person was up to and how good each play was.

136 of a prepared row's 234 numbers only say where the 34 boost pads lie as seen from the car. That follows from
where the car is, so they are left out here and worked out again for each batch. Of a label the TOP likeliest moves
stay. All plays of a shard then take 1 GB instead of 2.3, and every training can choose: the best quarter or all
plays, told about plans or not.

Prepared rows are shuffled. `row` and `perspective` put them back in order, for a bot that needs whole stretches of
play, and the manifest lists the shard's games ("replays", each with its first row).

A bot that learns from all plays is told how good each one was, in input HOW_GOOD. In play it always hears .75,
the middle of the best quarter. Bots that only learn from the best quarter don't need that.

On its wheels a bot that sees how fast it turns learns to go on turning. In the air it needs that to land. So the way to
a full tank takes the place of the turn rate only while the wheels are down.

    keep(shard, labels, {"plans": ..., "how_good": how_good(value, gain), "row": ..., "perspective": ...}, folder, about)
    Optimise(shards=Plays([folder, ...], best=True), ...)
"""
import functools
import json
import shutil

import numpy as np
import torch

import errand
import touch
from bc_loader import IS_BIG, PAD_XY
from calm import CONTACT
from loader import OBJ_LENGTHS, ObservationBatch, _publish, _signature
from model.observation import POS_DIV, POS_SCALE
from pick_plays import BINS, blocks_of

TOP = 12  # moves of a label that stay. They hold 96% of its odds
KEPT = [*range(64), *range(65, 234, 5)]  # everything but the pads, and of each pad how long until it is back
HOW_GOOD = touch.KICK_OFF  # the input for it. The mirror leaves it alone
BEST = .5  # a play is among the best quarter from here on
NEAR = 1000  # units from the ball
PART, MIXED = 65536, 8  # rows that are read in one go, and how many such parts are shuffled together
FILES = {"inputs": ("<f2", len(KEPT)), "moves": ("<i2", TOP), "odds": ("<f2", TOP)}


def how_good(value, gain):
    """From -1 (worst) to 1 (best): the rank of each play's gain among the shard's plays from as good a position."""
    bins = np.searchsorted(np.quantile(value[::17], np.linspace(0, 1, BINS + 1)[1:-1]), value)
    out = np.empty(len(value), np.float32)
    for some in np.split(np.lexsort((gain, bins)), np.cumsum(np.bincount(bins, minlength=BINS))[:-1]):
        out[some] = (np.arange(len(some)) + .5) / max(len(some), 1) * 2 - 1
    return out


def keep(shard, labels, known, output, about):
    """Write one shard's folder. labels: the targets to learn, per block. known: what else there is to know of each row,
    saved by name. Plays needs how_good [n] and plans [n, 2]: the full tank that the player is on the way to
    (errand.labels) and the rows until their next touch (touch.labels)."""
    scratch = output.with_name(output.name + ".partial")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    out = {name: open(scratch / f"{name}.npy", "wb") for name in FILES}
    try:
        for name, (kind, width) in FILES.items():
            np.lib.format.write_array_header_1_0(out[name], {"descr": kind, "fortran_order": False, "shape": (shard.rows, width)})
        for (x, _), y in zip(blocks_of(shard), labels, strict=True):
            order = np.argsort(-y["topk_probs"], 1, kind="stable")[:, :TOP]
            for name, rows in (("inputs", x[:, KEPT]), ("moves", np.take_along_axis(y["topk_ids"], order, 1)),
                               ("odds", np.take_along_axis(y["topk_probs"], order, 1))):
                out[name].write(rows.astype(FILES[name][0]).tobytes())
    finally:
        for file in out.values():
            file.close()
    for name, values in known.items():
        np.save(scratch / f"{name}.npy", values)
    (scratch / "manifest.json").write_text(json.dumps({"signature": _signature(), "rows": shard.rows, **about}, indent=2))
    _publish(scratch, output)


@functools.lru_cache(None)
def fixed(kind, device):
    """Which pads are big, where each is, and what a car's place is divided by. Brought to the graphics card once, not for every batch."""
    with torch.inference_mode(False):
        return [torch.as_tensor(np.asarray(v), dtype=kind, device=device) for v in (IS_BIG, np.pad(PAD_XY, ((0, 0), (0, 1))), POS_DIV)]


def unfold(x):
    """The 234 inputs of rows, from the 98 that are kept."""
    big, place, size = fixed(x.dtype, x.device)
    ahead, up = x[:, 9:12], x[:, 12:15]
    axes = torch.stack([ahead, torch.linalg.cross(up, ahead), up], 2)
    way = place - x[:, None, :3] * size
    pads = torch.cat([big.expand(len(x), -1)[..., None], x[:, 64:, None], way @ axes / POS_SCALE], 2)
    return torch.cat([x[:, :64], pads.flatten(1)], 1)


def tell(x, tank, span, good=0, yaw=False, air=True):
    """A copy of rows [n, 234] as these bots see them. tank, span: both plans, as for errand.tell and touch.tell.
    air: whether they see how fast they turn while their wheels are up, instead of the way to a tank.
    yaw: whether they also see how fast they turn to the side while their wheels are down."""
    y, up = touch.tell(errand.tell(x, tank), span), x[:, CONTACT] < .5
    y[:, HOW_GOOD] = good
    if air:
        for i in errand.FREE:
            y[up, i] = x[up, i]
    if yaw:  # the plans leave that input alone
        y[:, errand.FREE[-1]] = x[:, errand.FREE[-1]]
    return y


def following(folder, some, count):
    """What the same players did in the next rows after these ones of a shard: moves and odds [n, count, TOP]. No odds where that row isn't kept."""
    row, player, moves, odds = (np.load(folder / f"{name}.npy") for name in ("row", "perspective", "moves", "odds"))
    place = np.full((int(row.max()) + count + 1, 2), -1, np.int32)  # where the shard's rows are here
    back = np.arange(len(row) - 1, -1, -1, dtype=np.int32)
    place[row[back], player[back]] = back  # a row can be there twice, with a flip's exact moment. Then the first one counts
    games = np.array([one["start"] for one in json.loads((folder / "manifest.json").read_text())["replays"]] + [len(place)])
    wanted = row[some, None] + np.arange(1, count + 1)
    at = place[wanted, player[some, None]]
    there = (at >= 0) & (wanted < games[np.searchsorted(games, row[some], "right")][:, None])
    return [moves[at], odds[at] * there[..., None]]


class Plays:
    """The training batches of some shards' plays, for Optimise. best: only the best quarter.
    plans: whether it is told both plans, or a pair, whether it is told the way to a full tank and the next touch.
    graded: whether it is told how good each play was.
    near: how many times a pass shows the plays near the ball. The others come once, and `rows` counts all of them once.
    yaw, air: as for tell. later: so many of each player's next moves come along."""

    later = 0

    def __init__(self, folders, best=False, plans=True, graded=False, size=2048, device="cuda", seed=67, near=1, yaw=False, air=True):
        self.best, self.graded, self.size, self.device, self.seed = best, graded, size, device, seed
        self.plans = plans if isinstance(plans, tuple) else (plans, plans)
        self.near, self.yaw, self.air = near, yaw, air
        self.shards, self.rows, self.parts = len(folders), 0, []
        for folder in folders:
            about = json.loads((folder / "manifest.json").read_text())
            if about["signature"] != _signature():
                raise ValueError(f"{folder} was made with other inputs or moves")
            good = np.load(folder / "how_good.npy")
            if len(good) != about["rows"]:
                raise ValueError(f"{folder} is incomplete")
            self.parts += [(folder, a) for a in range(0, len(good), PART)]
            self.rows += int((good > BEST).sum()) if best else len(good)

    def read(self, folder, a):
        inputs, moves, odds, plans, good = (np.load(folder / f"{name}.npy", mmap_mode="r")[a:a + PART]
                                            for name in (*FILES, "plans", "how_good"))
        some = np.flatnonzero(good > BEST) if self.best else np.arange(len(good))
        if self.near > 1:
            close = np.linalg.norm(inputs[some, 48:51].astype(np.float32), axis=1) < NEAR / POS_SCALE
            some = np.concatenate([some, np.repeat(some[close], self.near - 1)])
        return [np.array(v[some]) for v in (inputs, moves, odds, plans[:, 0], touch.spans(plans[:, 1]), good)] + (following(folder, some + a, self.later) if self.later else [])

    def pools(self, epoch, begin=0):
        """The rows of a pass as arrays, those of some parts at a time, and the order in which they are shown. begin: the share of the pass to leave out at its start."""
        rng, count = np.random.default_rng([self.seed, epoch]), MIXED * (4 if self.best else 1)
        parts = [self.parts[k] for k in rng.permutation(len(self.parts))]
        for k in range(round(begin * len(parts) / count) * count, len(parts), count):
            together = zip(*(self.read(*part) for part in parts[k:k + count]))
            pool = [[np.concatenate(v) for v in together]]  # in a list, so that its memory is free again as soon as nobody else needs it
            order = rng.permutation(len(pool[0][0]))
            yield pool.pop(), order

    def __call__(self, epoch, begin=0):
        for pool, order in self.pools(epoch, begin):
            pool = [torch.from_numpy(v).to(self.device) for v in pool]
            for n in torch.from_numpy(order).to(self.device).split(self.size):
                yield self.batch(*(v[n] for v in pool))

    def batch(self, inputs, moves, odds, tank, span, good, *later):
        tank, span = (plan if told else torch.full_like(plan, -1) for told, plan in zip(self.plans, (tank, span)))
        x = tell(unfold(inputs.float()), tank, span, good.float() if self.graded else 0, self.yaw, self.air)
        moves = moves.long()
        return ObservationBatch(x.split(OBJ_LENGTHS, 1), moves[:, 0], moves, odds.float(), *[None] * 5, later=(later[0].long(), later[1].float()) if later else None)
