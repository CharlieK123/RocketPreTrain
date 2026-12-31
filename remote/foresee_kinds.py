"""What each moment of people's games turns into, for bots that foresee the big picture (model/foresee.py, Far).

    python remote/foresee_kinds.py TEACHER.pt FOLDER... [--kinds 256]   # -> FOLDER/far.npz, and goals.npz: only whether there's a goal by then, and whose

The predictor of La-JEPA looks a second ahead and is told what both players press, so what it learns is mostly physics. This is for what comes after:
where the match stands in 3, 6 and 10 seconds, without being told anything. No one can know the exact moment, so a target is the mean of what a finished
bot, the teacher, thinks of a whole stretch of that future (1 to 2 seconds), seen as it is and in the mirror. Those means are sorted into kinds of
situation (k-means), so that a bot can give odds for several futures instead of one average of them all. Two more kinds are a goal for
either side before that stretch is over. kinds [n, 3] is the kind per row and horizon, -1 where the game was cut off or before the first touch.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bc_loader import PAD_XY, load_action_table
from every_play import KEPT, unfold
import foresee_ppo
from foresee_ppo import HIT, half, load
from model.foresee import DIMS, hide
from model.mirror import Mirror

AFTER = 45, 90, 150  # decisions until the middle of the stretch: 3, 6 and 10 seconds
WIDE = 8, 12, 16  # half its length
EVERY = 4  # so many decisions apart are the moments that a mean is made of
SIZE = 32  # numbers per moment that are kept of the teacher's tokens


def stretches(folder):
    """The last row of each row's stretch, and who scores there: 1 the row's own player, -1 the other one, 0 nobody."""
    game, player, row = (np.load(folder / f"{name}.npy").astype(np.int64) for name in ("game", "player", "row"))
    inputs = np.load(folder / "inputs.npy", mmap_mode="r")
    hit = np.asarray(inputs[:, KEPT.index(HIT)]) > .5
    key = (game * 2 + player) * (1 << 24) + row
    ends = np.flatnonzero(~np.r_[(key[1:] == key[:-1] + 1) & (hit[1:] == hit[:-1]), False])
    x = np.asarray(inputs[ends, :51], np.float32)
    ahead, up = x[:, 9:12], x[:, 12:15]
    ball = x[:, :3] * (4096, 6000, 2044) + (ahead * x[:, 48:49] + np.cross(up, ahead) * x[:, 49:50] + up * x[:, 50:51]) * 5120
    goal = np.where((np.abs(ball[:, 1]) > 4950) & (np.abs(ball[:, 0]) < 950) & (ball[:, 2] < 700), np.sign(ball[:, 1]), 0) * hit[ends]
    at = np.searchsorted(ends, np.arange(len(row)))
    return inputs, hit, ends[at], goal[at].astype(np.int8)


def goals(folder):
    """goals.npz alone, which needs no teacher: whether there's a goal by then, and whose."""
    _, hit, end, goal = stretches(folder)
    left, by = (end - np.arange(len(end)))[:, None], np.array(AFTER) + WIDE
    kinds = np.where(left >= by, 0, np.select([goal == 1, goal == -1], [1, 2], -1)[:, None])
    np.savez(folder / "goals.npz", kinds=np.where(hit[:, None], kinds, -1).astype(np.int16), count=1)


@torch.no_grad()
def thoughts(teacher, inputs, device, fit=None):
    """What the teacher thinks of every fourth row [m, SIZE], and the mean and directions that this was cut down with."""
    mirror, some = Mirror(load_action_table(), PAD_XY, device), torch.arange(0, len(inputs), EVERY)

    def see(rows):
        x, z = hide(unfold(torch.from_numpy(np.asarray(inputs[rows.numpy()], np.float32)).to(device))), 0
        for y in (x, torch.cat(mirror.image(x.split(DIMS, 1)), 1)):
            with half(device):
                tokens = teacher.tokens(y)
            z = z + F.layer_norm(tokens.float(), tokens.shape[-1:]).flatten(1) / 2
        return z
    if fit is None:
        z = see(some[torch.randperm(len(some), generator=torch.Generator().manual_seed(0))[:60_000].sort().values])
        fit = z.mean(0), torch.linalg.svd(z - z.mean(0), full_matrices=False)[2][:SIZE].T
    return torch.cat([((see(r) - fit[0]) @ fit[1]).cpu() for r in some.split(16384)]), fit


def means(total, end, at):
    """The mean thought over each stretch of the future of the rows `at` [n, 3, SIZE], and whether all of it lies in the same stretch of play.
    total: summed(thoughts)."""
    out, there = torch.zeros(len(at), len(AFTER), total.shape[1]), []
    for h, (after, wide) in enumerate(zip(AFTER, WIDE)):
        first, last = -(-(at + after - wide) // EVERY), (at + after + wide) // EVERY
        there.append(at + after + wide <= end[at])
        ok = there[-1]
        out[ok, h] = ((total[last[ok] + 1] - total[first[ok]]) / (last[ok] - first[ok] + 1)[:, None]).float()
    return out, torch.stack(there, 1)


def summed(z):
    return torch.cat([torch.zeros(1, z.shape[1], dtype=torch.float64), z.double().cumsum(0)])


def nearest(x, centers):
    return torch.cat([torch.cdist(part, centers).argmin(1) for part in x.split(65536)])


def sort_into_kinds(x, kinds, turns=25):
    """k-means. A kind that nobody belongs to starts again at a random row."""
    rng = torch.Generator().manual_seed(0)
    centers = x[torch.randperm(len(x), generator=rng)[:kinds]].clone()
    for _ in range(turns):
        who = nearest(x, centers)
        count = torch.bincount(who, minlength=kinds)
        centers = torch.zeros_like(centers).index_add_(0, who, x) / count.clamp_min(1)[:, None]
        empty = torch.nonzero(count == 0)[:, 0]
        centers[empty] = x[torch.randint(len(x), (len(empty),), generator=rng)]
    return centers


def sort(teacher, folders, kinds, device, name="far"):
    """Writes NAME.npz into each folder. The first folder makes the kinds, the others are sorted into them."""
    teacher, fit, centers = teacher.to(device).eval(), None, None
    for folder in folders:
        inputs, hit, end, goal = stretches(folder)
        z, fit = thoughts(teacher, inputs, device, fit)
        total, end, hit, goal, n = summed(z), torch.from_numpy(end), torch.from_numpy(hit), torch.from_numpy(goal), len(inputs)
        del z
        if centers is None:
            some = torch.nonzero(hit)[:, 0]
            mean, there = means(total, end, some[torch.randperm(len(some), generator=torch.Generator().manual_seed(1))[:100_000]])
            centers = sort_into_kinds(mean[there], kinds)
            inside = float(((mean[there] - centers[nearest(mean[there], centers)]) ** 2).sum(1).mean() / mean[there].var(0).sum())
        kind = torch.full((n, len(AFTER)), -1, dtype=torch.int16)
        for at in torch.arange(n).split(500_000):  # all at once is too much for the memory
            mean, there = means(total, end, at)
            over = ~there & hit[at, None] & (goal[at, None] != 0)
            there &= hit[at, None]
            part = torch.full(there.shape, -1, dtype=torch.int16)
            part[there] = nearest(mean[there], centers).to(torch.int16)
            part[over] = torch.where(goal[at, None].expand_as(over)[over] > 0, kinds, kinds + 1).to(torch.int16)
            kind[at] = part
        np.savez(folder / f"{name}.npz", kinds=kind.numpy(), centers=centers.numpy(), count=kinds)
        share = [round(float((kind[:, i] == k).float().mean()), 3) for i in range(3) for k in (-1, kinds, kinds + 1)]
        used = [len(kind[:, i].unique()) for i in range(3)]
        print(folder, n, "rows. Unknown, own goal scored, other goal scored per horizon:", share, "different ones:", used, "spread left inside a kind:", round(inside, 3), flush=True)


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("teacher")
    ask.add_argument("folders", nargs="+", type=Path)
    ask.add_argument("--kinds", type=int, default=256)
    ask.add_argument("--half-on-cpu", action="store_true")
    ask.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ask.parse_args()
    foresee_ppo.HALF_ON_CPU = a.half_on_cpu
    sort(load(a.teacher, a.device)[0], a.folders, a.kinds, a.device)
    for folder in a.folders:
        goals(folder)


if __name__ == "__main__":
    torch.set_num_threads(1 if "--half-on-cpu" in sys.argv else 4)
    main()
