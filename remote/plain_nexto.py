"""New labels for Nexto's own play: what Nexto does when it sees only what our bot sees.

    python remote/plain_nexto.py

Nexto is told its own last move, and our bot's 234 inputs don't hold that one. Without it another move is Nexto's likeliest
in 4 of 10 rows, so a good part of the old labels looks like chance to our bot. Nexto can do without: told only whether its
car still pushes up from a jump, which our bot sees too, it plays as well as usual. This asks that Nexto about every row
that nexto_bc.py and more_nexto.py have kept.

Its 12 likeliest moves and their odds go to data/nexto_plain. The rows and their old labels stay as they are.
all_improvements.py --nexto --plain learns from the new ones. It only uses the processor. Stopped, it goes on after the last
finished part.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
import clean_shards as C  # noqa: E402
import nexto_bc  # noqa: E402
from every_play import TOP  # noqa: E402
from more_shards import COLLECTED, nexto_parts  # noqa: E402

PLAIN = "nexto_plain"
SIZE = 1024  # rows that Nexto is asked about in one go
CHECKED, APART = 20, .02  # so many times SIZE rows show whether the old labels fit, and how far off they may be, beside chance
JUMP = nexto_bc.FIELDS.index("jump")


def answers(part):
    """The folder with the new labels of a part of data/nexto_exact_v3 or data/nexto_exact_more."""
    return part.parents[2] / PLAIN / part.relative_to(part.parents[2])


class PlainNexto(nexto_bc.Teacher):
    """The Nexto that played the rows, asked about them instead of a match."""

    def __init__(self, package):
        from bc_loader import IS_BIG, PAD_XY

        super().__init__(Path(package))
        places = np.array(self.obs._boost_locations, np.float32)
        apart = np.linalg.norm(places[:, None, :2] - PAD_XY, axis=-1)
        self.order = apart.argmin(1)  # its pads in the order of ours
        if len(set(self.order)) < 34 or apart.min(1).max() > 3 or (np.asarray(IS_BIG)[self.order] != self.obs._boost_types).any():
            raise ValueError("Nexto's boost pads aren't ours")
        self.pads = places

    def view(self, rows):
        """What Nexto's own NextoObsBuilder shows it of the match, from our inputs: its question (its car, and its last move,
        still empty) and the 37 things it looks at, which are both cars, the ball and the pads. Our inputs show each car the
        field as if it played blue, and so does Nexto's."""
        me, other, ball, _, pads = np.split(rows.astype(np.float32), np.cumsum(nexto_bc.DIMS)[:-1], 1)
        ahead, up = me[:, 9:12], me[:, 12:15]
        axes = np.stack((ahead, np.cross(up, ahead), up), 1)

        def on_field(v):
            """A direction that our inputs give as its car sees it."""
            return np.einsum("nij,ni->nj", axes, v)

        seen = np.zeros((len(rows), 37, 24), np.float32)
        seen[:, 0, :2] = seen[:, 1, 2] = seen[:, 2, 3] = seen[:, 3:, 4] = 1  # itself, on its own side. The other car, the ball, the pads
        place, speed = me[:, :3] * [4096, 6000, 2044] / 2300, on_field(me[:, 3:6])
        seen[:, 0, 5:20] = np.concatenate((place, speed, ahead, up, on_field(me[:, 6:9])), 1)
        seen[:, 1, 5:20] = np.concatenate([on_field(other[:, a:a + 3]) for a in (0, 3, 9, 12, 6)], 1)
        seen[:, 2, 5:11] = np.concatenate([on_field(ball[:, a:a + 3]) for a in (0, 3)], 1)
        seen[:, 2, 17:20] = on_field(ball[:, 6:9])
        seen[:, 1:3, 5:8] *= 5120 / 2300  # from here on places are how far away they are
        seen[:, 1:3, 8:11] += speed[:, None]
        seen[:, 3:, 5:8] = self.pads / 2300 - place[:, None]
        for k, car in enumerate((me, other)):
            seen[:, k, 20], seen[:, k, 22] = car[:, 15], car[:, 16]
            seen[:, k, 23] = car[:, 16:18].max(1)  # on its wheels it has a flip, which our inputs leave out
        seen[:, 1, 21] = other[:, 20]
        seen[:, 3:, 20], seen[:, 3:, 21] = .12 + .88 * self.obs._boost_types, pads[:, 1::5][:, self.order] <= 0
        question = np.zeros((len(rows), 1, 32), np.float32)
        question[:, 0, :24] = seen[:, 0]
        seen[:, 0, 5:8] = 0
        turn = np.arctan2(ahead[:, :1], ahead[:, 1:2])[..., None]  # it looks at everything along its own nose
        x, y = seen[..., 5:20:3].copy(), seen[..., 6:20:3].copy()
        seen[..., 5:20:3], seen[..., 6:20:3] = np.cos(turn) * x - np.sin(turn) * y, np.sin(turn) * x + np.cos(turn) * y
        return question, seen, np.zeros(seen.shape[:2], np.float32)

    def odds(self, rows, beta, last=None):
        """The odds of its 90 moves in these rows, as sharp as when it played them. last: its last moves, by default none but
        the jump button that goes with an input of ours."""
        import torch

        question, seen, mask = self.view(rows)
        if last is None:
            question[:, 0, 24 + JUMP] = rows[:, 18] > .5
        else:
            question[:, 0, 24:] = last
        with torch.inference_mode():
            z, _ = self.actor(tuple(map(torch.from_numpy, (question, seen, mask))))
            return (z.reshape(len(rows), len(self.table)) * float(np.log((1 + beta) / (1 - beta)) / np.log(3))).softmax(-1).numpy()

    def fits(self, x, did, beta):
        """How likely this Nexto finds the moves that were played, how likely it finds its own on average, and whether the two
        are the same. With its last move they are, if these are the rows of this Nexto and they are read as they were written.
        In the 250 rows of more_nexto.py's validation chance alone can put them further apart than APART. The two cars' rows
        take turns, so its last move is two rows up."""
        pieces, found = np.arange(0, len(x), SIZE), []
        pieces = pieces[np.linspace(0, len(pieces) - 1, min(CHECKED, len(pieces))).astype(int)]
        for a in pieces:
            rows, moves = x[a:a + SIZE].astype(np.float32), did[a:a + SIZE]
            usual = (rows[:, 46] < .5) & (rows[:, 59] > .5)  # nobody is demolished, so nobody's row is missing, and no kick-off
            near = np.linalg.norm((rows[2:, :3] - rows[:-2, :3]) * [4096, 6000, 2044], axis=1) < 2300 * nexto_bc.TICKS / 120 + 20
            k = np.flatnonzero(usual[2:] & usual[1:-1] & usual[:-2] & near) + 2
            odds = self.odds(rows[k], beta, self.table[moves[k - 2]])
            found.append((odds[np.arange(len(k)), moves[k]], (odds ** 2).sum(1)))
        real, own = (np.concatenate(v) for v in zip(*found))
        if len(real) < .25 * min(len(x), len(pieces) * SIZE):
            raise RuntimeError("Too few rows in which both cars drive on")
        chance = (real - own).std() / len(real) ** .5
        return float(real.mean()), float(own.mean()), abs((real - own).mean()) < max(APART, 4 * chance)


def relabel(job):
    """The new labels of one part."""
    import torch

    package, part, beta = job
    torch.set_num_threads(1)
    nexto, to = PlainNexto(package), answers(part)
    x, did = nexto_bc.check_part(part, json.loads((part / "complete.json").read_text())["rows"])
    real, own, same = nexto.fits(x, did, beta)
    if not same:
        raise RuntimeError(f"{part}: Nexto finds the kept moves {real:.3f} likely, its own {own:.3f}. So these rows aren't read as they were written")
    moves, odds, played = np.empty((len(x), TOP), np.uint8), np.empty((len(x), TOP), np.float16), 0
    for a in range(0, len(x), SIZE):
        p = nexto.odds(x[a:a + SIZE], beta)
        moves[a:a + SIZE] = best = np.argsort(-p, 1)[:, :TOP]
        odds[a:a + SIZE] = np.take_along_axis(p, best, 1)
        played += (best[:, 0] == did[a:a + SIZE]).sum()
    to.mkdir(parents=True, exist_ok=True)
    np.save(to / "moves.npy", moves)
    np.save(to / "odds.npy", odds)
    nexto_bc.atomic_json(to / "complete.json", {"rows": len(x), "beta": beta, "fits": [real, own], "played_is_likeliest": played / len(x),
                                                "teacher": {name: nexto_bc.digest(Path(package) / name) for name in nexto_bc.REQUIRED}})
    return part, len(x), real, own


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    args = p.parse_args()

    from more_nexto import same_nexto

    data = Path("data")
    parts = [part for split in ("train", "validation") for part, _ in nexto_parts(split)]
    if not parts:
        C.stop(f"the rows that the Nexto bot learned from are missing ({data / COLLECTED[0]}).")
    left = [part for part in parts if not (answers(part) / "complete.json").is_file()]
    rows = sum(json.loads((part / "complete.json").read_text())["rows"] for part in left)
    C.stage(f"New labels for {rows:,} rows of Nexto's own play, {len(parts) - len(left)} of {len(parts)} parts are done")
    if not left:
        return
    package = str(same_nexto(data / COLLECTED[0]))
    beta = {name: json.loads((data / name / "manifest.json").read_text())["beta"] for name in {part.parts[1] for part in left}}
    jobs = [(package, part, beta[part.parts[1]]) for part in left]
    if rows * 4 * TOP > shutil.disk_usage(data).free - 5e9:
        C.stop("the disk is too full.")
    start, done = time.monotonic(), 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs))), mp_context=multiprocessing.get_context("spawn")) as pool:
        for job in as_completed([pool.submit(relabel, job) for job in jobs]):
            part, n, real, own = job.result()
            done += n
            print(f"{part}: with its last move Nexto finds the kept moves {real:.3f} likely, its own {own:.3f}. {done:,} of {rows:,} rows, {C.minutes(start)}", flush=True)


if __name__ == "__main__":
    main()
