"""Our bots against the real Nexto: the best shard bot, and the bot that learned from Nexto's own play.

    python remote/real_nexto.py             # watch them
    python remote/real_nexto.py --scores    # 256 games of each, without the viewer
    python remote/real_nexto.py --scores --fix magnified    # another bot of all_improvements.py instead, and what each round of practice.py has made of it

It is the Nexto whose matches the Nexto bot learned from, out of the same folder. It sees the match in its own way, has its
own 90 moves and always plays the one that it finds best. When it made the training data it drew them, close to that
(beta 0.95). Our bots play by their network alone, in the viewer at temperature 0.5, in the scored games also at 0.3: in the
lab small bots with Nexto's rows lost to it by 0.9 goals less that way. In the scored games they also play once with both
views, asked about the field and its mirror image: in the lab three pairs of long trained bots with Nexto's rows lost to it by
1.0 goals less (standard error 0.2), others by none. Both sides decide 15 times a second, and their moves count at once.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import all_improvements as A
import clean_shards as C
from practice import after_rounds, trained

BEST = "all improvements smooth"


class RealNexto:
    """Nexto as a player in compare_bots.play and watch.py. It looks at the matches themselves, not at what our bots see."""

    def __init__(self, package):
        from nexto_bc import Teacher
        self.teacher = Teacher(Path(package))

    def act_in(self, matches, cars):
        """Its move in each match, for the car with this number. The same as Teacher.decide, for many matches in one go."""
        import torch

        views = []
        for match, car in zip(matches, cars):
            both = self.teacher.obs.batched_build_obs(self.teacher.encode(match.state)[None])
            self.teacher.obs.add_actions(both, match.previous)
            views.append(both[car])
        with torch.inference_mode():
            odds, _ = self.teacher.actor(tuple(torch.from_numpy(np.concatenate(part)).float() for part in zip(*views)))
        return self.teacher.table[odds.reshape(len(views), -1).argmax(-1).numpy()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", action="store_true", help="Play the scored games instead of opening the viewer")
    p.add_argument("--one", action="store_true", help="With --scores: only the way of picking moves that counts, temperature 0.5. The next run without this plays the others")
    p.add_argument("--fix", help="Instead of the two: the bot with this change of all_improvements.py, and the same bot after each round that practice.py has finished")
    p.add_argument("--all", action="store_true", help="With --fix: the bot that learned from all shards")
    p.add_argument("--passes", type=int, default=A.PASSES)
    p.add_argument("--shards", type=int, default=A.SHARDS)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import compare_bots
    from equal_training import V4, line_up
    from more_nexto import same_nexto
    from more_shards import COLLECTED

    C.stage("Rows the older bots learned from, repeats included")
    files, _ = line_up()
    home = files[V4].parent
    taught = [name for name in files if name.startswith("Nexto bot")][-1]
    path, name = home / f"checkpoint_v4_{BEST.replace(' ', '-')}_{C.SHARDS}-mean_{C.PASSES}.pt", BEST
    if args.fix is not None:
        path, name = trained(home, args)
    if not path.exists():
        C.stop(f"the shard bot is missing ({path.name}).")
    name = A.title(path, A.BIG + name.partition("plain")[2] if args.all else name)  # behind "plain" stands the kind of network
    ours = {name: path}
    if args.fix is None:
        ours[taught] = files[taught]
    else:
        ours |= {after: file for judges in (False, True) for _, file, after in after_rounds(path, name, judges) if file.exists()}
    files |= {**ours, C.REAL: same_nexto(Path("data") / COLLECTED[0])}
    pairs = [(C.REAL, bot + how) for bot in ours for how in ((C.COOL, C.COLDER, C.BOTH) if args.scores and not args.one else (C.COOL,))]
    book = C.Book(home / "real_nexto-matches.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)
    if args.scores:
        lines = [match["line"] for match in book.play(pairs, args.games)]
        C.stage("Summary")
        print("\n".join(lines), flush=True)
        return

    C.stage("The viewer")
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *book.menu(pairs, args.games)], check=True)


if __name__ == "__main__":
    main()
