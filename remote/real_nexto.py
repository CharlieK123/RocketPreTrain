"""Our bots against the real Nexto: the best shard bot, and the bot that learned from Nexto's own play.

    python remote/real_nexto.py             # watch them
    python remote/real_nexto.py --scores    # 256 games of each, without the viewer

It is the Nexto whose matches the Nexto bot learned from, out of the same folder. It sees the match in its own way, has its
own 90 moves and always plays the one that it finds best. When it made the training data it drew them, close to that
(beta 0.95). Our bots play by their network alone. Both sides decide 15 times a second, and their moves count at once.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import clean_shards as C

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
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import compare_bots
    from all_improvements import title
    from equal_training import V4, line_up
    from more_nexto import same_nexto
    from more_shards import COLLECTED

    C.stage("Rows the older bots learned from, repeats included")
    files, _ = line_up()
    home = files[V4].parent
    taught = [name for name in files if name.startswith("Nexto bot")][-1]
    path = home / f"checkpoint_v4_{BEST.replace(' ', '-')}_{C.SHARDS}-mean_{C.PASSES}.pt"
    if not path.exists():
        C.stop(f"the best shard bot is missing ({path.name}, job 023).")
    best = title(path, BEST)
    files |= {best: path, C.REAL: same_nexto(Path("data") / COLLECTED[0])}
    pairs = [(C.REAL, bot + C.COOL) for bot in (best, taught)]
    book = C.Book(home / "real_nexto-matches.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)
    if args.scores:
        lines = [match["line"] for match in book.play(pairs, args.games)]
        C.stage("Summary")
        print("\n".join(lines), flush=True)
        return

    first = []
    for nexto, bot in pairs:
        line = book.played.get(book.key((nexto, bot), args.games), {"line": ""})["line"]
        first += ["--first", bot, str(files[C.plain(bot)]), nexto, str(files[nexto]), " ".join(line[line.find("won "):line.find(", goals")].split())]
    C.stage("The viewer")
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
