"""Watch the copy of people after all its training against the longest trained Nexto bot. Afterwards 256 games give the score, if wanted."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import clean_shards as C
from equal_training import line_up


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    print("Rows each bot learned from, repeats included:")
    files, _ = line_up()
    people, nexto = ([name for name in files if name.startswith(kind)][-1] for kind in ("no spin on time", "Nexto bot"))
    first = [x for how in (C.STEADY, C.CALM) for x in ("--first", people + how, str(files[people]), nexto + how, str(files[nexto]), "")]
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first], check=True)

    try:
        answer = input(f"Press Enter to play {args.games} quick games of the first match for a score, about 3 minutes, or type q to finish: ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "q":
        import compare_bots
        print("\n".join(C.play_all([(nexto + C.STEADY, people + C.STEADY)], files, args.device, args.games,
                                   args.steps or compare_bots.STEPS, args.workers)))


if __name__ == "__main__":
    main()
