"""Watch the copy of people flick, against the longest trained Nexto bot. Only the viewer, nothing is trained or scored.

It is the same bot as before. Only the way it picks its moves is new: a recorded run-up of a person at kick-offs, and while
the ball lies on its roof its own odds of a jump add up until it jumps and flips (calm.py).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import clean_shards as C
from equal_training import line_up


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    args = p.parse_args()

    print("Rows each bot learned from, repeats included:")
    files, _ = line_up()
    people, nexto = ([name for name in files if name.startswith(kind)][-1] for kind in ("no spin on time", "Nexto bot"))
    pairs = [(people + C.FLICKS, nexto + C.STEADY, ""),
             (people + C.STEADY, nexto + C.STEADY, ""),  # as Charlie saw it
             (people + C.FLICKS, people + C.FLICKS, "")]  # more time on the ball, so more flicks
    print("\nBlue is the copy of people. FLICK in this window means that a car has just flipped with the ball on its roof.")
    first = [x for a, b, result in pairs for x in ("--first", a, str(files[C.plain(a)]), b, str(files[C.plain(b)]), result)]
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
