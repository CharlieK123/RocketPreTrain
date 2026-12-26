"""Watch the longest trained copy of people against the longest trained Nexto bot. Only the viewer, nothing is trained or scored.

First with the same rules of ours on both sides, then both by their network alone, then with the rules only for the copy
of people. The window says before each match which of these it is.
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
    pairs = [(people + C.FLICKS, nexto + C.FLICKS, ""),
             (people + C.COOL, nexto + C.COOL, ""),
             (people + C.FLICKS, nexto + C.STEADY, ""),
             (people + C.FLICKS, people + C.FLICKS, "")]
    print("\nBlue is the copy of people. FLICK in this window means that a car has just flipped with the ball on its roof.")
    first = [x for a, b, result in pairs for x in ("--first", a, str(files[C.plain(a)]), b, str(files[C.plain(b)]), result)]
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
