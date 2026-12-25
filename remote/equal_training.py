"""The Nexto bot against the copy of people that saw about as many rows. Then the viewer opens.

In job 007 the copies of people had seen 39M rows and the Nexto bot 5M. Both left a checkpoint after
every pass, so here each pass of "no spin on time" meets the epoch of the Nexto bot that comes closest
in rows. Network, optimiser and batch size are the same, and both pick their moves the same way.
The longest pair also plays with everything equal ("last early jumps"): the copy of people then has no
running mean of its weights, which the Nexto bot doesn't have either, and no rules for the way to a
kick-off ball. Only reads what is there. If the matches fail, the viewer still opens.
"""
import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

import clean_shards as C

BATCH = 2048
FAR = 1.3  # a pair whose rows differ by more than this factor isn't equal training
V4 = "today's V4"


def rows_seen(path):
    """Rows a bot was trained on, repeats included: its optimiser's steps times the batch size."""
    import torch
    return int(torch.load(path, map_location="cpu", weights_only=True)["optimizer"]["state"][0]["step"]) * BATCH


def named(kind, paths):
    """Bots by a name that says how many rows they saw, such as "Nexto bot 35M rows", the shortest training first."""
    return {f"{kind} {rows / 1e6:.0f}M rows": (rows, path) for rows, path in sorted((rows_seen(path), path) for path in paths)}


def line_up():
    """The checkpoints by name, and pairs of a Nexto bot and a copy of people with about as many rows, the longest training first."""
    from retrain_v4 import find_data
    home = find_data().parent
    nexto = next(r / "checkpoints/nexto_exact" for r in (Path.cwd(), home) if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file())
    people = named("no spin on time", home.glob("checkpoint_v4_no-spin-on-time_*-mean_*.pt"))
    taught = named("Nexto bot", nexto.glob("epoch_*.pt"))
    pairs = []
    for name, (rows, path) in (*people.items(), *taught.items()):
        print(f"  {name:28s} {rows:11,}  {path.name}")
    for name, (rows, _) in reversed(people.items()):
        ratio, other = min((max(rows, n) / min(rows, n), other) for other, (n, _) in taught.items())
        if ratio < FAR:
            pairs.append((other, name))
    return {V4: home / "checkpoint_v4_orientfix_1.pt", **{name: path for name, (_, path) in (people | taught).items()}}, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    print("First about 15 minutes of matches, then the viewer opens by itself.")
    summary, first = [], []
    try:
        import compare_bots
        C.stage("Rows each bot learned from, repeats included")
        files, pairs = line_up()
        print("On the way to a kick-off ball the copies of people don't jump and hold full throttle, also in the viewer's first match. "
              "Only \"early jumps\" goes without.")
        b, a = pairs[0]
        for games, matches in ((args.games, [(b + C.CALM, a + C.CALM), (b + C.STEADY, a + C.STEADY), (b + C.CALM, a + C.LAST + C.EARLY)]),
                               (args.games // 2, [(n + C.STEADY, h + C.STEADY) for n, h in (*pairs[1:], (b, V4))])):
            C.stage(f"Matches, {games} games each")
            summary += C.play_all(matches, files, args.device, games, args.steps or compare_bots.STEPS, args.workers)
    except Exception:
        traceback.print_exc()
        print("The matches stopped here. The viewer opens anyway.", flush=True)
    if summary:
        C.stage("Summary")
        print("\n".join(summary), flush=True)
        result = " ".join(summary[0][summary[0].index("won "):summary[0].index(", goals")].split())
        first = ["--first", a + C.CALM, str(files[a]), b + C.CALM, str(files[b]), result]

    C.stage("The viewer")
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first])
    if not summary:
        sys.exit("No match was played.")


if __name__ == "__main__":
    main()
