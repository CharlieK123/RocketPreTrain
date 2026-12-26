"""More of Nexto's own play to learn from: matches of Nexto against itself in the simulator, kept as nexto_bc.py kept the first ones.

    python remote/more_nexto.py

A bot that sees the same rows more than about 12 times learns them by heart, and a night in which a quarter of every batch
is Nexto's play would show the 5M rows that are here more than 30 times. This adds ROWS new ones in a folder of their own,
data/nexto_exact_more, from the same Nexto, with other seeds. all_improvements.py --nexto takes both.

It only uses the processor. Stopped, it goes on after the last finished part of 250,000 rows.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
import clean_shards as C  # noqa: E402
import nexto_bc  # noqa: E402
from more_shards import COLLECTED  # noqa: E402

ROWS, UNSEEN = 10_000_000, 250  # nexto_bc.py wants rows to check with. The first collection has enough of them
SEED = 10_000  # of the first part. The first collection has 123 to 142, and 1,000,123
SIZE = 2 * sum(nexto_bc.DIMS) + 1  # bytes a row


def places():
    """Where a Nexto might be: the usual places first, then every folder of that name up to five deep in the home folder."""
    yield from (Path.cwd() / ".local/nexto", Path.cwd() / "nexto", *Path.cwd().glob("*/.local/nexto"), None)
    home = Path.home()
    print("Nexto isn't in its usual places. Looking through the home folder.", flush=True)
    for folder, inside, _ in os.walk(home):
        deep = len(Path(folder).relative_to(home).parts)
        inside[:] = [d for d in inside if deep < 5 and d not in ("AppData", "node_modules") and (d[0] != "." or d == ".local")]
        if "nexto" in inside:
            yield Path(folder) / "nexto"


def same_nexto(first):
    """The folder with the Nexto that played the first collection."""
    wanted = json.loads((first / "manifest.json").read_text())["teacher"]
    for place in places():
        try:
            package = nexto_bc.find_nexto(place)
        except FileNotFoundError:
            continue
        if {name: nexto_bc.digest(package / name) for name in nexto_bc.REQUIRED} == wanted:
            return package
    C.stop("the Nexto that played the first matches isn't on this PC any more.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=ROWS)
    p.add_argument("--part-rows", type=int, default=250_000)
    p.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    args = p.parse_args()

    first, more = (Path("data") / name for name in COLLECTED)
    if not (first / "manifest.json").is_file():
        C.stop(f"the rows that the Nexto bot learned from are missing ({first}).")
    package = same_nexto(first)
    print(f"This Nexto's files: {', '.join(f'{name} {nexto_bc.digest(package / name)[:12]}' for name in nexto_bc.REQUIRED)}", flush=True)
    there = sum(json.loads(done.read_text())["rows"] for done in more.glob("train/*/complete.json"))
    free = shutil.disk_usage(first).free
    C.stage(f"{args.rows - there:,} more rows of Nexto's own play, {(args.rows - there) * SIZE / 1e9:.1f} of {free / 1e9:.0f} GB")
    if (args.rows - there) * SIZE > free - 5e9:
        C.stop("the disk is too full.")
    subprocess.run([sys.executable, str(HERE.parent / "nexto_bc.py"), "collect", "--nexto-dir", str(package), "--data", str(more), "--samples", str(args.rows),
                    "--val-samples", str(UNSEEN), "--part-rows", str(args.part_rows), "--seed", str(SEED), "--workers", str(args.workers)], check=True)


if __name__ == "__main__":
    main()
