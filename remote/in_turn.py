"""Run several jobs one after the other, so that one double-click fills the night.

    python remote/in_turn.py "remote/more_shards.py --shards 10" remote/same_training.py

An argument with spaces in it stands in single quotes: "remote/side_by_side.py --networks '1 + 3'".

A job that fails doesn't keep the next one from running. If one failed, so does this, and the next double-click
runs all of them again. Each has to go on by itself from where it stopped.

Nobody is there at night to double-click. So a job that fails after more than AGAIN seconds, such as by a hiccup of the
graphics card, is started again right away. One that fails sooner has something wrong with it.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
AGAIN = float(os.environ.get("CLAUDE_AGAIN_SECONDS", 1800))


def run(script, *args):
    """The job's exit code, once it has finished or fails too soon."""
    while True:
        start = time.monotonic()
        code = subprocess.run([sys.executable, str(HERE / script), *args]).returncode
        if not code or time.monotonic() - start < AGAIN:
            return code
        print(f"\n##### The job stopped with exit code {code}. It goes on from where it was.", flush=True)


def main():
    failed = []
    for n, job in enumerate(sys.argv[1:], 1):
        print(f"\n##### Job {n} of {len(sys.argv) - 1}: {job}", flush=True)
        if code := run(*(word.strip("'") for word in re.findall(r"'[^']*'|\S+", job))):
            print(f"\n##### This job stopped with an error (exit code {code}).", flush=True)
            failed.append(job)
    print("\n##### " + (f"Failed: {'; '.join(failed)}" if failed else "All jobs are done."), flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
