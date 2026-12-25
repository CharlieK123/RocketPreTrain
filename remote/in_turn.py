"""Run several jobs one after the other, so that one double-click fills the night.

    python remote/in_turn.py "remote/more_shards.py --shards 10" remote/same_training.py

A job that fails doesn't keep the next one from running. If one failed, so does this, and the next double-click
runs all of them again. Each has to go on by itself from where it stopped.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def main():
    failed = []
    for n, job in enumerate(sys.argv[1:], 1):
        script, *args = job.split()
        print(f"\n##### Job {n} of {len(sys.argv) - 1}: {job}", flush=True)
        if code := subprocess.run([sys.executable, str(HERE / script), *args]).returncode:
            print(f"\n##### This job stopped with an error (exit code {code}).", flush=True)
            failed.append(job)
    print("\n##### " + (f"Failed: {'; '.join(failed)}" if failed else "All jobs are done."), flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
