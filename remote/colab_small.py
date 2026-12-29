"""small_tests.py on Google Colab, with everything that is finished kept in Google Drive.

    import colab_small; colab_small.go()

The notebook small_tests.ipynb does this. go() asks for Drive, installs the simulator and shows what this file prints when it runs as
a program, which is the work itself: it brings back what Drive has, downloads the two shards if their rows aren't there yet, and runs
the list. Every finished part goes into Drive as one file. Colab can take the machine away at any time: Run all goes on from there.

The Backblaze keys come from Colab's Secrets (B2_APPLICATION_KEY_ID and B2_APPLICATION_KEY), and only when the shards have to be
downloaded. They are never printed or saved. At the end the machine is given back, so that it doesn't use up units.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]

WORK, DRIVE = Path("/content/small-tests"), Path("/content/drive")
KEEP = "MyDrive/RocketPreTrain/small-tests"
KEYS = "B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY"
PACKAGES = "zstandard", "rocketsim==2.2.1", "rlgym-api==2.0.0", "rlgym-rocket-league==2.0.1"
SHARDS = 0, 1
NEEDS_KEYS, WRONG_MACHINE, NOT_NOW = 3, 4, 5  # exit codes
CORES = 8  # processor threads that it needs at least. The matches are played on the processor
LONGEST = 45  # minutes that one bot may take up to 50M decisions. The PC has 30, Colab's processors are slower
PATIENCE = 0, 10, 30, 60  # seconds before each time that it tries to read Google Drive
WAIT = 600  # seconds that the machine stays after an error, or waits for the keys


# ---------------------------------------------------------------- in the notebook

def secrets():
    """The keys from Colab's Secrets, "" for one that isn't there or that this notebook may not see."""
    from google.colab import userdata
    found = {}
    for name in KEYS:
        try:
            found[name] = userdata.get(name).strip()
        except Exception:
            found[name] = ""
    return found


def wait_for_keys(refused):
    """Asks for the keys until both are in the Secrets, and other ones than those that Backblaze refused. None if nobody adds them."""
    end, asked = time.monotonic() + WAIT, False
    while time.monotonic() < end:
        keys = secrets()
        if all(keys.values()) and keys != refused:
            return keys
        if not asked:
            print("\n>>> " + ("Backblaze refused these two keys. Please correct them:" if refused else "The two Backblaze keys are needed, this once:") +
                  f"\n    1. Click the key symbol on the left (Secrets).\n    2. Add a secret named {KEYS[0]} with your keyID, and one named {KEYS[1]} with your applicationKey."
                  f"\n    3. Switch on Notebook access for both.\n    It goes on by itself then. It waits {WAIT // 60} minutes.\n", flush=True)
            asked = True
        time.sleep(5)


def install():
    print("Installing the simulator.", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *PACKAGES], check=True)


def follow(command, env, log):
    """Runs it, shows what it prints and writes that into the log in Drive as well. Returns its exit code."""
    job = subprocess.Popen(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                           errors="replace", bufsize=1, start_new_session=True)
    lines, last = [time.strftime("\n##### %Y-%m-%d %H:%M UTC\n", time.gmtime())], 0.

    def write():
        try:
            with open(log, "a", encoding="utf-8") as out:
                out.writelines(lines)
            lines.clear()
        except OSError:
            pass  # Drive doesn't answer. The lines wait for the next time, and the work goes on

    try:
        for line in job.stdout:
            print(line, end="", flush=True)
            lines.append(line)
            if time.monotonic() > last + 10:
                write()
                last = time.monotonic()
        return job.wait()
    finally:
        write()
        for how in signal.SIGTERM, signal.SIGKILL:  # with all the processes that it started
            try:
                os.killpg(job.pid, how)
                job.wait(5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass


def give_back():
    """Waits until everything is in Drive, then ends the session."""
    from google.colab import drive, runtime
    print("Waiting until Google Drive has all files.", flush=True)
    try:
        drive.flush_and_unmount()
    except Exception as e:  # else the machine would go on using units
        print(f"Google Drive didn't answer ({type(e).__name__}: {e}). What it has already is safe.", flush=True)
    print("The machine is given back now, so it uses no more units.", flush=True)
    time.sleep(3)
    runtime.unassign()


def go(*more):
    from google.colab import drive

    if not (DRIVE / "MyDrive").is_dir():
        print("Colab now asks for your Google Drive. Every finished part is kept there, in case the machine is taken away.", flush=True)
        drive.mount(str(DRIVE))
    keep, keys = DRIVE / KEEP, {}
    for folder in keep, WORK:
        folder.mkdir(parents=True, exist_ok=True)
    install()
    plain = {name: value for name, value in os.environ.items() if name not in KEYS} | {"PYTHONUTF8": "1", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    try:
        while (code := follow([sys.executable, "-u", str(HERE / "colab_small.py"), "--keep", str(keep), *more], {**plain, **keys}, keep / "log.txt")) == NEEDS_KEYS:
            keys = wait_for_keys(keys)
            if not keys:
                print("The keys didn't come. Add them, then press Run all again.", flush=True)
                break
        if code == 0:
            print(f"The list is through. For Claude: the lines above, or log.txt from RocketPreTrain/{keep.name} in your Drive.", flush=True)
        elif code not in (NEEDS_KEYS, WRONG_MACHINE, NOT_NOW):
            print(f"\nIt ended early (exit code {code}). Please send Claude the last lines above, or log.txt from RocketPreTrain/{keep.name} in your Drive.\n"
                  f"What is finished is in your Drive. The machine is given back in {WAIT // 60} minutes. The stop button keeps it.", flush=True)
            time.sleep(WAIT)
    except KeyboardInterrupt:
        print("\nStopped. What is finished is in your Drive, and Run all goes on from there. The machine still uses units: Runtime, Disconnect and delete runtime ends that.", flush=True)
        return
    give_back()


# ---------------------------------------------------------------- the work

class Kept:
    """The finished parts of the list in Drive, one tar file for each, because Drive is slow with many small files. Nothing is ever deleted there."""

    def __init__(self, keep, folder):
        self.keep, self.args, self.quiet, self.there = keep, SimpleNamespace(folder=folder), 0., set()  # there: the parts that Drive has
        for place in keep, folder / "done":
            place.mkdir(parents=True, exist_ok=True)

    def unpack(self, part):
        """One part from Drive. An OSError says nothing about the file: Drive didn't answer, or this machine's disk. A TarError does."""
        folder = self.args.folder
        if (folder / f"done/{part}.json").exists():
            return
        scratch = Path(tempfile.mkdtemp(dir=folder))
        try:
            shutil.copyfile(self.keep / f"{part}.tar", scratch / "part.tar")
            try:
                with tarfile.open(scratch / "part.tar") as saved:
                    saved.extractall(scratch / "all", filter="data")
                if not (scratch / f"all/done/{part}.json").is_file():
                    raise tarfile.TarError("its end is missing")
            except tarfile.TarError as e:
                print(f"  {part}.tar in Drive was cut short ({type(e).__name__}: {e}). That part is done again.", flush=True)
                self.there.discard(part)
                return
            for path in sorted((p for p in (scratch / "all").rglob("*") if p.is_file()), key=lambda p: p.parent.name == "done"):  # the note last
                to = folder / path.relative_to(scratch / "all")
                to.parent.mkdir(parents=True, exist_ok=True)
                path.replace(to)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def bring(self):
        """Everything that Drive has and this machine doesn't. OSError if Drive can't be read, also after some patience."""
        def attempt(part):
            try:
                self.unpack(part)
            except OSError as e:
                return e

        left = trouble = None
        for wait in PATIENCE:
            time.sleep(wait)
            try:
                if left is None:
                    names = os.listdir(self.keep)  # glob would take a Drive that doesn't answer for an empty one
                    if "settings.json" in names and not (self.args.folder / "settings.json").exists():
                        self.copy(self.keep / "settings.json", self.args.folder / "settings.json")
                    left = sorted(name[:-4] for name in names if name.endswith(".tar"))
                    self.there = set(left)
                    if left:
                        print(f"Bringing back {len(left)} finished parts from Google Drive.", flush=True)
            except OSError as e:
                trouble = e
                continue
            with ThreadPoolExecutor(8) as pool:
                found = dict(zip(left, pool.map(attempt, left)))
            left = [part for part, error in found.items() if error]
            if not left:
                return
            trouble = found[left[0]]
        raise trouble

    @staticmethod
    def copy(source, to):
        """The file has its real name only once all of it is written."""
        shutil.copyfile(source, to.with_suffix(".part"))
        os.replace(to.with_suffix(".part"), to)

    def save(self):
        """What is new since the last time."""
        from small_tests import made
        if time.monotonic() < self.quiet:
            return
        folder = self.args.folder
        try:
            if (folder / "settings.json").exists() and not (self.keep / "settings.json").exists():
                self.copy(folder / "settings.json", self.keep / "settings.json")
            for note in sorted((folder / "done").glob("*.json"), key=lambda p: p.stat().st_mtime):
                if note.stem in self.there:
                    continue
                part = self.keep / f"{note.stem}.part"
                with tarfile.open(part, "w") as out:
                    for file in made(self.args, note.stem.replace("_", " ")):
                        out.add(file, str(file.relative_to(folder)))
                os.replace(part, self.keep / f"{note.stem}.tar")
                self.there.add(note.stem)
        except OSError as e:
            print(f"      Google Drive doesn't take the finished parts ({type(e).__name__}: {e}). Is it full? The list goes on, and this is tried again every minute.", flush=True)
            self.quiet = time.monotonic() + 60


def shards(data, wanted, api):
    """Downloads them with their labels."""
    import get_shards as G
    keys = [os.environ.pop(name, "") for name in KEYS]
    if not all(keys):
        print(f"The shards {wanted} have to be downloaded.", flush=True)
        sys.exit(NEEDS_KEYS)
    try:
        store = G.Backblaze(*keys, api)
        found, _ = G.choose(store, data, len(SHARDS), first=min(SHARDS), states=G.STATES[:2])
    except G.Refused as e:
        print(f"Backblaze: {e}.", flush=True)
        sys.exit(NEEDS_KEYS)
    files = [file for shard in found for file in shard if file.shard in wanted]
    if lost := set(wanted) - {file.shard for file in files}:
        sys.exit(f"STOPPED: Backblaze doesn't have the shards {sorted(lost)} with their labels.")
    for kind in "states", "labels":
        (data / G.RANK / kind).mkdir(parents=True, exist_ok=True)
    get = G.Download(store, files, connections=(16,))
    print(f"Downloading {get.size / 1e9:.1f} GB, only this once.", flush=True)
    get.run()
    if get.stopped or get.failed:
        sys.exit(f"STOPPED: the download ended early: {get.stopped or get.failed}")


def graphics_card():
    """Its name and memory in GB."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        name, memory = out.splitlines()[0].rsplit(",", 1)
        return name.strip(), float(memory) / 1024
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        return "", 0.


def main():
    from get_shards import API
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog="All other options go to small_tests.py.")
    p.add_argument("--keep", type=Path, required=True, help="the folder in Google Drive")
    p.add_argument("--api", default=API, help="for testing only")
    p.add_argument("--any-machine", action="store_true", help="for testing only")
    args, more = p.parse_known_args()
    from prepare_shards import free_memory

    code = subprocess.run(["git", "-C", str(HERE), "log", "-1", "--format=%h of %cd"], capture_output=True, text=True).stdout.strip()
    cores, (card, memory) = len(os.sched_getaffinity(0)), graphics_card()
    print(f"Code: {code}. This machine: {card or 'no graphics card'}{f' with {memory:.0f} GB' if card else ''}, {cores} processor threads, {free_memory() / 1e9:.0f} GB of free memory, "
          f"{shutil.disk_usage('.').free / 1e9:.0f} GB of free disk.", flush=True)
    if not args.any_machine and (not card or cores < CORES):
        print("\n>>> This machine is the wrong one" + (f": it has only {cores} processor threads, and the matches are played on the processor" if card else ": it has no graphics card") +
              ".\n    Runtime > Change runtime type > L4 > Save, then Run all again. If Colab has no L4 at the moment, it gives a T4 without asking: then try again later.\n", flush=True)
        sys.exit(WRONG_MACHINE)
    beside = max(1, min(8, cores // 3, int(memory // 3)))
    data = Path("data").resolve()
    folder = data / "processed/small-tests"
    try:
        kept = Kept(args.keep, folder)
        kept.bring()
    except OSError as e:
        print(f"\n>>> The finished parts can't be brought back from Google Drive just now ({type(e).__name__}: {e}). Nothing is lost. Press Run all again in a few minutes.\n", flush=True)
        sys.exit(NOT_NOW)
    if wanted := [i for i in SHARDS if not (folder / f"done/rows_{i}.json").exists()]:
        shards(data, wanted, args.api)
    command = [sys.executable, "-u", str(HERE / "small_tests.py"), "--data", str(data), "--longest", str(LONGEST), "--beside", str(beside), *more]
    job = subprocess.Popen(command, env={name: value for name, value in os.environ.items() if name not in KEYS}, stdin=subprocess.DEVNULL)
    while job.poll() is None:
        kept.save()
        time.sleep(1)
    kept.quiet = 0
    kept.save()
    lost = [note.stem for note in (folder / "done").glob("*.json") if note.stem not in kept.there]
    print(f"\n{len(kept.there)} finished parts are in Google Drive, in {'/'.join(args.keep.parts[-2:])}." + (f" These {len(lost)} aren't: {', '.join(lost)}." if lost else ""), flush=True)
    sys.exit(job.returncode or bool(lost))


if __name__ == "__main__":
    main()
