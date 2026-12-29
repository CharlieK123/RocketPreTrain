"""Prepared rows and checkpoints in Backblaze, so that a new machine goes on where the last one was.

    python remote/keep.py look             what is there, and whether the key may write. It changes nothing
    python remote/keep.py make             every shard with labels: fetched, prepared (prepare_shards.py), packed (packed.py), sent
    python remote/keep.py nexto            the rows of Nexto's own play that are on this computer
    python remote/keep.py bring            all of these rows onto this computer
    python remote/keep.py train RUN ...    the same, then all_improvements.py with the options in place of the dots. Every
                                           checkpoint is sent under the name RUN, and the training begins after the last one there

Any of them can be stopped at any time, or lose its machine: run again, there or on another one, it goes on with what is
missing. `make` loses the shards that it was working on, `train` what it learned after the last checkpoint.

`make` uses all cores and no graphics card. It works in a folder of its own, data/keep, so it needs little of the disk and
nothing of what was on the computer before is changed or deleted. Shards that are prepared here already are only packed and sent.

Nothing in Backblaze is ever changed or deleted: what is there under a name stays, and is skipped. Rows that are made in
another way get another folder, since its name holds the kind of rows and the hash of what they are made of.

It needs a key that may read and write. Both parts are typed into the window, or come from B2_APPLICATION_KEY_ID and
B2_APPLICATION_KEY, and are never printed.
"""
import argparse
import multiprocessing
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]

import get_shards as G  # noqa: E402
import packed  # noqa: E402
import prepare_shards as P  # noqa: E402
from loader import _signature  # noqa: E402

KIND = Path(P.FOLDER).parts[1]  # best-quarter-v2-smooth
ROWS = f"prepared/{KIND}/{_signature()}/{G.RANK}"  # where the shards' rows are in the bucket
NEXTO, RUNS = "prepared/nexto", "runs"
COLLECTED, PLAIN = ("nexto_exact_v3", "nexto_exact_more"), "nexto_plain"  # folders of data with Nexto's play, and with its tidied labels
END = ".rows"
WORK = Path("data/keep")
SENDERS = 8  # shards that are packed and sent at the same time
FAILURES = 3  # shards that couldn't be packed and sent, before `make` stops
SHARD = .85e9  # bytes of disk that a shard needs at most while `make` works on it
MEMORY = 3  # GB for each shard that is prepared, more than with a graphics card
UNPACKED = .27e9
RESERVE = 5e9
CONNECTIONS = 32,


def stop(why):
    sys.exit(f"STOPPED: {why}")


def sign_in(args, write=True):
    store = G.sign_in(args.api)
    if store is None:
        stop("without keys there is nothing to do here.")
    if write and "writeFiles" not in store.may:
        stop("this key may only read. At secure.backblaze.com under Application Keys, add one for the bucket "
             f"{G.BUCKET} with the access Read and Write, and use that.")
    print("Signed in. Nothing more to type.", flush=True)
    return store


def shards_of(store, folder=ROWS):
    """{number: (name, size, SHA-1)} of the packed shards in the bucket."""
    return {int(name[-10:-5]): (name, *about) for name, about in store.list(folder).items() if name.endswith(END)}


# ---------------------------------------------------------------- from replay shards to packed rows

class Line:
    """Shards on their way through this computer: fetched, prepared, packed, sent, gone."""

    def __init__(self, store, wanted, most):
        self.store, self.wanted, self.most = store, wanted, most
        self.lock, self.here, self.ready, self.sent, self.bytes = threading.Lock(), set(), queue.Queue(), 0, 0
        self.pool, self.jobs, self.stopped, self.get, self.start, self.broken = ThreadPoolExecutor(SENDERS), [], None, None, time.monotonic(), 0

    def room(self, i):
        """Whether the next shard may be fetched yet."""
        with self.lock:
            if i not in self.here and len(self.here - self.get.failed.keys()) < self.most:
                self.here.add(i)
            return i in self.here

    def send(self, i, folder, drop):
        """In the background. drop: what is deleted once Backblaze has it."""
        self.jobs.append((i, self.pool.submit(self.pack_and_send, i, folder, drop)))

    def pack_and_send(self, i, folder, drop):
        if self.stopped:
            return
        file = WORK / f"packed/{folder.name}{END}"
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            size, start = packed.pack(folder, file), time.monotonic()
            self.store.add(file, f"{ROWS}/{file.name}")
            took = max(time.monotonic() - start, 1e-9)
            for path in (file, *drop):
                shutil.rmtree(path) if path.is_dir() else path.unlink()
        except G.Refused as e:
            self.stop(str(e))
            raise
        except Exception as e:  # such as a full disk. The shard makes room for the next one, or the download would wait for ever
            print(f"  shard {i} couldn't be packed and sent: {type(e).__name__}: {e}", flush=True)
            with self.lock:
                self.here.discard(i)
                self.broken += 1
            if self.broken >= FAILURES:
                self.stop(f"{self.broken} shards couldn't be packed and sent, so something is wrong with this computer")
            raise
        with self.lock:
            self.here.discard(i)
            self.sent += 1
            self.bytes += size
            print(f"  shard {i:3d} is in Backblaze, {size / 1e6:.0f} MB at {size / took / 1e6:.0f} MB/s | {self.sent} of {len(self.wanted)}, "
                  f"{self.bytes / 1e9:.1f} GB in {(time.monotonic() - self.start) / 60:.1f} minutes", flush=True)

    def stop(self, why):
        """Nothing new is begun."""
        self.stopped = self.stopped or why
        if self.get:
            self.get.stopped = self.get.stopped or why
        while not self.ready.empty():
            self.ready.get()
        self.ready.put(None)


def make(args, store):
    start = time.monotonic()
    print(f"\n=== Shards, from Backblaze to {ROWS}", flush=True)
    found = {files[0].shard: files for files in G.choose(store, WORK, 10 ** 9, 0, (".zst", ".json"))[0]}
    there = shards_of(store)
    missing = [i for i in found if i not in there and (args.only is None or i in args.only)][:args.count]
    print(f"{len(there):,} of them are there as packed rows, {sum(size for _, size, _ in there.values()) / 1e9:.1f} GB. This run makes {len(missing):,} more.", flush=True)
    if not missing:
        return
    own = {i: WORK / P.FOLDER / f"shard_{i:05d}" for i in missing}  # prepared before this was stopped
    ours = [data / P.FOLDER for data in (Path("data"), Path("RocketPreTrain/data"))]
    ours = {i: next((folder / f"shard_{i:05d}" for folder in ours if (folder / f"shard_{i:05d}").is_dir()), None) for i in missing}
    raw = [i for i in missing if not own[i].is_dir() and not ours[i]]
    workers = min(P.team_size(args.workers or max(2, (os.cpu_count() or 2) * 5 // 8), MEMORY), len(raw) or 1)
    free = shutil.disk_usage(".").free
    line = Line(store, missing, max(1, min(2 * workers + SENDERS, int((free - RESERVE) / SHARD))))
    print(f"This computer: {os.cpu_count()} processor threads, {P.free_memory() / 1e9:.0f} GB of free memory, {free / 1e9:.0f} GB of free disk. "
          f"{len(raw):,} shards are fetched and prepared, {workers} at a time, with at most {line.most} on the disk. {len(missing) - len(raw):,} are prepared here already.", flush=True)
    lost = []
    try:
        for i in missing:
            if i not in raw:
                line.send(i, own[i] if own[i].is_dir() else ours[i], [own[i]] if own[i].is_dir() else [])
        if raw:
            lost = fetch_and_prepare(line, found, raw, workers)
    finally:
        line.pool.shutdown(wait=True, cancel_futures=bool(line.stopped))
    for i, job in line.jobs:
        if job.cancelled() or job.exception():
            lost.append(i)
    minutes = (time.monotonic() - start) / 60
    print(f"\n{line.sent:,} shards sent, {line.bytes / 1e9:.1f} GB in {minutes:.1f} minutes"
          + (f", {minutes * 60 / line.sent:.1f} s a shard on {os.cpu_count()} threads. All {len(found):,} would take {minutes / line.sent * len(found) / 60:.1f} hours" if line.sent else "")
          + f". Backblaze has {len(there) + line.sent:,} of {len(found):,}.", flush=True)
    if line.stopped or lost or line.sent < len(missing):
        stop((line.stopped or f"{len(missing) - line.sent} shards are missing{f', {sorted(set(lost))}' if len(set(lost)) < 50 else ''}") + ". Run it again, it goes on from here.")


def fetch_and_prepare(line, found, raw, workers):
    """Returns the shards that couldn't be prepared."""
    for kind in "states", "labels":
        (WORK / G.RANK / kind).mkdir(parents=True, exist_ok=True)
    about = [file for i in raw for file in found[i] if file.path.suffix == ".json" and file.path.parent.name == "states"]
    others = [file for i in raw for file in found[i] if file not in about]
    print("First what is in each shard, then the shards themselves.", flush=True)
    small = G.Download(line.store, about, reserve=RESERVE, connections=CONNECTIONS)
    small.run()
    if small.stopped or small.failed:
        stop(f"the download stopped: {small.stopped or small.failed}. Run it again.")
    line.get = get = G.Download(line.store, others, line.ready.put, RESERVE, CONNECTIONS, 120, line.room)
    for i in raw:
        if i not in get.missing:  # fetched before this was stopped
            line.here.add(i)
            line.ready.put(i)

    def fetch():
        try:
            get.run()
        finally:
            line.ready.put(None)

    def finished(i, well):
        folder, files = WORK / P.FOLDER / f"shard_{i:05d}", [file.path for file in found[i]]
        if well:
            return line.send(i, folder, [folder, *files])
        for file in files:
            file.unlink()
        with line.lock:
            line.here.discard(i)

    thread = threading.Thread(target=fetch, daemon=True)
    thread.start()
    try:
        lost = P.run(WORK, raw, workers, "cpu", line.ready, finished)
    finally:
        get.stopped = get.stopped or "the rest isn't needed any more"
        thread.join()
    return lost


# ---------------------------------------------------------------- Nexto's rows

def nexto_folders(data):
    """{name in the bucket: folder} of the finished parts of Nexto's play and of its tidied labels that are here."""
    return {f"{NEXTO}/{part.relative_to(data).as_posix()}{END}": part for top in (*COLLECTED, *(f"{PLAIN}/{name}" for name in COLLECTED))
            for part in sorted((data / top).glob("*/part_*")) if (part / "complete.json").is_file()}


def nexto_there(store):
    """What the bucket has of them: ({name: about} of the packed parts, {name: about} of the two files beside each collection)."""
    parts, beside = {}, {}
    for name in COLLECTED:
        beside |= store.list(f"{NEXTO}/{name}")
        for top in name, f"{PLAIN}/{name}":
            for split in "train", "validation":
                parts |= store.list(f"{NEXTO}/{top}/{split}")
    return parts, beside


def nexto(args, store):
    data = Path("data")
    parts, beside = nexto_there(store)
    here = nexto_folders(data)
    wanted = {name: folder for name, folder in here.items() if name not in parts}
    print(f"\n=== Nexto's own play: {len(here)} parts and labels are here, {len(parts)} in Backblaze, {len(wanted)} are sent now", flush=True)
    for name in COLLECTED:
        for file in data / name / "manifest.json", data / name / "action_table.npy":
            if (to := f"{NEXTO}/{name}/{file.name}") in beside:
                if file.is_file() and G.sha1_of(file) != beside[to][1]:
                    stop(f"Backblaze has rows of another Nexto collection under {NEXTO}/{name}. Nothing was sent.")
            elif file.is_file():
                store.add(file, to)

    def send(job):
        name, folder = job
        file = WORK / f"packed/{name.removeprefix(NEXTO + '/').replace('/', '-')}"
        file.parent.mkdir(parents=True, exist_ok=True)
        size = packed.pack(folder, file)
        store.add(file, name)
        file.unlink()
        print(f"  {name.removeprefix(NEXTO + '/')}: {size / 1e6:.0f} MB", flush=True)
        return size

    with ThreadPoolExecutor(SENDERS) as pool:
        print(f"{sum(pool.map(send, wanted.items())) / 1e9:.1f} GB sent. Everything of Nexto's that is here is in Backblaze.", flush=True)


# ---------------------------------------------------------------- back onto a computer

def unpack(file, folder):
    packed.unpack(file, folder)
    file.unlink()


def fetch(store, wanted):
    """wanted: {name in the bucket: (size, SHA-1, folder to unpack it to)}."""
    wanted = {name: about for name, about in wanted.items() if not about[2].is_dir()}
    cores = min(os.cpu_count() or 2, max(1, int(P.free_memory() / 1e9)))
    files = [G.File(name, name, WORK / f"packed/{name.replace('/', '-')}", size, sha1) for name, (size, sha1, _) in wanted.items()]
    (WORK / "packed").mkdir(parents=True, exist_ok=True)
    jobs, lock, here = {}, threading.Lock(), set()

    def room(name):
        with lock:
            if name not in here and len(here) < 3 * cores:
                here.add(name)
            return name in here

    def unpacked(name):
        here.discard(name)

    with ProcessPoolExecutor(cores, multiprocessing.get_context("spawn")) as pool:
        def arrived(name):
            jobs[name] = pool.submit(unpack, WORK / f"packed/{name.replace('/', '-')}", wanted[name][2])
            jobs[name].add_done_callback(lambda _: unpacked(name))

        get = G.Download(store, files, arrived, RESERVE, G.CONNECTIONS, room=room)
        for file in files:
            if file.there():
                here.add(file.shard)
                arrived(file.shard)
        get.run()
    bad = {name: job.exception() for name, job in jobs.items() if job.exception()}
    for name, e in bad.items():
        print(f"  {name}: {type(e).__name__}: {e}", flush=True)
    if get.stopped or get.failed or bad:
        stop(f"{get.stopped or f'{len(get.failed) + len(bad)} files are missing'}. Run it again, it goes on from here.")


def bring(args, store):
    data, start = Path("data"), time.monotonic()
    shards = {name: (size, sha1, data / P.FOLDER / f"shard_{i:05d}") for i, (name, size, sha1) in shards_of(store).items() if args.only is None or i in args.only}
    if not shards:
        stop(f"Backblaze has no packed rows in {ROWS}. `make` puts them there.")
    parts, beside = nexto_there(store)
    parts = {name: (size, sha1, data / name.removeprefix(NEXTO + "/").removesuffix(END)) for name, (size, sha1) in parts.items()}
    need = UNPACKED * sum(not about[2].is_dir() for about in shards.values()) + 2.1 * sum(size for size, _, folder in parts.values() if not folder.is_dir())
    free = shutil.disk_usage(".").free
    print(f"\n=== {len(shards):,} shards and {len(parts)} parts of Nexto's play are in Backblaze. What isn't here yet takes {need / 1e9:.0f} of {free / 1e9:.0f} GB of free disk", flush=True)
    if need + RESERVE > free:
        stop(f"that is too little. It needs {(need + RESERVE) / 1e9:.0f} GB.")
    for name, (size, sha1) in beside.items():
        path = data / name.removeprefix(NEXTO + "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        single(store, name, path, size, sha1)
    fetch(store, shards | parts)
    print(f"All rows are here, after {(time.monotonic() - start) / 60:.1f} minutes.", flush=True)


def single(store, name, path, size, sha1):
    """One file, as it is in the bucket."""
    get = G.Download(store, [G.File(name, name, path, size, sha1)], reserve=RESERVE, connections=(4,))
    get.run()
    if get.stopped or get.failed:
        stop(f"{name} couldn't be fetched: {get.stopped or get.failed[name]}")


# ---------------------------------------------------------------- training

class Checkpoints:
    """Sends every checkpoint as soon as it is written, and brings back the last one."""

    def __init__(self, store, run, paths):
        self.store, self.folder, self.paths, self.ended = store, f"{RUNS}/{run}", paths, threading.Event()
        self.there = store.list(self.folder)

    def bring_back(self):
        """The run's last checkpoint, if this computer has none that is further."""
        for path in reversed(self.paths):
            if path.exists():
                return
            if (name := f"{self.folder}/{path.name}") in self.there:
                single(self.store, name, path, *self.there[name])
                print(f"It goes on after {path.name}.", flush=True)
                return

    def look(self):
        """Whether all that is here is sent."""
        for path in self.paths:
            if (name := f"{self.folder}/{path.name}") not in self.there and path.exists():
                try:
                    self.store.add(path, name)
                except FileNotFoundError:  # the training deletes those in the middle of a pass once the next one is done
                    continue
                except (G.Refused, OSError) as e:
                    print(f"{path.name} isn't in Backblaze yet: {e}. It is tried again.", flush=True)
                    return False
                self.there[name] = True
                print(f"{path.name} is in Backblaze.", flush=True)
        return True

    def __enter__(self):
        def watch():
            while not self.ended.wait(1):
                self.look()
        self.thread = threading.Thread(target=watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.ended.set()
        self.thread.join()
        if not self.look():
            print("NOT EVERY CHECKPOINT IS IN BACKBLAZE. Don't give this machine back before that.", flush=True)


def train(args, store):
    import all_improvements as A
    from retrain_v4 import find_data

    how = A.parse([*args.how, "--all"])
    bring(args, store)
    paths = A.checkpoints(Path.cwd(), f"{A.name_of(how)} {how.size}".strip(), "all", how.passes * A.PIECES)
    kept = Checkpoints(store, args.run, paths)
    kept.bring_back()
    if not paths[-1].exists():
        with kept:
            A.train(how, find_data(), str(paths[-1]).removesuffix(f"_{len(paths)}.pt"), paths)
    print(f"\nDONE. The bot is {kept.folder}/{paths[-1].name} in Backblaze.", flush=True)


def look(args, store):
    parts, _ = nexto_there(store)
    there = shards_of(store)
    print(f"This key may write: {'yes' if 'writeFiles' in store.may else 'no'}.\n"
          f"{ROWS}: {len(there):,} packed shards, {sum(size for _, size, _ in there.values()) / 1e9:.1f} GB.\n"
          f"{NEXTO}: {len(parts)} packed parts, {sum(size for size, _ in parts.values()) / 1e9:.1f} GB.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=G.API, help="For testing only")
    what = p.add_subparsers(dest="what", required=True)
    for job in look, nexto:
        what.add_parser(job.__name__).set_defaults(job=job)
    m, b = what.add_parser("make"), what.add_parser("bring")
    for some in m, b:
        some.add_argument("--only", type=int, nargs="+", metavar="N", help="The numbers of the shards that are wanted, instead of all")
    b.set_defaults(job=bring)
    m.add_argument("--count", type=int, help="At most so many shards, to see how long they take")
    m.add_argument("--workers", type=int, default=0, help="Shards that are prepared at the same time")
    m.set_defaults(job=make)
    t = what.add_parser("train")
    t.add_argument("run", help="The run's name in Backblaze")
    t.add_argument("how", nargs=argparse.REMAINDER, help="Options for all_improvements.py")
    t.set_defaults(job=train, only=None)
    args = p.parse_args()
    store = sign_in(args, args.job in (make, nexto, train))
    try:
        args.job(args, store)
    except G.Refused as e:
        stop(f"{e}.")


if __name__ == "__main__":
    main()
