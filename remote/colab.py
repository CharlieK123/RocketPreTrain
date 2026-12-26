"""The big run on Google Colab: everything between Backblaze and the finished bot, with every result kept in Google Drive.

    python remote/colab.py --keep /content/drive/MyDrive/RocketPreTrain --units 90

colab_start.py calls this from the notebook. It runs in an empty folder and goes through these steps, each of which
leaves its results in the --keep folder at once. Colab can take the machine away at any time. Run again on a new one, on
any kind of GPU or on none, it fetches them from there and goes on:

  speed      how fast this GPU trains our network, plain and compiled, on made-up batches. From that and the prices that
             Colab's users have measured it works out hours and units, and how many passes the units allow
  shards     from Backblaze, and prepared (prepare_shards.py), GROUP at a time, since the disk doesn't hold them all
  Nexto      its own play against itself, all of it made here (nexto_bc.py), and tidied labels for it (plain_nexto.py)
  training   all_improvements.train, the same as on the PC, with a checkpoint every quarter of a pass

Without a GPU it ends before the training. A checkpoint of the PC in the --keep folder is taken over as well, and the
other way round.
"""
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]

import numpy as np  # noqa: E402

import clean_shards as C  # noqa: E402
import get_shards as G  # noqa: E402
import prepare_shards as P  # noqa: E402

SHARDS, CHECK = 110, 10  # shards 0 to 109. Number 10 only checks the bot
GROUP = 24  # shards that are on the disk at a time before they are prepared, 10 GB
NEXTO, UNSEEN, PART = 15_000_000, 250_000, 250_000  # rows of Nexto's play to learn from, to check with, and in one part
PLAYS = 1.04e6  # best plays of a shard, about
WORK = 214, 1 / 800  # seconds of one of Colab's cores for a shard, and for a row of Nexto's play with its labels (measured on a 2.3 GHz Xeon)
PRICE = {"A100": 13.1, "L4": 2.4, "T4": 1.3, "H100": 18, "RTX PRO 6000": 12.4, "": .15}  # units an hour, from users' reports up to December 2026
PASSES = 5, 4, 3  # the most that the units and the time allow. A training that has begun keeps its number
LONGEST = 11  # hours. Colab ends a session after 12
WRONG_KEYS = 3  # exit code


class Kept:
    """The folder in Google Drive. Folders are kept as one file each, because Drive is slow with many small ones."""

    def __init__(self, folder):
        self.folder, self.pool, self.running = folder, ThreadPoolExecutor(4), []
        folder.mkdir(parents=True, exist_ok=True)

    def save(self, source, name, drop=False):
        """In the background. A file has its real name only once all of it is written. drop: delete the source after that."""
        def work():
            to = self.folder / name
            to.parent.mkdir(parents=True, exist_ok=True)
            part = to.with_name(to.name + ".part")
            if source.is_dir():
                with tarfile.open(part, "w") as out:
                    out.add(source, source.name)
            else:
                shutil.copyfile(source, part)
            os.replace(part, to)
            if drop:
                shutil.rmtree(source)
        self.running.append(self.pool.submit(work))

    def wait(self):
        for job in self.running:
            job.result()
        self.running = []

    def restore(self, pattern, to, right):
        """Unpack what is kept, several at once, unless it is there already. right(folder) says whether it is complete."""
        def work(file):
            folder = to / file.stem
            if folder.exists():
                return True
            scratch = to / f"{file.stem}.unpacked"
            shutil.rmtree(scratch, ignore_errors=True)
            try:
                with tarfile.open(file) as saved:
                    saved.extractall(scratch, filter="data")
                if not right(scratch / file.stem):
                    raise ValueError("it isn't complete")
                (scratch / file.stem).rename(folder)
                return True
            except (OSError, ValueError, KeyError, tarfile.TarError) as e:
                print(f"  {file.name} can't be used ({type(e).__name__}: {e}). It is made again.", flush=True)
                return False
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
        to.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            return sum(pool.map(work, sorted(self.folder.glob(pattern))))


def whole_tar(file):
    try:
        with tarfile.open(file) as saved:
            return bool(saved.getmembers())
    except (OSError, tarfile.TarError):
        return False


def whole_shard(folder):
    rows = json.loads((folder / "manifest.json").read_text())["rows"]
    return all(len(np.load(folder / f"{name}.npy", mmap_mode="r")) == rows for name in ("inputs", "moves", "odds", "plans", "how_good"))


def whole_part(folder):
    rows = json.loads((folder / "complete.json").read_text())["rows"]
    return all(len(np.load(folder / f"{name}.npy", mmap_mode="r")) == rows for name in ("obs", "actions"))


# ---------------------------------------------------------------- how fast, and how dear

def machine(device):
    import torch
    name = torch.cuda.get_device_name() if device == "cuda" else ""
    kind = next(k for k in PRICE if k in name)
    cores = len(os.sched_getaffinity(0))
    print(f"This machine: {name or 'no GPU'}, {cores} processor cores, {P.free_memory() / 1e9:.0f} GB of free memory, "
          f"{shutil.disk_usage('.').free / 1e9:.0f} GB of free disk.", flush=True)
    return name, PRICE[kind], cores


def speed(device, warm=60, seconds=8, every=20):
    """The way to run the network that is fastest on this GPU, and the seconds a step takes."""
    import torch
    import torch.nn.functional as F
    from all_improvements import BATCH, KEPT, RATE, TOP, Plays
    from learned_kick_offs import rows
    from main import Model
    from model.train import Optimise

    made = rows(8 * BATCH)
    n = len(made["move"])
    odds = torch.eye(1, TOP).repeat(n, 1)
    pool = [v.to(device) for v in (torch.from_numpy(made["inputs"][:, KEPT].astype(np.float16)), torch.from_numpy(made["move"])[:, None].repeat(1, TOP), odds.half(),
                                   torch.full((n,), -1), torch.full((n,), -1), torch.full((n,), .75))]
    plays = Plays([], plans=(True, False), air=False, device=device)
    same = plays.batch(*(v[:BATCH] for v in pool))
    done = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)

    def run(mode):
        torch.manual_seed(67)
        model = Model(sight=True, fine=True).to(device).scale_to(torch.from_numpy(made["inputs"]).to(device))
        found, order = {}, torch.Generator(device).manual_seed(1)

        def batches(epoch):
            for k in itertools.count():
                if k == warm:
                    with torch.no_grad():
                        found["loss"] = F.cross_entropy(model(*same.objects).float(), same.top1).item()
                    done()
                    start = time.perf_counter()
                elif k > warm and not (k - warm) % every:
                    done()
                    took = time.perf_counter() - start
                    if took > seconds:
                        found["seconds"] = took / (k - warm)
                        return
                chosen = torch.randint(n, (BATCH,), generator=order, device=device)
                yield plays.batch(*(v[chosen] for v in pool))

        with tempfile.TemporaryDirectory() as tmp:
            Optimise(epochs=1, minibatch_size=BATCH, shards=batches, model=model, device=device, log_every=10 ** 9, checkpoint_prefix=f"{tmp}/speed",
                     average=C.AVERAGE, mirror=True, muon=True, lr=RATE, compile_model=mode)
        return found

    best, plain = None, None
    for mode, name in (False, "plain"), (True, "compiled"), ("reduce-overhead", "compiled and recorded"):
        try:
            found = run(mode)
        except Exception:
            traceback.print_exc()
            print(f"  {name}: doesn't run here, so it stays out.", flush=True)
            continue
        finally:
            if device == "cuda":
                torch.cuda.empty_cache()
        plain = plain or found
        right = abs(found["loss"] - plain["loss"]) < .05 + .1 * plain["loss"]
        print(f"  {name}: {BATCH / found['seconds']:,.0f} rows a second, loss after {warm} steps {found['loss']:.3f}{'' if right else '. That is another one than plain, so it stays out'}", flush=True)
        if right and (best is None or found["seconds"] < best["seconds"]):
            best = {"mode": mode, "seconds": found["seconds"]}
    if best is None:
        C.stop("the training doesn't run on this GPU.")
    return best


def hours(seconds, passes, rows):
    from all_improvements import BATCH, NEXTO as SHARE
    return passes * rows / (BATCH - SHARE) * (seconds * 1.08 + .001) / 3600  # reading the rows, and the check after every quarter


def choose_passes(found, price, first, units, rows, gpu):
    """As many passes as time and units allow. first: hours until the training can begin."""
    choice = None
    for passes in PASSES:
        long = hours(found["seconds"], passes, rows)
        cost = (first + long) * price
        fits = cost < .9 * units and first + long < LONGEST
        print(f"  {passes} passes: {first:.1f} hours to prepare and {long:.1f} to train, about {cost:.0f} of your {units:g} units{'' if fits else ' (too much)'}", flush=True)
        choice = choice or (passes if fits else None)
    if not choice:
        C.stop(f"that is too long or too dear on a {gpu}. Pick another GPU under Runtime, Change runtime type: A100 is the fastest, L4 the cheapest for this.")
    return choice


# ---------------------------------------------------------------- rows

def signed_in(api):
    """Backblaze, or the end with WRONG_KEYS if it is the keys' fault that it doesn't let us in."""
    keys = [os.environ.pop(name, "").strip() for name in ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY")]
    try:
        if not all(keys):
            raise G.Refused("One of the two keys is missing")
        store = G.Backblaze(*keys, api)
        store.list(f"v2-15hz/{G.RANK}")
        return store
    except G.Refused as e:
        if any(sign in str(e) for sign in ("missing", "with 400", "with 401", "with 403", "cannot see")):
            print(f"{e}.", flush=True)
            sys.exit(WRONG_KEYS)
        C.stop(f"Backblaze can't be reached: {e}")


def shards(args, data, kept, device, here):
    """All shards prepared and kept. here: in data as well, for the training. A machine without a GPU has too little disk for that."""
    made = [data / P.FOLDER / f"shard_{i:05d}" for i in range(args.shards)]
    in_drive = [kept.folder / f"rows/{folder.name}.tar" for folder in made]

    def keep(i):
        kept.save(made[i], f"rows/{made[i].name}.tar", drop=not here)

    if here:
        kept.restore("rows/shard_*.tar", data / P.FOLDER, whole_shard)
        missing = [i for i, folder in enumerate(made) if not folder.exists()]
    else:
        with ThreadPoolExecutor(8) as pool:
            missing = [i for i, (folder, whole) in enumerate(zip(made, pool.map(whole_tar, in_drive))) if not whole and not folder.exists()]
    for i, folder in enumerate(made):
        if folder.exists() and not in_drive[i].exists():
            keep(i)  # an earlier start on this machine was stopped before that
    print(f"{args.shards - len(missing)} prepared shards are here, {len(missing)} have to be made.", flush=True)
    if not missing:
        return
    store = signed_in(args.api)
    G.OLD = 0  # the PC had the first ten already
    G.STATES = tuple(e for e in G.STATES if e != ".events.bin")  # nothing here reads those
    for kind in ("states", "labels"):
        (data / G.RANK / kind).mkdir(parents=True, exist_ok=True)
    found = {files[0].shard: files for files in G.choose(store, data, args.shards)[0]}
    if lost := [i for i in missing if i not in found]:
        C.stop(f"Backblaze doesn't have the shards {lost} with their labels.")

    def fetch(group):
        get = G.Download(store, [file for i in group for file in found[i]], reserve=8e9, connections=(32,))
        get.run()
        if get.stopped or get.failed:
            raise RuntimeError(f"The download stopped: {get.stopped or get.failed}")

    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")  # for the processes: each has one core
    workers = max(1, min(P.WORKERS, args.cores - 1, int((P.free_memory() / 1e9 - 1) / P.MEMORY)))
    groups = [missing[k:k + args.group] for k in range(0, len(missing), args.group)]
    with ThreadPoolExecutor(1) as loader:
        coming = loader.submit(fetch, groups[0])
        for n, group in enumerate(groups, 1):
            coming.result()
            if n < len(groups):
                coming = loader.submit(fetch, groups[n])  # while this group is prepared
            print(f"Group {n} of {len(groups)}: preparing shards {group[0]} to {group[-1]} with {workers} processes and {max(1, (os.cpu_count() or 2) - 1)} helpers.", flush=True)
            failed = P.run(data, group, workers, device)
            for i in group:
                if i not in failed:
                    keep(i)
                    for file in found[i]:
                        file.path.unlink()
            if failed:
                C.stop(f"the shards {failed} couldn't be prepared. Run it again.")


def whole_labels(folder):
    rows = json.loads((folder / "complete.json").read_text())["rows"]
    return all(len(np.load(folder / f"{name}.npy", mmap_mode="r")) == rows for name in ("moves", "odds"))


def in_parts(folder, place, wanted, whole, kept, what, begin, about=()):
    """Brings back the parts of a folder that are kept under this name in Drive. If some are missing, it runs a program that makes
    them, and keeps each as soon as it is finished. about: files beside the parts."""
    for name in about:
        if (kept.folder / place / name).is_file() and not (folder / name).exists():
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(kept.folder / place / name, folder / name)
    for split in "train", "validation":
        kept.restore(f"{place}/{split}/part_*.tar", folder / split, whole)

    def ready(name):
        return (folder / name / "complete.json").is_file()

    there = {name for name in wanted if ready(name)}
    for name in there:
        if not (kept.folder / f"{place}/{name}.tar").exists():
            kept.save(folder / name, f"{place}/{name}.tar")
    print(f"{len(there)} of {len(wanted)} parts of {what} are here.", flush=True)
    if len(there) == len(wanted):
        return
    if not Path("nexto").is_dir():
        C.stop("Nexto itself is missing. Open the notebook that Claude sent you, not another one.")
    job, kept_too = subprocess.Popen([sys.executable, *map(str, begin)]), set()
    try:
        while len(there) < len(wanted):
            ended = job.poll() is not None
            for name in about:
                if (folder / name).is_file() and name not in kept_too:
                    kept_too.add(name)
                    kept.save(folder / name, f"{place}/{name}")
            for name in wanted:
                if name not in there and ready(name):
                    there.add(name)
                    kept.save(folder / name, f"{place}/{name}.tar")
            if ended:
                break
            time.sleep(2)
        if job.wait():
            C.stop(f"{what} couldn't be made. The reason stands above.")
    finally:
        job.kill()


def nexto(args, data, kept):
    """Nexto's own play, and the labels that it gives it when it sees only what our bot sees. Both are kept."""
    if args.nexto_dir and not Path("nexto").is_dir():  # where plain_nexto.py looks for it
        shutil.copytree(args.nexto_dir, "nexto")
    first = data / "nexto_exact_v3"
    parts = [f"train/part_{k:04d}" for k in range(-(-args.nexto // args.part))] + [f"validation/part_{k:04d}" for k in range(-(-args.unseen // args.part))]
    in_parts(first, "nexto", parts, whole_part, kept, "Nexto's play", [
        HERE.parent / "nexto_bc.py", "collect", "--nexto-dir", Path("nexto").resolve(), "--data", first, "--samples", args.nexto,
        "--val-samples", args.unseen, "--part-rows", args.part, "--workers", args.cores], ("manifest.json", "action_table.npy"))
    in_parts(data / "nexto_plain/nexto_exact_v3", "nexto_plain", parts, whole_labels, kept, "the labels for it", [HERE / "plain_nexto.py", "--workers", args.cores])


# ---------------------------------------------------------------- training

class Checkpoints:
    """Copies every checkpoint to Drive as soon as it is written, and brings back the last one."""

    def __init__(self, paths, kept):
        self.paths, self.kept, self.saved, self.ended = paths, kept, set(), threading.Event()

    def bring_back(self):
        import torch
        for path in reversed(self.paths):
            file = self.kept.folder / path.name
            if file.is_file():
                try:
                    shutil.copyfile(file, path)
                    torch.load(path, map_location="cpu", weights_only=True)["optimizer"]
                    self.saved.add(path)
                    print(f"It goes on after {path.name}.", flush=True)
                    return
                except Exception as e:
                    path.unlink(missing_ok=True)
                    print(f"{path.name} in your Drive can't be read ({type(e).__name__}), so it takes the one before.", flush=True)

    def look(self):
        for path in self.paths:
            if path not in self.saved and path.exists():
                self.saved.add(path)
                self.kept.save(path, path.name)

    def __enter__(self):
        def watch():
            while not self.ended.wait(2):
                self.look()
        self.thread = threading.Thread(target=watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.ended.set()
        self.thread.join()
        self.look()
        self.kept.wait()


def names(passes):
    """The checkpoints' names, as all_improvements.py --all --nexto --plain has them on the PC."""
    from all_improvements import NAME, PIECES
    prefix = f"checkpoint_v4_{NAME.replace(' ', '-')}-with-Nexto-plain_all-mean"
    return [f"{prefix}_{n}.pt" for n in range(1, passes * PIECES + 1)]


def train(args, data, kept, passes, found, device):
    import all_improvements as A
    from every_play import Plays

    paths = [Path.cwd() / name for name in names(passes)]
    prefix = str(paths[-1]).removesuffix(f"_{len(paths)}.pt")
    how = argparse.Namespace(all=True, nexto=A.NEXTO, plain=True, passes=passes, shards=args.check, fewest=args.shards - 1, lessons=args.lessons, device=device)
    Plays.background = True
    check = Checkpoints(paths, kept)
    check.bring_back()
    if paths[-1].exists():
        return paths[-1]
    with check:
        mode, begun = found["mode"], len(check.saved)
        while True:
            try:
                A.train(how, data, prefix, paths, prepared=True, compile_model=mode, seconds=found["seconds"])
                break
            except Exception:
                traceback.print_exc()
                if not mode and len(check.saved) == begun:  # it wouldn't get any further the next time either
                    raise
                mode, begun = False, len(check.saved)
                print("\nThe training stopped with the error above. It goes on after the last checkpoint, with the plain network.", flush=True)
    return paths[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep", type=Path, required=True, help="The folder in Google Drive")
    p.add_argument("--units", type=float, default=90, help="Colab's units that are left")
    p.add_argument("--passes", type=int, default=0, help="Without it, as many as units and time allow")
    p.add_argument("--nexto-dir", help="The folder with Nexto itself, only needed until its play is made")
    p.add_argument("--shards", type=int, default=SHARDS)
    p.add_argument("--check", type=int, default=CHECK, help="This shard only checks the bot")
    p.add_argument("--group", type=int, default=GROUP)
    p.add_argument("--nexto", type=int, default=NEXTO)
    p.add_argument("--unseen", type=int, default=UNSEEN)
    p.add_argument("--part", type=int, default=PART)
    p.add_argument("--lessons", type=int, default=0, help="Steps of the training, for testing only")
    p.add_argument("--quick", action="store_true", help="A short speed test, for testing only")
    p.add_argument("--api", default=G.API, help="For testing only")
    args = p.parse_args()
    import torch

    data, kept, device = Path.cwd() / "data", Kept(args.keep), "cuda" if torch.cuda.is_available() else "cpu"
    begin = time.monotonic()
    C.stage("1 of 4: this machine")
    gpu, price, args.cores = machine(device)
    file = kept.folder / "plan.json"
    plan = json.loads(file.read_text()) if file.is_file() else {}
    done = [n for n in names(max(PASSES)) if (kept.folder / n).is_file()]
    if done and "passes" not in plan:
        plan["passes"] = max(PASSES)  # it began on the PC
    if args.passes:
        plan["passes"] = args.passes
    rows_kept, parts_kept = len(list(kept.folder.glob("rows/shard_*.tar"))), len(list(kept.folder.glob("nexto/train/part_*.tar")))
    first = (max(0, args.shards - rows_kept) * WORK[0] + max(0, args.nexto - parts_kept * args.part) * WORK[1]) / args.cores / 3600 * 1.1 + .15
    found = None
    if gpu or args.quick:
        found = plan.get("speed", {}).get(gpu)
        if not found:
            print("How fast it trains here, about 4 minutes:", flush=True)
            found = speed(device, *(2, .1, 1) if args.quick else ())
            plan.setdefault("speed", {})[gpu] = found
        rows = (args.shards - 1) * PLAYS
        if "passes" in plan:
            passes = plan["passes"]
            left = hours(found["seconds"], passes, rows) * (1 - len(names(passes)[:max((int(n[:-3].rsplit("_", 1)[1]) for n in done), default=0)]) / len(names(passes)))
            print(f"  {passes} passes in all. Still to do: {first:.1f} hours to prepare and {left:.1f} to train, about {(first + left) * price:.0f} units.", flush=True)
        else:
            plan["passes"] = choose_passes(found, price, first, args.units, rows, gpu)
            print(f"It learns {plan['passes']} passes.", flush=True)
        print("The price of an hour is what other users measured. Colab shows the real one at the top right, under the memory and disk bars.\n"
              "It goes on by itself. To stop it, press the stop button.", flush=True)
        file.write_text(json.dumps(plan, indent=2))
    else:
        print(f"Without a GPU it only prepares the rows, about {first:.1f} hours and {first * price:.1f} units.", flush=True)

    C.stage("2 of 4: the replays, from Backblaze to rows")
    shards(args, data, kept, device, here=bool(found))
    C.stage("3 of 4: Nexto's own play")
    nexto(args, data, kept)
    kept.wait()
    print(f"All rows are ready, after {C.minutes(begin)}.", flush=True)
    if not found:
        print("\nNow pick a GPU under Runtime, Change runtime type, and press Run all again. It goes straight on to the training.", flush=True)
        return
    C.stage("4 of 4: the training")
    last = train(args, data, kept, plan["passes"], found, device)
    print(f"\nDONE after {C.minutes(begin)}. The bot is {last.name} in your Drive, in the folder {kept.folder.name}.", flush=True)


if __name__ == "__main__":
    main()
