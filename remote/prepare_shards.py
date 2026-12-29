"""Turn downloaded shards into rows that a bot learns from, several shards at once.

For every shard in data/gc/states that has its labels in data/gc/labels: the best quarter of the plays, with V2's labels,
every jump and flip pressed where the car's body shows it (on_time.py), cars and ball in places that don't jump
(smooth_rows.py), both plans, and how good each play was. All of it is worked out many games at once (fast_rows.py). The
rows take 0.27 GB a shard, in the form of every_play.py:

    Plays(sorted(Path("data/processed/best-quarter-v2-smooth/gc").glob("shard_*")), best=True)

Every process has a shard of its own, as many as the memory allows. Most of the time goes into finding the exact moment of
each flip (flips.py). That needs hardly any memory, so helpers do it for all shards, one for each of the processor's
threads. Which plays are good is up to a small network (plays_value.pt). It runs once, in this process, on the graphics
card. Without one every process asks it about its own shard.
Shards are only read, and nothing is deleted. It can be stopped at any time: run again, it goes on with the shards that
are missing. One that can't be read is named and left out.
"""
import argparse
import json
import multiprocessing
import os
import queue
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from threading import Thread

import numpy as np

FOLDER = "processed/best-quarter-v2-smooth/gc"
BEFORE = "processed/best-quarter-v2-lead1/gc"  # with the labels of jobs 007 to 014
WORKERS = 6
GB, MEMORY, RESERVE = .28, 2., 5  # of disk per shard, of memory per process, and of the disk that stay free
FLIPS = 100  # that a helper gets at a time, about a second's work


def free_memory():
    """Bytes that new programs can still have."""
    if os.name != "nt":
        return next(int(line.split()[1]) * 1024 for line in open("/proc/meminfo") if line.startswith("MemAvailable"))
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32), *((name, ctypes.c_uint64) for name in (
            "all", "free", "all_with_page_file", "free_with_page_file", "all_virtual", "free_virtual", "more"))]

    now = Status(size=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(now))
    return min(now.free, now.free_with_page_file)


def step_back():
    """Let a training that runs beside this go first."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # below normal
    else:
        os.nice(5)


def files_of(data, i):
    states, labels = data / f"gc/states/shard_{i:05d}", data / f"gc/labels/shard_{i:05d}"
    return [states.with_suffix(".zst"), states.with_suffix(".json"), labels.with_suffix(".idm.npz.zst"), labels.with_suffix(".idm.json")]


def view(room, rows):
    """A process's shared memory: a value for each play, and its inputs."""
    return (np.ndarray(2 * rows, np.float32, room.buf), np.ndarray((2 * rows, 98), np.float16, room.buf, 8 * rows))


def prepare(data, i, tools, room, value_of):
    """One shard, from its files to its folder. Returns how many plays it kept, and of how many."""
    import bc_loader as L
    from fast_rows import best_plays
    from loader import _publish, _signature

    states, _, labels, _ = files_of(data, i)
    meta = L.read_meta(states)
    raw = np.frombuffer(L.decompress(states), "<f2").reshape(meta["shape"])
    y = L.read_targets(labels, len(raw), source=states.name, replays=len(meta["replays"]))
    kept, plays = best_plays(raw, meta["replays"], y, tools, view(room, len(raw))[1], lambda count: value_of(len(raw), count))
    output = data / FOLDER / f"shard_{i:05d}"
    scratch = output.with_name(output.name + ".partial")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    for name, values in kept.items():
        np.save(scratch / f"{name}.npy", values)
    rows = len(kept["row"])
    (scratch / "manifest.json").write_text(json.dumps({
        "signature": _signature(), "rows": rows, "of": plays, "labels": "v2", "label_lead": 0, "replays": meta["replays"]}))
    _publish(scratch, output)
    return rows, plays


def work(pipe, data, name, alone):
    """A process. It gets shard numbers, asks for the values of their plays and for their flips, and says when a shard is done.
    alone: it works out the values itself."""
    from fast_rows import Tools

    step_back()
    room, tools, judge = SharedMemory(name), Tools(), Judge("cpu") if alone else None

    def value_of(rows, count):
        if judge:
            judge(room, rows, count)
        else:
            pipe.send(("values", rows, count))
            pipe.recv()
        return view(room, rows)[0][:count].copy()

    def exact(*flips):
        pipe.send(("flips", *flips))
        return pipe.recv() or slowly(*flips)

    slowly, tools.exact = tools.exact, exact

    while True:
        try:
            i = pipe.recv()
        except EOFError:  # the program was stopped
            return
        start = time.perf_counter()
        try:
            pipe.send(("done", *prepare(data, i, tools, room, value_of), time.perf_counter() - start))
        except Exception:
            pipe.send(("failed", traceback.format_exc()))


def search(first, *flips):
    """A helper's part of a shard's flips. first: the number of its first one."""
    from flips import exact
    late, who, *others = exact(*flips)
    return late, who + first, *others


def ask(helpers, pipe, *flips):
    """Have the helpers find a process's flips. If that fails it gets None, and does it alone."""
    try:
        parts = [helpers.submit(search, a, *(v[a:a + FLIPS] for v in flips)) for a in range(0, len(flips[0]), FLIPS)]
        found = [np.concatenate(v) for v in zip(*(part.result() for part in parts))]
    except Exception:
        traceback.print_exc()
        found = None
    try:
        pipe.send(found)
    except OSError:
        pass  # the process is gone, and run() goes on without it


class Judge:
    """How good the plays' positions are."""

    def __init__(self, device):
        from pick_plays import Value
        self.net, self.device = Value.load().to(device), device

    def __call__(self, room, rows, count, size=65536):
        import torch
        from every_play import unfold

        values, inputs = view(room, rows)
        with torch.inference_mode():
            for s in range(0, count, size):
                s = slice(s, min(s + size, count))
                x = unfold(torch.from_numpy(inputs[s]).to(self.device).float())
                values[s] = self.net(x.half().float()).cpu().numpy()  # half: as rows are stored


def run(data, missing, workers, device, ready=None, finished=lambda i, well: None):
    """Prepares the shards. Returns those that couldn't be.
    ready: a queue.Queue that gives a shard's number once its files are here, and None after the last. Of all of them the small .json must be here from
    the start. finished(i, well): called for each, once it is done or has failed."""
    if ready is None:
        ready = queue.Queue()
        for i in (*missing, None):
            ready.put(i)
    judge, context, start = Judge(device) if device != "cpu" else None, multiprocessing.get_context("spawn"), time.monotonic()
    helpers = ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1), context, step_back)
    most = max(json.loads(files_of(data, i)[1].read_text())["shape"][0] for i in missing)
    left, done, more, busy, idle, team = list(missing), 0, True, {}, [], {}  # busy: the shard that each process has
    try:
        for _ in range(min(workers, len(left))):
            room = SharedMemory(create=True, size=2 * most * (4 + 98 * 2))
            here, there = context.Pipe()
            process = context.Process(target=work, args=(there, data, room.name, not judge), daemon=True)
            process.start()
            there.close()
            team[here] = process, room
            idle.append(here)
        while busy or idle and more:
            while idle and more:
                try:
                    i = ready.get(timeout=0 if busy else .2)
                except queue.Empty:
                    break
                more = i is not None and shutil.disk_usage(data).free > RESERVE * 1e9
                if more:
                    pipe = idle.pop()
                    busy[pipe] = i
                    pipe.send(i)
            for pipe in wait(list(busy), .2 if idle and more else None) if busy else ():
                i = busy[pipe]
                try:
                    kind, *about = pipe.recv()
                except EOFError:
                    kind, about = "gone", []
                if kind == "values":
                    judge(team[pipe][1], *about)
                    pipe.send(None)
                    continue
                if kind == "flips":
                    Thread(target=ask, args=(helpers, pipe, *about), daemon=True).start()
                    continue
                if kind == "done":
                    done += 1
                    left.remove(i)
                    rows, plays, took = about
                    minutes = (time.monotonic() - start) / 60
                    print(f"  shard {i:3d}: {rows:,} of {plays:,} plays, {took:.0f} s | {done} of {len(missing)} shards in {minutes:.1f} minutes, "
                          f"about {minutes / done * len(left):.0f} left | {shutil.disk_usage(data).free / 1e9:.0f} GB free", flush=True)
                    finished(i, True)
                else:
                    print(f"  shard {i:3d} FAILED, going on without it.", *about or ["Its process was ended, most likely for want of memory."], flush=True)
                    finished(i, False)
                del busy[pipe]
                if kind != "gone":
                    idle.append(pipe)
    finally:
        helpers.shutdown(wait=False, cancel_futures=True)
        for process, room in team.values():
            process.terminate()
            process.join()
            room.close()
            room.unlink()
    return left


def team_size(most, memory=MEMORY):
    """How many processes this computer can have, at most so many. memory: GB for each."""
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")  # for the processes: each has one core
    return max(1, min(most, (os.cpu_count() or 2) - 1, int((free_memory() / 1e9 - 1) / memory)))  # 1 GB for the helpers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=WORKERS, help="Processes at most")
    p.add_argument("--only", type=int, nargs="*", help="The numbers of the shards that are wanted, instead of all")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    import torch
    from retrain_v4 import find_data

    data = find_data()
    device = args.device if torch.cuda.is_available() else "cpu"
    names = sorted(p.stem for p in (data / "gc/states").glob("shard_*.zst"))
    there = [int(name[6:]) for name in names if name[6:].isdigit() and all(f.is_file() for f in files_of(data, int(name[6:])))]
    if args.only is not None:
        if lost := set(args.only) - set(there):
            sys.exit(f"STOPPED: shards {sorted(lost)} or their labels aren't here.")
        there = args.only
    missing = [i for i in there if not (data / FOLDER / f"shard_{i:05d}").exists()]
    print(f"\n=== {len(there)} shards with labels are here, {len(missing)} of them still have to be prepared", flush=True)
    if not missing:
        return
    free, need = shutil.disk_usage(data).free / 1e9, len(missing) * GB
    workers = team_size(args.workers)
    print(f"They take {need:.0f} GB of the disk's {free:.0f} free GB. {workers} processes, {free_memory() / 1e9:.0f} GB of free memory, "
          f"values on the {'graphics card' if device != 'cpu' else 'processor'}. Nothing is deleted.", flush=True)
    if free < need + RESERVE:
        print(f"That is too little room for all of them. It stops when {RESERVE} GB are left.", flush=True)
    failed = run(data, missing, workers, device)
    ready = sorted((data / FOLDER).glob("shard_*[0-9]"))
    rows = sum(json.loads((f / "manifest.json").read_text())["rows"] for f in ready)
    print(f"\n{len(ready)} shards are ready: {rows / 1e6:,.1f} million best plays in {data.name}/{FOLDER}.", flush=True)
    if failed:
        sys.exit(f"STOPPED: shards {failed} are still missing. A double-click tries them again.")


if __name__ == "__main__":
    main()
