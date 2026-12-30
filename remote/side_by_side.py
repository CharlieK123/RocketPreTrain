"""Today's code, torch.compile and kernels of our own side by side on this PC's graphics card: how fast they play and learn. About 15 minutes.

    as it is               as the networks play and learn now
    recorded               the same as CUDA graphs, which the processor starts with one call
    torch.compile          PyTorch joins small steps into larger ones and writes kernels for them, recorded as well
    compile, our inputs    the same, but with our kernel for the inputs, which are half of all jobs
    ours                   model/card.py: everything between two matrix products is one kernel. Recorded, the way there, back and the optimiser at once
    ours, float16          the same in float16 instead of bfloat16. The card may multiply that twice as fast, if the sums are kept in float16 too. Learning in
                           it needs slopes that are made larger, because it knows no numbers as small as theirs
    ours, best products    each matrix product by whatever is fastest, PyTorch's or one of triton's (remote/products.py)
    ours, both             in float16 and with the best products

All play the same rows and learn the same ones in the same order, from the same weights. "odds off by" is how far the odds of all moves are from those in
full precision, on average and at most. The loss after the same steps has to be the same but for rounding. If it isn't, that way is no good, however fast.
"ready" is how long it takes until it runs at full speed: for playing with all three numbers of cars together, and for learning.

It learns recorded kick-offs and keeps nothing. torch.compile comes last, because it takes longest. It needs triton, and so do the best products. That is
fetched from PyPI (47 MB) into the folder for temporary files. If one of these ends the process or spoils the card for it, a new one goes on with the next.

    python remote/side_by_side.py
"""
import argparse
import contextlib
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent), str(HERE)) if p not in sys.path]
import faster

NETWORKS = {"1 + 3 with own keys and values": {"fitted": (5,), "decoder": 3, "own_keys": True}, "1 + 3": {"fitted": (5,), "decoder": 3},
            "1 + 3 that writes 4 moves": {"fitted": (5,), "decoder": 3, "moves": 4}, "EiT-3": {"fitted": 3}, "EiT-4": {"fitted": 4}}
FIRST = "1 + 3 with own keys and values"  # the one that Charlie wants
COMPILED = FIRST, "EiT-3"
CARS = 64, 1024, 4096
SAME = .02  # as far as rounding may take the loss
WAYS = PLAIN, RECORDED, COMPILE, MIXED, OURS, SHORT, BEST, BOTH = ("as it is", "recorded", "torch.compile", "compile, our inputs", "ours", "ours, float16", "ours, best products", "ours, both")
LARGER = 1024.  # so many times too large are the slopes in float16
LEARNS, LOSS, LOOK, STEP = "learns", "loss", "a look with 4,096 cars", "a step of learning"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=.5, help="that each way of playing is measured for")
    p.add_argument("--steps", type=int, nargs=2, default=(40, 80), help="of learning before the clock starts, and with it")
    p.add_argument("--networks", nargs="+", choices=NETWORKS, default=list(NETWORKS))
    p.add_argument("--without-triton", action="store_true", help="no torch.compile and no other products than PyTorch's")
    p.add_argument("--found", type=Path, help=argparse.SUPPRESS)  # what earlier processes found out. Only this script itself gives it
    args = p.parse_args()
    if not args.found:
        return in_processes()
    past = json.loads(args.found.read_text())
    found = {tuple(key): speed for *key, speed in past["found"]}  # by network, what it does, and way

    missing = "not wanted"
    if not args.without_triton:  # now, because PyTorch looks for it when it's imported
        try:
            missing = faster.bring_triton()
        except Exception as error:
            missing = f"it can't be fetched: {error!r}"
        print(f"Without triton: {missing}" if missing else "triton is there.", flush=True)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    import all_improvements as A
    import clean_shards as C
    from learned_kick_offs import rows
    from loader import OBJ_LENGTHS
    from model.card import SEEN, Card, Learner, Look, order
    from model.entity import network
    from model.train import Optimise
    from same_training import falling

    warnings.filterwarnings("ignore", message="Dynamo detected a call")  # model/sight.py keeps its constants
    C.stage("Checks")
    if not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    print(f"PyTorch {torch.__version__}, Python {sys.version.split()[0]}, {torch.cuda.get_device_name()}", flush=True)
    done, clock, matmul = torch.cuda.synchronize, time.perf_counter, torch.backends.cuda.matmul
    if not missing:
        from products import Fastest

    made = rows(8 * A.BATCH)
    n, inputs = len(made["move"]), torch.from_numpy(made["inputs"]).float()
    pool = [v.cuda() for v in (torch.from_numpy(made["inputs"][:, A.KEPT].astype(np.float16)), torch.from_numpy(made["move"])[:, None].repeat(1, A.TOP),
                               torch.eye(1, A.TOP).repeat(n, 1).half(), torch.full((n,), -1), torch.full((n,), -1), torch.full((n,), .75))]
    plays = A.Plays([], plans=(True, False), air=False)
    same = plays.batch(*(v[:A.BATCH] for v in pool))
    inputs = inputs[torch.randperm(n, generator=torch.Generator().manual_seed(1))].cuda()

    half = {OURS: torch.bfloat16, SHORT: torch.float16, BEST: torch.bfloat16, BOTH: torch.float16}

    def new(name):
        torch.manual_seed(67)
        return network(**NETWORKS[name]).scale_to(inputs.cpu()).cuda()

    class Mixed(torch.nn.Module):
        """The network compiled by PyTorch, its inputs by our kernel."""

        def __init__(self, net, cars):
            super().__init__()
            self.net, self.card = net, Card(net.policy.fc1.in_features, 279, torch.bfloat16)
            self.fixed = [v[order()].contiguous() for v in (net.sight.mu, 1 / net.sight.sd)]
            self.rows, self.seen = torch.zeros(cars, 234, device="cuda"), torch.zeros(SEEN, cars, dtype=torch.bfloat16, device="cuda")
            net.sight.for_tokens = lambda seen, path: ([part.mT for part in (seen[:157], seen[214:271], seen[271:310], seen[157:214], seen[328:])], None)
            self.fast = torch.compile(net)

        def forward(self, *objects, **told):
            self.rows.copy_(torch.cat(objects, 1))
            self.card("inputs", len(self.rows), 32, self.rows, *self.fixed, self.seen, None, len(self.rows))
            return self.fast(self.seen, **told)

    @contextlib.contextmanager
    def set_for(way):
        """What our kernels are built and run in for this way of the table."""
        matmul.allow_fp16_accumulation = way in (SHORT, BOTH)
        try:
            with Fastest() if way in (BEST, BOTH) else contextlib.nullcontext() as products:
                yield products
        finally:
            matmul.allow_fp16_accumulation = False

    def play(name, way, cars):
        """A function that picks moves for these rows, up to where the processor has them, and the odds it goes by."""
        net, x = new(name).eval(), inputs.repeat(cars // n + 1, 1)[:cars]
        if way in half:
            look = Look(net, cars, .5, half=half[way]).record()
            return lambda: look(x).cpu(), lambda: look.odds
        fast = torch.compile(net) if way == COMPILE else Mixed(net, cars) if way == MIXED else net
        parts = x.split(OBJ_LENGTHS, 1)
        still = [part.contiguous() for part in parts]

        def odds():
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=way == PLAIN):
                return (fast(*still).float() / .5).softmax(1)
        if way == PLAIN:
            return lambda: torch.multinomial(odds(), 1).cpu(), odds
        for _ in range(3):
            odds()
        done()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = odds()

        def once():
            for old, part in zip(still, parts):
                old.copy_(part)
            graph.replay()
            return torch.multinomial(out, 1).cpu()
        return once, lambda: out

    @torch.no_grad()
    def exact(net, objects):
        """What the network says in full precision."""
        usual = torch.get_float32_matmul_precision()  # the trainer allows float32 matrices to be rounded
        torch.set_float32_matmul_precision("highest")
        with sdpa_kernel(SDPBackend.MATH):
            said = net(*objects)
        torch.set_float32_matmul_precision(usual)
        return said

    @torch.no_grad()
    def playing(name, way):
        """Moves a second for each number of cars, the seconds until it's ready, and how far its odds are from exact ones."""
        found, ready = [], 0
        for cars in CARS:
            start = clock()
            work, odds = play(name, way, cars)
            for _ in range(5):
                work()
            ready += clock() - start
            start, calls = clock(), 0
            while not calls or clock() - start < args.seconds:
                work()
                calls += 1
            found.append(calls * cars / (clock() - start))
            gap = (odds() - (exact(new(name).eval(), inputs.repeat(cars // n + 1, 1)[:cars].split(OBJ_LENGTHS, 1)) / .5).softmax(1)).abs()
        return found, ready, gap.mean().item(), gap.max().item()

    def learning(name, way):
        """Rows a second, the seconds until it's ready, the loss after all steps, and the memory."""
        net, times, (warm, count) = new(name), {}, args.steps
        order_, more = torch.Generator("cuda").manual_seed(1), NETWORKS[name].get("moves", 1) - 1
        torch.manual_seed(68)  # which rows come in the mirror

        def batches(epoch):
            for k in range(warm + count):
                if k in (1, warm):
                    done()
                    times[k] = clock()
                chosen = torch.randint(n, (A.BATCH,), generator=order_, device="cuda")
                yield plays.batch(*(v[chosen] for v in pool), *(v[chosen][:, None].expand(-1, more, -1) for v in pool[1:3] if more))
            done()
            times["end"] = clock()
        told = {RECORDED: {"record": True}, COMPILE: {"compile_model": "reduce-overhead"}}.get(way, {})
        if way in half:
            told["card"] = {"half": half[way], "larger": LARGER if way in (SHORT, BOTH) else 1.}
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            Optimise(epochs=1, minibatch_size=A.BATCH, shards=batches, model=Mixed(net, A.BATCH) if way == MIXED else net, log_every=10 ** 9, checkpoint_prefix=f"{tmp}/speed",
                     average=C.AVERAGE, mirror=True, muon=True, lr=A.RATE, rate=falling(20_000 * A.BATCH), **told)
        step = (times["end"] - times[warm]) / count
        if way == MIXED:  # its inputs were taken from it
            weights, net = net.state_dict(), new(name)
            net.load_state_dict(weights)
        loss = F.cross_entropy(exact(net, same.objects), same.top1).item()
        return A.BATCH / step, times[warm] - start - warm * step, loss, torch.cuda.max_memory_reserved() / 1e9

    head = [None]  # the network whose table was begun last

    def table(name, way):
        """Plays and learns in one of these ways: a line of the network's table."""
        if head[0] != name:
            head[0] = name
            C.stage(f"{name}, {sum(w.numel() for w in new(name).parameters()) / 1e6:.1f}M weights")
            print(f"{'':23}" + "".join(f"{f'plays {cars:,}':>14}" for cars in CARS) + f"{'ready':>8}{'odds off by':>20}{f'learns {A.BATCH:,}':>15}{'':>8}{'ready':>8}{'loss after':>12}{'memory':>9}", flush=True)
        note = ""
        with set_for(way):
            try:
                speeds, ready, mean, most = playing(name, way)
                line = "".join(f"{speed:>14,.0f}" for speed in speeds) + f"{ready:>6.0f} s{f'{mean:.0e}, {most:.0e}':>20}"
                found.update({(name, f"plays with {cars:,} cars", way): speed for cars, speed in zip(CARS, speeds)})
            except Exception:
                traceback.print_exc()
                line = f"{'doesn' + chr(39) + 't play here':>{14 * len(CARS) + 28}}"
            try:
                if way == RECORDED and NETWORKS[name].get("moves"):
                    note = "   the trainer can't record this network"
                else:
                    speed, ready, loss, memory = learning(name, way)
                    usual = found.setdefault((name, LOSS, PLAIN), loss)
                    if abs(loss - usual) < SAME:
                        found[name, LEARNS, way] = speed
                    else:
                        note = "   ANOTHER LOSS, so this way is no good"
                    line += f"{speed:>15,.0f}{f'x {speed / found.get((name, LEARNS, PLAIN), speed):.2f}':>8}{ready:>6.0f} s{loss:>12.4f}{memory:>6.1f} GB"
            except Exception:
                traceback.print_exc()
                note = "   doesn't learn here"
        print(f"{way:23}{line}{note}", flush=True)

    def multiplying():
        """How fast the card multiplies matrices."""
        C.stage("How fast the card multiplies matrices, as in the feed-forward part of a block with 4,096 cars")
        for kind, short in (torch.bfloat16, False), (torch.float16, False), (torch.float16, True), (torch.float32, False):
            x, w, out = (torch.randn(5, a, b, device="cuda").to(kind) / 16 for a, b in ((4096, 256), (256, 1024), (4096, 1024)))
            matmul.allow_fp16_accumulation = short
            for _ in range(20):
                torch.bmm(x, w, out=out)
            done()
            start, times = clock(), 200
            for _ in range(times):
                torch.bmm(x, w, out=out)
            done()
            matmul.allow_fp16_accumulation = False
            print(f"{str(kind)[6:]:10}{'sums in float16 as well' if short else '':25}{2 * 5 * 4096 * 256 * 1024 * times / (clock() - start) / 1e12:>6.1f} trillion sums and products a second", flush=True)

    def where(way, what):
        """Which kernels take the time."""
        C.stage(f"Where the time of our kernels goes, {args.networks[0]}: {what}, {way}")
        head[0] = None
        with set_for(way) as products:
            net = new(args.networks[0])
            if what == LOOK:
                jobs = Look(net, 4096, half=half[way])
            else:
                jobs = Learner(net, A.BATCH, half=half[way], larger=LARGER if way in (SHORT, BOTH) else 1.)
                jobs(torch.cat(same.objects, 1), same.topk_ids, same.soft_target_probs, 0.)
            print(spent(jobs.run, 20), flush=True)
            if products:
                print(products.said(), flush=True)

    names, begun = args.networks, past["begun"]
    todo = [(multiplying,), *((table, name, way) for name in names for way in (PLAIN, RECORDED, OURS, SHORT, *(() if missing else (BEST, BOTH)))),
            *((where, way, what) for way in ((OURS, SHORT) if missing else (BEST, BOTH)) for what in (LOOK, STEP)),
            *((table, name, way) for name in COMPILED if name in names and not missing for way in (COMPILE, MIXED))]
    for work, *which in todo:
        part = ": ".join([work.__name__, *which])
        if part in begun:
            continue
        begun.append(part)
        args.found.write_text(json.dumps({"begun": begun, "found": [[*key, speed] for key, speed in found.items()]}))
        gc.collect(), torch.cuda.empty_cache()
        try:
            work(*which)
        except Exception:
            traceback.print_exc()
        try:
            torch.ones(1, device="cuda").item()
        except Exception as error:
            print(f"The card is spoiled for this process: {error!r}"[:300], flush=True)
            args.found.write_text(json.dumps({"begun": begun, "found": [[*key, speed] for key, speed in found.items()]}))
            os._exit(1)

    C.stage("Summary")
    for name, what in dict.fromkeys(key[:2] for key in found if key[1] != LOSS):
        speeds = {way: found[name, what, way] for way in WAYS if (name, what, way) in found}
        way = max(speeds, key=speeds.get)
        print(f"{name} {what}: {', '.join(f'{one} {speed:,.0f}' for one, speed in sorted(speeds.items(), key=lambda pair: -pair[1]))}. Fastest: {way}"
              + (f", {speeds[way] / speeds[PLAIN]:.1f} times as fast as it is now" if PLAIN in speeds else ""), flush=True)


def in_processes():
    """All of it in a process of its own. If that breaks off, a new one goes on with what comes next."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        found = Path(tmp) / "found.json"
        found.write_text(json.dumps({"begun": [], "found": []}))
        while True:
            before = found.read_text()
            code = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--found", str(found)]).returncode
            if not code or found.read_text() == before:  # done, or it doesn't even get that far
                sys.exit(code)
            print(f"The process ended with {code} at \"{json.loads(found.read_text())['begun'][-1]}\". A new one goes on after that.", flush=True)


def spent(work, times):
    """The kernels that take most of the card's time."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    work()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as seen:
        for _ in range(times):
            work()
        torch.cuda.synchronize()
    parts = sorted((e for e in seen.key_averages() if e.device_type != torch.autograd.DeviceType.CPU), key=lambda e: -e.self_device_time_total)
    whole = sum(e.self_device_time_total for e in parts)
    return f"{whole / times / 1000:.2f} ms\n" + "\n".join(f"  {e.self_device_time_total / whole:>5.1%}{e.count / times:>6.0f} jobs  {e.key[:100]}" for e in parts[:24])


if __name__ == "__main__":
    main()
