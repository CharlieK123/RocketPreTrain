"""Today's code, torch.compile and kernels of our own side by side on this PC's graphics card: how fast they play and learn. About 15 minutes.

    as it is               as the networks play and learn now
    recorded               the same as CUDA graphs, which the processor starts with one call
    torch.compile          PyTorch joins small steps into larger ones and writes kernels for them, recorded as well
    compile, our inputs    the same, but with our kernel for the inputs, which are half of all jobs
    ours                   model/card.py: everything between two matrix products is one kernel. Recorded, the way there, back and the optimiser at once
    ours, float16          the same in float16 instead of bfloat16, with sums in float16 too. The card may multiply that twice as fast
    ours, best products    each matrix product by whatever is fastest, PyTorch's or one of triton's (remote/products.py)
    ours, both             in float16 and with the best products

All play the same rows and learn the same ones in the same order, from the same weights. "odds off by" is how far the odds of all moves are from those in
full precision, on average and at most. The loss after the same steps has to be the same but for rounding. If it isn't, that way is no good, however fast.
"ready" is how long it takes until it runs at full speed: for playing with all three numbers of cars together, and for learning.

On this PC the same work can be a fifth slower for a minute or more (job 049: two networks that do the same when they play, 262,000 and 322,000 moves a
second). So each speed is the fastest of four tries, and each try waits up to 5 seconds for the card to be at its usual pace. "card" is that pace: how many
trillion sums and products a second it did in a fixed piece of work right before. Two rows with very different numbers there can't be compared.

It learns recorded kick-offs and keeps nothing. torch.compile comes last, because it takes longest. It needs triton, and so do the best products. That is
fetched from PyPI (47 MB) into the folder for temporary files. If one of these ends the process or spoils the card for it, a new one goes on with the next.
A way that fails says why in one line and isn't tried with the other networks.

    python remote/side_by_side.py
    python remote/side_by_side.py --networks "1 + 3" EiT-4 --ways "as it is" "ours, float16" torch.compile
"""
import argparse
import contextlib
import gc
import io
import json
import logging
import os
import re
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

NETWORKS = {"1 + 3": {"fitted": (5,), "decoder": 3}, "EiT-4": {"fitted": 4}, "2 + 4": {"fitted": (5, 5), "decoder": 4}, "EiT-3": {"fitted": 3},
            "1 + 3 that writes 4 moves": {"fitted": (5,), "decoder": 3, "moves": 4}, "1 + 3 with own keys and values": {"fitted": (5,), "decoder": 3, "own_keys": True}}
USUAL = "1 + 3", "EiT-4", "2 + 4", "EiT-3"  # those that can still win, the others only if asked for
CLOSELY = "1 + 3", "EiT-4"  # where the time goes, and torch.compile with our inputs, only for these
CARS = 64, 1024, 4096
SAME = .02  # as far as rounding may take the loss
TRIES, FULL = 4, .9  # each speed is the fastest of so many tries, each begun when the card is this near to the fastest it has been
WAYS = PLAIN, RECORDED, COMPILE, MIXED, OURS, SHORT, BEST, BOTH = ("as it is", "recorded", "torch.compile", "compile, our inputs", "ours", "ours, float16", "ours, best products", "ours, both")
LEARNS, LOSS, LOOK, STEP = "learns", "loss", "a look with 4,096 cars", "a step of learning"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=.5, help="that each way of playing is measured for")
    p.add_argument("--steps", type=int, nargs=2, default=(40, 80), help="of learning before the clock starts, and with it")
    p.add_argument("--networks", nargs="+", choices=NETWORKS, default=USUAL)
    p.add_argument("--ways", nargs="+", choices=WAYS, default=WAYS, metavar="WAY", help="Only these: " + ", ".join(f'"{way}"' for way in WAYS))
    p.add_argument("--without-triton", action="store_true", help="no torch.compile and no other products than PyTorch's")
    p.add_argument("--found", type=Path, help=argparse.SUPPRESS)  # what earlier processes found out. Only this script itself gives it
    args = p.parse_args()
    if not args.found:
        return in_processes()
    past = json.loads(args.found.read_text())
    found = {tuple(key): speed for *key, speed in past["found"]}  # by network, what it does, and way
    names, begun, failed = args.networks, past["begun"], past["failed"]  # failed: ways that didn't work, and with which network
    if begun and begun[-1].startswith("table: "):
        _, name, way = begun[-1].split(": ")
        failed.setdefault(way, name)

    missing = "not wanted"
    if not args.without_triton and {COMPILE, MIXED, BEST, BOTH} & set(args.ways):  # now, because PyTorch looks for it when it's imported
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

    warnings.simplefilter("ignore")  # PyTorch has many that are repeated for each network
    torch._logging.set_logs(all=logging.ERROR)
    C.stage("Checks")
    if not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    print(f"PyTorch {torch.__version__}, Python {sys.version.split()[0]}, {torch.cuda.get_device_name()}. Before the start it is {state()}", flush=True)
    done, clock, matmul = torch.cuda.synchronize, time.perf_counter, torch.backends.cuda.matmul
    why = missing
    if not missing and {BEST, BOTH} & set(args.ways):
        from products import Fastest, broken
        if why := broken():
            print(f"Without triton's products: {why}", flush=True)

    made = rows(8 * A.BATCH)
    n, inputs = len(made["move"]), torch.from_numpy(made["inputs"]).float()
    pool = [v.cuda() for v in (torch.from_numpy(made["inputs"][:, A.KEPT].astype(np.float16)), torch.from_numpy(made["move"])[:, None].repeat(1, A.TOP),
                               torch.eye(1, A.TOP).repeat(n, 1).half(), torch.full((n,), -1), torch.full((n,), -1), torch.full((n,), .75))]
    plays = A.Plays([], plans=(True, False), air=False)
    same = plays.batch(*(v[:A.BATCH] for v in pool))
    inputs = inputs[torch.randperm(n, generator=torch.Generator().manual_seed(1))].cuda()

    half = {OURS: torch.bfloat16, SHORT: torch.float16, BEST: torch.bfloat16, BOTH: torch.float16}
    x, w, out = (torch.randn(5, a, b, device="cuda").bfloat16() / 16 for a, b in ((4096, 256), (256, 1024), (4096, 1024)))
    multiply, fastest, patience = torch.bmm, [0.], [600 * args.seconds]

    def calm():
        """Waits until the card is about as fast as it has been before, and returns its pace: trillion sums and products a second in a fixed piece of work."""
        begin = clock()
        while True:
            done()
            start = clock()
            for _ in range(40):
                multiply(x, w, out=out)
            done()
            pace = 40 * 2 * 5 * 4096 * 256 * 1024 / (clock() - start) / 1e12
            fastest[0], waited = max(fastest[0], pace), start - begin
            if pace > FULL * fastest[0] or waited > min(10 * args.seconds, patience[0]):
                patience[0] -= waited
                return pace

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

    def products_for(way):
        """What our kernels are built and run in for this way of the table."""
        return Fastest() if way in (BEST, BOTH) else contextlib.nullcontext()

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
        once.network = fast  # the graph reads its weights, but doesn't keep them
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
        """Moves a second for each number of cars, the seconds until it's ready, how far its odds are from exact ones, and the card's pace."""
        found, ready, paces = [], 0, []
        for cars in CARS:
            start = clock()
            work, odds = play(name, way, cars)
            for _ in range(5):
                work()
            ready += clock() - start
            tries = []
            for _ in range(TRIES):
                pace, start, calls = calm(), clock(), 0
                while not calls or clock() - start < args.seconds / TRIES:
                    work()
                    calls += 1
                tries.append((calls * cars / (clock() - start), pace))
            found.append(max(tries)[0]), paces.append(max(pace for _, pace in tries))
            gap = (odds() - (exact(new(name).eval(), inputs.repeat(cars // n + 1, 1)[:cars].split(OBJ_LENGTHS, 1)) / .5).softmax(1)).abs()
        return found, ready, gap.mean().item(), gap.max().item(), min(paces)

    def learning(name, way):
        """Rows a second, the seconds until it's ready, the loss after all steps, the memory and the card's pace."""
        net, times, paces, (warm, count) = new(name), [], [], args.steps
        part = max(1, count // TRIES)
        count -= count % part
        order_, more = torch.Generator("cuda").manual_seed(1), NETWORKS[name].get("moves", 1) - 1
        torch.manual_seed(68)  # which rows come in the mirror

        def batches(epoch):
            for k in range(warm + count):
                if k >= warm and (k - warm) % part == 0:
                    done()
                    times.append(clock())
                    paces.append(calm())
                    times.append(clock())
                chosen = torch.randint(n, (A.BATCH,), generator=order_, device="cuda")
                yield plays.batch(*(v[chosen] for v in pool), *(v[chosen][:, None].expand(-1, more, -1) for v in pool[1:3] if more))
            done()
            times.append(clock())
        told = {RECORDED: {"record": True}, COMPILE: {"compile_model": "reduce-overhead"}}.get(way, {})
        if way in half:
            told["card"] = {"half": half[way]}
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
            Optimise(epochs=1, minibatch_size=A.BATCH, shards=batches, model=Mixed(net, A.BATCH) if way == MIXED else net, log_every=10 ** 9, checkpoint_prefix=f"{tmp}/speed",
                     average=C.AVERAGE, mirror=True, muon=True, lr=A.RATE, rate=falling(20_000 * A.BATCH), **told)
        step = min(end - begin for begin, end in zip(times[1::2], times[2::2])) / part
        if way == MIXED:  # its inputs were taken from it
            weights, net = net.state_dict(), new(name)
            net.load_state_dict(weights)
        loss = F.cross_entropy(exact(net, same.objects), same.top1).item()
        return A.BATCH / step, times[0] - start - warm * step, loss, torch.cuda.max_memory_reserved() / 1e9, max(paces)

    head = [None]  # the network whose table was begun last

    def table(name, way):
        """Plays and learns in one of these ways: a line of the network's table."""
        if head[0] != name:
            head[0] = name
            C.stage(f"{name}, {sum(w.numel() for w in new(name).parameters()) / 1e6:.1f}M weights")
            print(f"{'':23}" + "".join(f"{f'plays {cars:,}':>14}" for cars in CARS) + f"{'ready':>8}{'odds off by':>20}{f'learns {A.BATCH:,}':>15}{'':>8}{'ready':>8}{'loss after':>12}{'memory':>9}{'card':>9}", flush=True)
        if way in failed:
            print(f"{way:23}left out, because it failed with {failed[way]}", flush=True)
            return
        note, paces = "", []
        with products_for(way):
            try:
                speeds, ready, mean, most, pace = playing(name, way)
                paces.append(pace)
                line = "".join(f"{speed:>14,.0f}" for speed in speeds) + f"{ready:>6.0f} s{f'{mean:.0e}, {most:.0e}':>20}"
                found.update({(name, f"plays with {cars:,} cars", way): speed for cars, speed in zip(CARS, speeds)})
            except Exception as error:
                print(f"  {way} doesn't play: {said(error)}", flush=True)
                failed[way] = name
                line = f"{'doesn' + chr(39) + 't play here':>{14 * len(CARS) + 28}}"
            try:
                if way == RECORDED and NETWORKS[name].get("moves"):
                    note = "   the trainer can't record this network"
                else:
                    speed, ready, loss, memory, pace = learning(name, way)
                    paces.append(pace)
                    usual = found.setdefault((name, LOSS, PLAIN), loss)
                    if abs(loss - usual) < SAME:
                        found[name, LEARNS, way] = speed
                    else:
                        note = "   ANOTHER LOSS, so this way is no good"
                    line += f"{speed:>15,.0f}{f'x {speed / found.get((name, LEARNS, PLAIN), speed):.2f}':>8}{ready:>6.0f} s{loss:>12.4f}{memory:>6.1f} GB{min(paces):>7.1f} T"
            except Exception as error:
                print(f"  {way} doesn't learn: {said(error)}", flush=True)
                failed[way] = name
                note = "   doesn't learn here"
        print(f"{way:23}{line}{note}", flush=True)
        if paces and min(paces) < FULL * fastest[0]:
            print(f"  Something slowed the card down to {min(paces) / fastest[0]:.0%} meanwhile. It is {state()}", flush=True)

    def multiplying():
        """How fast the card multiplies matrices."""
        C.stage("How fast the card multiplies matrices, as in the feed-forward part of a block with 4,096 cars")
        for kind, short in (torch.bfloat16, False), (torch.float16, False), (torch.float16, True), (torch.float32, False):
            a, b, c = (v.to(kind) for v in (x, w, out))
            matmul.allow_fp16_accumulation = short
            for _ in range(20):
                multiply(a, b, out=c)
            calm()
            start, times = clock(), 200
            for _ in range(times):
                multiply(a, b, out=c)
            done()
            matmul.allow_fp16_accumulation = False
            print(f"{str(kind)[6:]:10}{'sums in float16 as well' if short else '':25}{2 * 5 * 4096 * 256 * 1024 * times / (clock() - start) / 1e12:>6.1f} trillion sums and products a second", flush=True)

    def where(name, way, what):
        """Which kernels take the time."""
        C.stage(f"Where the time of our kernels goes, {name}: {what}, {way}")
        head[0] = None
        with products_for(way) as products:
            net = new(name)
            if what == LOOK:
                jobs = Look(net, 4096, half=half[way])
            else:
                jobs = Learner(net, A.BATCH, half=half[way])
                jobs(torch.cat(same.objects, 1), same.topk_ids, same.soft_target_probs, 0.)
            print(f"The card at {calm():.1f} T. {spent(jobs.run, 20)}", flush=True)
            if products:
                print(products.said(), flush=True)

    def summary(*names):
        """How fast each way of these networks is, and the best next to today's."""
        for name, what in dict.fromkeys(key[:2] for key in found if key[1] != LOSS and key[0] in names):
            speeds = {way: found[name, what, way] for way in WAYS if (name, what, way) in found}
            way = max(speeds, key=speeds.get)
            print(f"{name} {what}: {', '.join(f'{one} {speed:,.0f}' for one, speed in sorted(speeds.items(), key=lambda pair: -pair[1]))}. Fastest: {way}"
                  + (f", {speeds[way] / speeds[PLAIN]:.1f} times as fast as it is now" if PLAIN in speeds else ""), flush=True)

    def note_down():
        args.found.write_text(json.dumps({"begun": begun, "found": [[*key, speed] for key, speed in found.items()], "failed": failed}))

    closely = [name for name in CLOSELY if name in names]
    usual, best = ([way for way in some if way in args.ways] for some in ((PLAIN, RECORDED, OURS, SHORT), () if why else (BEST, BOTH)))
    todo = [(multiplying,), *(part for name in names for part in (*((table, name, way) for way in usual + best), (summary, name))),
            *((where, name, way, what) for name in closely for way in best or [way for way in usual if way in half] for what in (LOOK, STEP)),
            *((table, name, way) for name in names if not missing for way in (COMPILE, *[MIXED] * (name in closely)) if way in args.ways)]
    for work, *which in todo:
        part = ": ".join([work.__name__, *which])
        if part in begun:
            continue
        begun.append(part)
        note_down()
        gc.collect(), torch.cuda.empty_cache()
        try:
            work(*which)
        except Exception as error:
            print(f"  {part}: {said(error)}", flush=True)
        try:
            torch.ones(1, device="cuda").item()
        except Exception as error:
            print(f"  The card is spoiled for this process: {said(error)}", flush=True)
            note_down()
            os._exit(1)

    C.stage("Summary")
    summary(*names)


def in_processes():
    """All of it in a process of its own. If that breaks off, a new one goes on with what comes next."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        found = Path(tmp) / "found.json"
        found.write_text(json.dumps({"begun": [], "found": [], "failed": {}}))
        while True:
            before = found.read_text()
            code = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--found", str(found)]).returncode
            if not code or found.read_text() == before:  # done, or it doesn't even get that far
                sys.exit(code)
            print(f"The process ended with {code} at \"{json.loads(found.read_text())['begun'][-1]}\". A new one goes on after that.", flush=True)


def said(error):
    """An error and where it came from in one line."""
    places = [(at.filename, at.lineno) for at in traceback.extract_tb(error.__traceback__)] + re.findall(r'File "(.*?)", line (\d+)', str(error.__cause__))  # the latter in a worker process
    where = " < ".join(f"{Path(name).name}:{line}" for name, line in reversed(places))
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:250] + f" ({where})"[:250]


def state():
    """How busy the card is and so on, if the driver's own tool says it. Not with what: this log is public."""
    def asked(what):
        try:
            said = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return "?"
        return "?" if said.returncode else said.stdout.split("\n")[0].strip()
    return "{} busy, clocks at {} and {} for the memory, {} degrees, {}, held back by {}".format(
        *map(asked, ("utilization.gpu", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "clocks_throttle_reasons.active")))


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
