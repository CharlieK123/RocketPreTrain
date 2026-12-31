"""How fast the entity transformer can get on this PC's graphics card, and what each of its blocks costs. About 10 to 15 minutes.

First the training step, exactly as in a long training (model/train.py with the mirror, Muon and the running mean), for the
usual network and for the one with an FFN for each entity:

  as it is            as the big runs learned
  plain attention     attention as plain matrix products, without PyTorch's flash or memory-efficient kernels
  Muon in one go      the optimiser turns all weight matrices together
  CUDA graphs         the way there and back are recorded once, then the processor starts each with a single call
  torch.compile       PyTorch joins small steps into larger ones and writes kernels of its own for them
  both                torch.compile, and its kernels recorded as CUDA graphs

All start from the same weights and learn the same rows in the same order. So the loss after 60 steps has to be the same, but
for rounding. If it isn't, that way is no good, however fast. The last two come at the very end.

--fitted does all that for the network of model/entity.py with 4 and 8 blocks instead, next to the one with own FFNs.
--decoders only measures how fast the networks of remote/ffn_test.py --decoders and two deeper ones play and learn, about 6 minutes.

Then networks with 2, 3, 4, 6 and 8 blocks: how many moves a second they play, as they are and recorded as a CUDA graph, and
how many they learn. PPO plays with 64 to a few thousand cars at once.

It learns recorded kick-offs and keeps nothing. torch.compile needs triton, which PyTorch for Windows doesn't bring. It's fetched
from PyPI (47 MB) into the folder for temporary files, and the PC's own Python packages stay as they are.

    python remote/faster.py
    python remote/faster.py --device cpu --seconds 0 --warm 2 --rows 64    # a test
"""
import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import io
import itertools
import json
import os
import sys
import tempfile
import time
import traceback
import urllib.request
import warnings
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent), str(HERE)) if p not in sys.path]

TRITON = {"2.11": "3.6.0.post26", "2.16": "3.9.0.post30"}  # what goes with the PC's PyTorch, and with the newest: PyTorch for Linux asks for the same
WAYS = {"as it is": {}, "plain attention": {"plain": True}, "Muon in one go": {"one_go": True}, "CUDA graphs": {"record": True},
        "torch.compile": {"compile_model": True}, "both": {"compile_model": "reduce-overhead"}}  # what Optimise is told
NETWORKS = {"usual, 8 blocks": {}, "own FFNs, 8 blocks": {"ffn": "own"}}
FITTED = {f"fitted, {k} blocks": {"fitted": k} for k in (2, 3, 4, 8)}  # model/entity.py
BLOCKS = 2, 3, 4, 6, 8
CARS = 64, 1024, 4096  # moves in one go
SAME = .02  # as far as rounding may take the loss after the first steps
LONG = 760e6  # rows of a big run


def bring_triton():
    """triton for torch.compile, if this is Windows and it isn't there. Returns why it can't be had, or nothing.
    Call it before PyTorch is imported, which looks for it only once."""
    if sys.platform != "win32":
        return ""
    with contextlib.suppress(ImportError):
        import triton  # noqa: F401
        return ""
    pytorch = importlib.metadata.version("torch")
    version = TRITON.get(".".join(pytorch.split(".")[:2]))
    if not version:
        return f"no triton is known to go with PyTorch {pytorch}"
    folder = Path(tempfile.gettempdir()) / f"rocket-triton-{version}"
    if not (folder / "triton" / "__init__.py").is_file():
        with urllib.request.urlopen(f"https://pypi.org/pypi/triton-windows/{version}/json", timeout=60) as page:
            files = json.load(page)["urls"]
        tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
        file = next((f for f in files if f["filename"].endswith(f"-{tag}-{tag}-win_amd64.whl")), None)
        if not file:
            return f"triton {version} doesn't come for Python {sys.version_info[0]}.{sys.version_info[1]}"
        print(f"Fetching {file['filename']} ({file['size'] / 1e6:.0f} MB) from PyPI into {folder}", flush=True)
        with urllib.request.urlopen(file["url"], timeout=60) as page:
            wheel = page.read()
        if hashlib.sha256(wheel).hexdigest() != file["digests"]["sha256"]:
            return "triton came damaged"
        with tempfile.TemporaryDirectory(dir=folder.parent, ignore_cleanup_errors=True) as tmp:
            zipfile.ZipFile(io.BytesIO(wheel)).extractall(Path(tmp) / "triton")
            os.replace(Path(tmp) / "triton", folder)
    sys.path.append(str(folder))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (os.environ.get("PYTHONPATH"), str(folder))))
    try:
        import triton  # noqa: F401
    except Exception as error:  # a missing runtime library of Windows is an OSError
        return f"triton doesn't start: {error!r}"
    return ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seconds", type=float, default=6, help="that a way of training is measured for")
    p.add_argument("--warm", type=int, default=60, help="Steps before that")
    p.add_argument("--rows", type=int, default=0, help="Another size of batch, for testing only")
    p.add_argument("--fitted", action="store_true", help="The network of model/entity.py next to the one with own FFNs")
    p.add_argument("--decoders", action="store_true", help="Only the last table, for the networks of ffn_test.py --decoders")
    p.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    args = p.parse_args()
    if args.decoders:
        args.ways = []

    missing = ""
    if any(WAYS[way].get("compile_model") for way in args.ways):  # now, because PyTorch looks for triton when it's imported
        try:
            missing = bring_triton()
        except Exception as error:
            missing = f"triton can't be fetched: {error!r}"
        print(f"torch.compile is left out: {missing}" if missing else "torch.compile has what it needs.", flush=True)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    import all_improvements as A
    import clean_shards as C
    from learned_kick_offs import rows
    from model.entity import network as made_of
    from model.train import Optimise
    from same_training import falling

    warnings.filterwarnings("ignore", message="Dynamo detected a call")  # model/sight.py keeps its constants
    cuda, batch = args.device == "cuda", args.rows or A.BATCH
    C.stage("Checks")
    if cuda and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    print(f"PyTorch {torch.__version__}, Python {sys.version.split()[0]}, {torch.cuda.get_device_name() if cuda else 'no graphics card'}", flush=True)

    made = rows(8 * batch)
    n, inputs = len(made["move"]), torch.from_numpy(made["inputs"]).float()
    pool = [v.to(args.device) for v in (torch.from_numpy(made["inputs"][:, A.KEPT].astype(np.float16)), torch.from_numpy(made["move"])[:, None].repeat(1, A.TOP),
                                        torch.eye(1, A.TOP).repeat(n, 1).half(), torch.full((n,), -1), torch.full((n,), -1), torch.full((n,), .75))]
    plays = A.Plays([], plans=(True, False), air=False, device=args.device)
    same = plays.batch(*(v[:batch] for v in pool))
    done = torch.cuda.synchronize if cuda else lambda: None

    def network(kind):
        torch.manual_seed(67)
        return made_of(**kind).scale_to(inputs).to(args.device)

    def learn(kind, seconds, plain=False, **way):
        """The seconds a step takes, the loss after the first ones, the memory it takes and the minutes until all runs."""
        model, found, order = network(kind), {}, torch.Generator(args.device).manual_seed(1)
        torch.manual_seed(68)  # which rows come in the mirror
        begun = time.perf_counter()

        def batches(epoch):
            for k in itertools.count():
                if k == args.warm:
                    with torch.no_grad():
                        found["loss"] = F.cross_entropy(model(*same.objects).float(), same.top1).item()
                    done()
                    found["ready"] = (time.perf_counter() - begun) / 60
                    start = time.perf_counter()
                elif k > args.warm and not (k - args.warm) % 10:
                    done()
                    if (took := time.perf_counter() - start) > seconds:
                        found["step"] = took / (k - args.warm)
                        return
                chosen = torch.randint(n, (batch,), generator=order, device=args.device)
                more = kind.get("moves", 1) - 1  # any will do to measure what it costs to learn them too
                yield plays.batch(*(v[chosen] for v in pool), *(v[chosen][:, None].expand(-1, more, -1) for v in pool[1:3] if more))

        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()), \
                sdpa_kernel(SDPBackend.MATH) if plain else contextlib.nullcontext():
            Optimise(epochs=1, minibatch_size=batch, shards=batches, model=model, device=args.device, log_every=10 ** 9, checkpoint_prefix=f"{tmp}/speed",
                     average=C.AVERAGE, mirror=True, muon=True, lr=A.RATE, rate=falling(20_000 * batch), **way)
        found["memory"] = torch.cuda.max_memory_reserved() / 1e9 if cuda else 0
        return found

    own = {"own FFNs, 8 blocks": {"ffn": "own"}}
    networks = {**own, **{name: FITTED[name] for name in ("fitted, 4 blocks", "fitted, 8 blocks")}} if args.fitted else NETWORKS
    depths = {**own, **FITTED} if args.fitted else {"usual, 8 blocks": {}, **{f"own FFNs, {k} blocks": {"ffn": "own", "blocks": k} for k in BLOCKS}}
    if args.decoders:
        from ffn_test import DECODERS, DEEPER
        networks, depths = {}, {**DECODERS, **DEEPER}
    usual, best = {}, {}

    def compare(ways):
        """A table for each network: how fast it learns in each of these ways."""
        for name, kind in networks.items():
            C.stage(f"Learning, {name}, {sum(w.numel() for w in network(kind).parameters()) / 1e6:.1f}M weights, batches of {batch:,}")
            print(f"{'':18}{'rows a second':>15}{'':>9}{'loss after':>12}{'memory':>10}{'ready after':>13}{'a big run takes':>17}", flush=True)
            for way in ways:
                try:
                    found = learn(kind, args.seconds, **WAYS[way])
                except Exception:
                    traceback.print_exc()
                    print(f"{way:18}  doesn't run here", flush=True)
                    continue
                first = usual.setdefault(name, found)
                right = abs(found["loss"] - first["loss"]) < SAME
                print(f"{way:18}{batch / found['step']:>15,.0f}{f'x {first['step'] / found['step']:.2f}':>9}{found['loss']:>12.4f}{found['memory']:>7.1f} GB"
                      f"{found['ready']:>9.1f} min{LONG / batch * found['step'] / 3600:>13.1f} h" + ("" if right else "   ANOTHER LOSS, so this way is no good"), flush=True)
                if right and (name not in best or found["step"] < best[name][1]["step"]):
                    best[name] = way, found

    compiled = [way for way in args.ways if WAYS[way].get("compile_model")]
    compare([way for way in args.ways if way not in compiled])

    C.stage("What each block costs: moves a second")
    ways = [(cars, record) for record in ((False, True) if cuda else (False,)) for cars in CARS]
    print(f"{'':28}{'weights':>9}" + "".join(f"{f'plays {cars:,}':>14}" + "*" * record for cars, record in ways) + f"{f'learns {batch:,}':>15}{'a big run takes':>17}", flush=True)
    for name, kind in depths.items():
        net, line = network(kind).eval(), []
        for cars, record in ways:
            try:
                line.append(f"{moves(net, inputs, cars, args.seconds / 6, record):>14,.0f}" + " " * record)
            except Exception:
                traceback.print_exc()
                line.append(f"{'-':>14}" + " " * record)
        step = learn(kind, args.seconds / 2)["step"]
        print(f"{name:28}{sum(w.numel() for w in net.parameters()) / 1e6:>8.1f}M" + "".join(line) + f"{batch / step:>15,.0f}{LONG / batch * step / 3600:>15.1f} h", flush=True)
    print("* recorded as a CUDA graph" * cuda, flush=True)

    if cuda and networks:
        name, kind = list(networks.items())[1]
        C.stage(f"What the graphics card spends its time on, {name}")
        try:
            print(where_to(network(kind), same, Optimise), flush=True)
        except Exception:
            traceback.print_exc()

    if compiled and not missing:  # last, because new kernels could end the whole process, and what is above would be lost
        compare(compiled)

    if best:
        C.stage("Summary")
    for name, (way, found) in best.items():
        print(f"{name}: fastest is '{way}', {batch / found['step']:,.0f} rows a second.", flush=True)


def play(net, rows, record=False):
    """A function that picks a move for each of these rows, from the numbers on the network's device to moves in the processor's memory.
    record: as a CUDA graph."""
    import torch
    from loader import OBJ_LENGTHS

    device = next(net.parameters()).device
    seen = [part.contiguous() for part in rows.to(device).split(OBJ_LENGTHS, 1)]

    def odds(rows_):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=not record):
            return (net(*rows_).float() / .5).softmax(1)  # the temperature of our matches

    if not record:
        return lambda: torch.multinomial(odds(seen), 1).cpu()
    still = [part.clone() for part in seen]
    for _ in range(3):
        odds(still)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = odds(still)

    def once():
        for old, new in zip(still, seen):
            old.copy_(new)
        graph.replay()
        return torch.multinomial(out, 1).cpu()
    assert (once(), torch.allclose(out, odds(seen), atol=2e-2))[1], "the recorded network has other odds"
    return once


def moves(net, inputs, cars, seconds, record=False):
    """How many moves a second a network plays with so many cars at once. inputs: some rows [n, 234]."""
    import torch

    with torch.inference_mode():
        work = play(net, inputs.repeat(cars // len(inputs) + 1, 1)[:cars], record)
        for _ in range(5 if seconds else 1):
            work()
        start, calls = time.perf_counter(), 0
        while not calls or time.perf_counter() - start < seconds:
            work()  # it ends in the processor's memory, so it has been waited for
            calls += 1
        return calls * cars / (time.perf_counter() - start)


def where_to(net, same, optimise, steps=12):
    """The kernels that take most of the time of some training steps."""
    from torch.profiler import ProfilerActivity, profile

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()):
        def run(name):
            optimise(epochs=1, minibatch_size=len(same.top1), shards=lambda epoch: [same] * steps, model=net, device="cuda", log_every=10 ** 9,
                     checkpoint_prefix=f"{tmp}/{name}", average=.1, mirror=True, muon=True, lr=1e-4)
        run("first")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as seen:
            run("second")
    parts = sorted((e for e in seen.key_averages() if e.self_device_time_total), key=lambda e: -e.self_device_time_total)
    whole = sum(e.self_device_time_total for e in parts)
    return f"{whole / steps / 1000:.1f} ms a step\n" + "\n".join(f"  {e.self_device_time_total / whole:>5.1%}{e.count / steps:>8.0f} calls  {e.key[:90]}" for e in parts[:18])


if __name__ == "__main__":
    main()
