"""model/entity.py's networks on kernels of our own (card.cu), so that a graphics card gets a few large jobs instead of many small ones.

PyTorch starts a job for every small step. A look of 1 + 3 takes about 600 of them, a step of learning 2,000. On the PC each costs the processor 22
microseconds, and still 2 on the card when they are recorded. And its attention goes through a square of 64 x 64 for the 5 x 5 numbers that are needed, or
the 1 x 5 of a decoder. Here a look takes 45 jobs and a step 187: the matrix products, as PyTorch starts them, and between two of them one kernel for all
the rest. The weights are laid out for that once, not at every look.

It's the same network with the same weights. What comes out differs by rounding alone, and no more than PyTorch's half precision does.

    look = Look(net, 1024).record()                # plays up to 1,024 cars at once
    moves = look(rows)
    Optimise(..., muon=True, card=True)            # learns, with the running mean (model/train.py)

PyTorch brings NVIDIA's compiler along, also in Windows. It builds the kernels in about 2 seconds, so nothing has to be installed.
"""
import ctypes
import functools
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from model.sight import FINE, PATH, SIZE, TIMES

SEEN = 838  # columns that the kernel `inputs` writes
FIRST = {"own": (0, 157, slice(0, 1)), "cars": (157, 57, slice(1, 4)), "pads": (328, 510, slice(4, 5))}  # where numbers of tokens begin, how many each has, which tokens
SOME, CHOICES, TILE = 16, 12, (8, 128)  # as in card.cu
LATER = .5  # as in model/train.py
P = 4.7750 / 2 / 2.0315  # of Muon's steps: see Learner.optimiser
Q = 3.4445 - 2.0315 * P ** 2
KINDS = {torch.bfloat16: [], torch.float16: ["-DFP16"], torch.float32: ["-DFULL"]}


# ---- The card

def compiler():
    """NVIDIA's compiler as PyTorch brings it along: a file beside its own ones in Windows, a package of its own in Linux."""
    if sys.platform == "win32":
        return ctypes.CDLL(str(next(file for file in (Path(torch.__file__).parent / "lib").glob("nvrtc64_*.dll") if ".alt" not in file.name)))  # that one lacks a part
    folder = next(Path(torch.__file__).parent.parent.glob("nvidia/cu*/lib/libnvrtc.so*")).parent
    ctypes.CDLL(str(next(folder.glob("libnvrtc-builtins.so*"))), mode=ctypes.RTLD_GLOBAL)
    return ctypes.CDLL(str(next(folder.glob("libnvrtc.so*"))))


@functools.lru_cache(None)
def built(source, *options):
    """The machine code of these kernels."""
    lib, program, size = compiler(), ctypes.c_void_p(), ctypes.c_size_t()
    lib.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"card.cu", 0, None, None)
    failed = lib.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*(option.encode() for option in options)))
    kind = "ProgramLog" if failed else "CUBIN"
    getattr(lib, f"nvrtcGet{kind}Size")(program, ctypes.byref(size))
    out = ctypes.create_string_buffer(size.value)
    getattr(lib, f"nvrtcGet{kind}")(program, out)
    if failed:
        raise RuntimeError(f"The kernels can't be built:\n{out.value.decode(errors='replace')}")
    return out.raw


@functools.lru_cache(None)
def driver():
    """NVIDIA's driver."""
    return ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")


def check(failed):
    if failed:
        name = ctypes.c_char_p()
        driver().cuGetErrorName(failed, ctypes.byref(name))
        raise RuntimeError(f"The graphics card refused a kernel: {(name.value or b'?').decode()}")


def load(code, *names):
    """These kernels out of machine code, ready to be started."""
    module, kernels = ctypes.c_void_p(), [ctypes.c_void_p() for _ in names]
    check(driver().cuModuleLoadData(ctypes.byref(module), code))
    for kernel, name in zip(kernels, names):
        check(driver().cuModuleGetFunction(ctypes.byref(kernel), module, name.encode()))
    return kernels


def start(kernel, blocks, threads, held, shared=0):
    """Starts a kernel in PyTorch's queue. blocks: how many, in three directions, each with so many threads. held: its arguments as ctypes. shared: bytes of
    memory that the threads of a block share, if the kernel itself doesn't say."""
    pointers = (ctypes.c_void_p * len(held))(*map(ctypes.addressof, held))
    check(driver().cuLaunchKernel(kernel, *blocks, threads, 1, 1, shared, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), pointers, None))


def options_for(width, moves, half, turned=None):
    """What card.cu has to know about a network. turned: what Muon turns its matrices in, if not in the same kind of number."""
    return [f"-DWIDTH={width}", f"-DMOVES={moves}", *KINDS[half], *["-DTURN_FP16"] * (turned == torch.float16)]


class Card:
    """Starts the kernels on the graphics card that PyTorch uses. PyTorch and these kernels take turns in the same queue."""

    def __init__(self, *kind):
        """kind: as for options_for"""
        source = Path(__file__).with_name("card.cu").read_text(encoding="utf-8")
        torch.zeros(1, device="cuda")  # makes PyTorch open the card
        generation, step = torch.cuda.get_device_capability()
        names = re.findall(r"__global__ void (\w+)\(", source)
        self.kernels = dict(zip(names, load(built(source, f"--gpu-architecture=sm_{generation}{step}", *options_for(*kind)), *names)))

    def __call__(self, name, threads, block, *args):
        """Starts at least so many threads, in blocks of `block`."""
        start(self.kernels[name], (-(-threads // block), 1, 1), block, [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_void_p(a) if a is None else
                                                                       (ctypes.c_float if isinstance(a, float) else ctypes.c_int)(a) for a in args])


# ---- How the weights lie

def order():
    """Where each of the numbers of own car, game, other car and ball stands among those that Sight.seen gives with fine."""
    path, moment = 234 + sum(PATH) - 2 * len(TIMES), 234 + sum(PATH)
    own, other, ball = (234 + SIZE + sum(FINE[:k]) for k in range(3))
    return [*range(26), *range(own, own + FINE[0]), *range(234, path + len(TIMES)), *range(57, 64), *range(moment, 234 + SIZE),
            *range(26, 48), *range(other, other + FINE[1]), *range(path + len(TIMES), moment), *range(48, 57), *range(ball, ball + FINE[2])]


def layout(net):
    """What lies side by side for the products. matrices: name to [tokens, in, out] and each layer's weight, with its token and first column.
    vectors: name to [tokens, size] and the same for biases, scales and shifts."""
    matrices, vectors = {}, {}

    def products(name, rows, bias=True):
        """rows: for each token the layers that get the same input."""
        def parts(kind):
            return [(t, sum(one.out_features for one in row[:i]), getattr(layer, kind)) for t, row in enumerate(rows) for i, layer in enumerate(row)]
        out = -(-sum(one.out_features for one in rows[0]) // 8) * 8  # only 279 moves aren't such a number. The card multiplies odd ones more slowly
        matrices[name] = (len(rows), rows[0][0].in_features, out), parts("weight")
        if bias:
            vectors[name] = (len(rows), out), parts("bias")

    def level(name, norm):
        vectors[name] = (2, len(norm.weight)), [(0, 0, norm.weight), (1, 0, norm.bias)]

    first = [[encoder.fc1] for encoder in net.encoders]
    for name, (_, _, tokens) in FIRST.items():
        products(name, first[tokens], False)
    vectors["first"] = (len(first), first[0][0].out_features), [(t, 0, layer.bias) for t, (layer,) in enumerate(first)]
    products("second", [[encoder.fc2] for encoder in net.encoders])
    for k, block in enumerate([*net.blocks, *net.decoder]):
        level(f"{k}.norm1", block.norm1), level(f"{k}.norm2", block.norm2)
        if hasattr(block, "key") and block.works == len(block.key.each):
            products(f"{k}.all", list(zip(block.query.each, block.key.each, block.value.each)))
        else:
            moves = [block.move_key, block.move_value] if hasattr(block, "move_key") else []
            products(f"{k}.ask", list(zip(*(part.each for part in (block.query, *moves)))))
            if hasattr(block, "key"):
                products(f"{k}.known", list(zip(block.key.each, block.value.each)))
        for part in "out", "up", "down":
            products(f"{k}.{part}", list(zip(getattr(block, part).each)))
    if len(net.decoder):
        level("norm", net.norm)
        sets = [(net.key, net.value), *zip(getattr(net, "keys", []), getattr(net, "values", []))]  # blocks without one read by the one before
        for i, (key, value) in enumerate(sets):
            products(f"{len(net.blocks) + i}.known", list(zip(key.each, value.each)))
    if net.moves > 1:
        products("said1", [[net.said.fc1]]), products("said2", [[net.said.fc2]])
        vectors["turn"] = (net.moves - 1, net.turn.shape[2]), [(0, 0, net.turn)]
    products("policy1", [[net.policy.fc1]]), products("policy2", [[net.policy.fc2]])
    return matrices, dict(sorted(vectors.items(), key=lambda one: "norm" in one[0]))  # scales and shifts at the end


def one_after_another(parts, apart=64):
    """Where each of these begins in one long tensor, and how long that is."""
    begin, at = {}, 0
    for name, (shape, _) in parts.items():
        begin[name], at = at, at + -(-math.prod(shape) // apart) * apart
    return begin, at


def lines(n):
    return -(-n // SOME)


# ---- The network as a list of jobs

class Jobs:
    """The way through a network for `rows` rows at a time.

    half: what its values and weights are in between two kernels: torch.bfloat16 as in PyTorch's autocast, torch.float16 or torch.float32. In float16 the sums of
    the products are kept in float16 too. That is twice as fast on paper, and still nearer to float32 than bfloat16 is (docs/handoff/ARCHITECTURE.md).
    seed: of the dice that moves are drawn with. Two players with the same one and the same odds always draw the same."""

    learns = False

    def __init__(self, net, rows, half=torch.bfloat16, turned=None, seed=67):
        if net.path != "cars" or hasattr(net, "learned"):
            raise ValueError("There are no kernels for a network with a learned token, or in which the cars don't get the path of the ball")
        if net.policy.fc1.in_features % 128:
            raise ValueError("There are only kernels for networks 128 wide, or a multiple of it")
        self.net, self.n, self.half, self.turned = net, rows, half, turned or half
        self.device, self.width = net.policy.fc1.weight.device, net.policy.fc1.in_features
        self.start = Card(self.width, net.policy.fc2.out_features, half, self.turned)
        (self.matrices, self.vectors), self.jobs, self.backs, self.slopes = layout(net), [], [], {}
        (self.at, self.long), (self.place, self.count) = map(one_after_another, (self.matrices, self.vectors))
        self.halves, self.numbers = self.room(self.long), self.room(self.count, kind=torch.float32)
        self.w, self.v = self.views(self.halves, self.numbers)
        self.rows, self.luck = self.room(rows, 234, kind=torch.float32), torch.tensor([0, seed], dtype=torch.int32, device=self.device)
        self.build()
        self.take()

    def room(self, *shape, kind=None):
        return torch.zeros(shape, dtype=kind or self.half, device=self.device)

    def views(self, *flat):
        return ({name: long[begin[name]:begin[name] + math.prod(shape)].view(shape) for name, (shape, _) in parts.items()}
                for long, parts, begin in zip(flat, (self.matrices, self.vectors), (self.at, self.place)))

    def pairs(self, *flat):
        """Each weight of the network, and the place that belongs to it in these two long tensors."""
        for views, parts in zip(self.views(*flat), (self.matrices, self.vectors)):
            for name, (_, some) in parts.items():
                for t, first, weight in some:
                    out = len(weight)
                    yield weight, (views[name][t, :weight.shape[1], first:first + out].mT if weight.ndim == 2 else views[name][t, first:first + out] if weight.ndim == 1 else
                                   views[name].view(weight.shape))

    @torch.no_grad()
    def take(self):
        """The weights of the network as they are now."""
        for weight, place in self.pairs(self.halves, self.numbers):
            place.copy_(weight)

    @torch.no_grad()
    def run(self):
        sums = torch.backends.cuda.matmul
        usual, sums.allow_fp16_accumulation = sums.allow_fp16_accumulation, torch.float16 in (self.half, self.turned)
        try:
            for job in self.jobs:
                job()
        finally:
            sums.allow_fp16_accumulation = usual

    def record(self):
        """From now on the processor starts all jobs with a single call."""
        kept = [v.clone() for v in self.keeps()]
        self.run()  # whatever is made when it's first used, is made now
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.run()
        for v, before in zip(self.keeps(), kept):
            v.copy_(before)
        self.run = graph.replay
        return self

    def keeps(self):
        """What changes for good when the jobs are done."""
        return [self.luck]

    # The parts of the network. Each adds its jobs. If it learns, each also leaves a function that will add those of the way back, last part first.
    # slopes: those of the loss, by where the numbers lie that they belong to.

    def do(self, function, *args, **more):
        self.jobs.append(lambda: function(*args, **more))

    def kernel(self, *args):
        self.jobs.append(lambda: self.start(*args))

    def slope(self, x, new=None):
        if new is not None:
            self.slopes[x.data_ptr()] = new
        return self.slopes[x.data_ptr()][:len(x)]

    def times(self, x, name, out=None, known=False, some=None):
        """x [tokens, n, size] times these weights. known: x itself has nothing to learn. some: only the first ones of the results."""
        w = self.w[name][..., :some]
        out = self.room(*x.shape[:2], w.shape[2]) if out is None else out
        self.do(torch.bmm, x, w, out=out)

        def back():
            slope = self.slope(out)
            self.do(torch.bmm, x.mT, slope, out=self.dw[name])
            if known:
                return
            if x.data_ptr() in self.slopes:  # another part reads it as well
                self.do(torch.baddbmm, self.slope(x), slope, w.mT, out=self.slope(x))
            else:
                self.do(torch.bmm, slope, w.mT, out=self.slope(x, self.room(*x.shape)))
        self.backs.append(back)
        return out

    def act(self, x, bias):
        """gelu. In place if there's no way back, which needs what went in."""
        tokens, n, size = x.shape
        out = self.room(*x.shape) if self.learns else x
        self.kernel("act", x.numel() // 4, 256, x, self.v[bias], out, n, size, tokens)

        def back():
            y = self.slope(x, self.slope(out))
            self.kernel("act_back", lines(n) * tokens * (size // 4), 256, y, x, self.v[bias], y, self.part(bias), n, size, tokens, self.parts.shape[1])
        self.backs.append(back)
        return out

    def norm(self, old, more, bias, level):
        """The sum so far, and what LayerNorm tells of it to the next part. Any of these can be left out."""
        tokens, n, w = (old if more is None else more).shape
        total, told = old if more is None else self.room(tokens, n, w), self.room(tokens, n, w) if level else None
        scale, shift = self.v[level] if level else (None, None)
        self.kernel("add_norm", tokens * n * 32, 128, old, more, self.v[bias] if bias else None, scale, shift, None if more is None else total, told, n, tokens)

        def back():
            behind, out = self.slopes.get(total.data_ptr()), self.room(tokens, n, w) if level else None
            self.kernel("norm_back", lines(n) * tokens * 32, 128, total, self.slope(told) if level else None, behind, scale, out, self.level(level) if level else None,
                        self.part(bias) if bias else None, n, tokens, 0 if behind is None else len(behind), self.levels.shape[1], self.parts.shape[1])
            for x in old, more:
                if x is not None:
                    self.slope(x, out if level else behind)
        self.backs.append(back)
        return total, told

    def attend(self, ask, known, ask_bias, known_bias, skip, moves=False):
        """known: [tokens, n, size] in which keys begin at `skip`, and the values right after them. The biases by name.
        moves: ask holds several moves of each row, with keys and values of their own."""
        w, n, heads = self.width, known.shape[1], self.width // 64
        heard, which = self.room(*ask.shape[:2], w), "attend_moves" if moves else "attend_all" if len(ask) == 5 else "attend_one"

        def three(ask, known):
            return ask, known[..., skip:], known[..., skip + w:]
        self.kernel(which, n * heads * 32, 256, *three(ask, known), *three(self.v[ask_bias], self.v[known_bias]), heard, n, ask.shape[2], known.shape[2])

        def back():
            more = known.data_ptr() in self.slopes  # another block has the same keys and values
            known_back = self.slope(known) if more else self.slope(known, self.room(*known.shape))
            ask_back = known_back if ask is known else self.slope(ask, self.room(*ask.shape))
            parts, known_parts = self.part(ask_bias), self.part(known_bias)
            self.kernel("un" + which, lines(n) * heads * 32, 256, *three(ask, known), *three(self.v[ask_bias], self.v[known_bias]), self.slope(heard), *three(ask_back, known_back),
                        parts, known_parts[skip:], known_parts[skip + w:], n, ask.shape[2], known.shape[2], self.parts.shape[1], int(more))
        self.backs.append(back)
        return heard

    def spread(self, x):
        """A token for each move, the later ones with what was played before them."""
        n, later = self.n, self.net.moves - 1
        self.said, moves = self.room(later * n, kind=torch.int64), self.room(1, later * n, 8)
        self.do(torch.index_select, self.net.table.to(self.half), 0, self.said, out=moves[0])
        more = self.times(self.act(self.times(moves, "said1", known=True), "said1"), "said2")
        out = self.room(1, (later + 1) * n, self.width)
        self.kernel("spread", out.numel() // 4, 256, x, more, self.v["said2"], self.v["turn"], out, n, later)

        def back():
            slope = self.slope(out)
            self.slope(more, slope[:, n:])
            self.kernel("unspread", lines(n) * (self.width // 4), 256, slope, self.slope(x, self.room(*x.shape)), self.part("said2"), self.part("turn"), n, later, self.parts.shape[1])
        self.backs.append(back)
        return out

    def build(self):
        n, w, net = self.n, self.width, self.net
        writes = self.learns and net.moves > 1  # in play only the first move is needed
        mean, scale = (v[order()].contiguous() for v in (net.sight.mu, 1 / net.sight.sd))
        seen, hidden = self.room(SEEN, n), self.room(5, n, w)
        self.kernel("inputs", n, 32, self.rows, mean, scale, seen, self.luck, n)
        for name, (begin, size, tokens) in FIRST.items():
            self.times(seen[begin:begin + size * len(range(5)[tokens])].view(-1, size, n).mT, name, hidden[tokens], known=True)
        self.backs.append(lambda: [self.slope(hidden[tokens], whole[tokens]) for whole in [self.slope(hidden)] for _, _, tokens in FIRST.values()])
        x, told = self.norm(None, self.times(self.act(hidden, "first"), "second"), "second", "0.norm1")
        blocks = [*net.blocks, *net.decoder]
        for k, block in enumerate(blocks):
            works, decoder = block.works, k >= len(net.blocks)
            if k == len(net.blocks):
                left = told  # by the encoder, for the decoder to read
                x, told = self.norm(self.spread(x[:1]) if writes else x[:1], None, None, f"{k}.norm1")
            if f"{k}.all" in self.w:
                ask = known = self.times(told, f"{k}.all")
                ask_bias = known_bias = f"{k}.all"
                skip = w
            else:
                ask_bias = f"{k}.ask"
                ask = self.times(told[:works], ask_bias, some=None if writes else w)
                if f"{k}.known" in self.w:
                    known_bias, skip = f"{k}.known", 0
                    known = self.times(left if decoder else told, known_bias)
            heard = self.attend(ask, known, ask_bias, known_bias, skip, writes and decoder)
            x, told = self.norm(x[:works], self.times(heard, f"{k}.out"), f"{k}.out", f"{k}.norm2")
            wide = self.act(self.times(told, f"{k}.up"), f"{k}.up")
            x, told = self.norm(x, self.times(wide, f"{k}.down"), f"{k}.down", None if k == len(blocks) - 1 else "norm" if k == len(net.blocks) - 1 else f"{k + 1}.norm1")
        self.logits = self.times(self.act(self.times(x, "policy1"), "policy1"), "policy2")
        self.finish()


class Look(Jobs):
    """Picks a move for each of up to `rows` rows [n, 234]. The moves and `odds`, those of all moves, stay until the next look. take: once the network has
    learned."""

    def __init__(self, net, rows, temperature=1., **kind):
        self.temperature = temperature
        super().__init__(net, rows, **kind)

    def finish(self):
        self.move, self.odds = self.room(self.n, kind=torch.int32), self.room(self.n, self.net.policy.fc2.out_features, kind=torch.float32)
        self.kernel("pick", self.n * 32, 128, self.logits, self.v["policy2"], self.luck, self.move, self.odds, self.n, 1 / self.temperature)

    def __call__(self, rows):
        self.rows[:len(rows)].copy_(rows)
        self.run()
        return self.move[:len(rows)]


class Learner(Jobs):
    """A step of learning as model/train.py takes it with Muon: the slopes, no longer than 1 together, the step (model/muon.py) and the running mean.

    larger: slopes are worked out so many times too large. torch.float16 needs it, because it knows no numbers as small as the slopes of a mean over a batch. It
    gets half as many as there are rows, if nothing else is said.
    turned: what Muon turns its matrices in, if not `half`."""

    learns = True

    def __init__(self, net, rows, larger=None, decay=.01, **kind):
        self.larger, self.decay, self.steps = float(larger or (rows / 2 if kind.get("half") == torch.float16 else 1)), decay, 0
        super().__init__(net, rows, **kind)

    def finish(self):
        full, n = torch.float32, self.logits.shape[1]
        self.begin = min(self.place[name] for name in self.vectors if "norm" in name)
        self.parts, self.levels = self.room(lines(n), self.begin, kind=full), self.room(max(lines(n), 5 * lines(self.n)), self.count - self.begin, kind=full)
        self.dhalves, self.dnumbers = self.room(self.long), self.room(self.count, kind=full)
        self.dw, _ = self.views(self.dhalves, self.dnumbers)
        self.ids, self.odds, self.sums = self.room(n, CHOICES, kind=torch.int64), self.room(n, CHOICES, kind=full), self.room(lines(n), 2, kind=full)
        self.kernel("judge", lines(n) * 32, 128, self.logits, self.v["policy2"], self.ids, self.odds, self.slope(self.logits, self.room(*self.logits.shape)), self.part("policy2"),
                    self.sums, n, self.n, self.parts.shape[1], self.larger / self.n)
        for back in reversed(self.backs):
            back()
        self.kernel("gather", self.begin, 256, self.parts, self.dnumbers, len(self.parts), self.begin)
        self.kernel("gather", self.count - self.begin, 256, self.levels, self.dnumbers[self.begin:], len(self.levels), self.count - self.begin)
        self.optimiser()

    def part(self, bias):
        return self.parts[0, self.place[bias]:]

    def level(self, name):
        return self.levels[0, self.place[name] - self.begin:]

    def optimiser(self):
        full = torch.float32
        self.weights, self.mean, self.average = (self.room(self.long, kind=full) for _ in range(3))
        self.vector_mean, self.vector_square, self.vector_average = (self.room(self.count, kind=full) for _ in range(3))
        self.now = self.room(8, kind=full)
        # Matrices of one size are turned together, if there are many. The few others join the smallest of these groups that they fit in, filled up with zeros, which
        # changes nothing (as_one in model/muon.py). Each keeps lying as it does for the network's products, so tall ones are turned from the other side
        found = []
        for name, ((_, size, out), some) in self.matrices.items():
            found += [(size, -(-len(weight) // 8) * 8, self.at[name] + t * size * out + first, out, max(weight.shape)) for t, first, weight in some]
        sizes, groups = Counter(one[:2] for one in found), defaultdict(list)
        common = sorted((size for size, count in sizes.items() if count > 4), key=math.prod)
        for one in found:
            groups[next((size for size in common if one[0] <= size[0] and one[1] <= size[1]), one[:2])].append(one)
        matrices, tiles, ends, together, places, to, area = [], [], [], [], [], 0, 0
        for (rows, columns), some in groups.items():
            rows = -(-rows // 8) * 8
            short = min(rows, columns)
            together.append((rows > columns, slice(to, to + len(some) * rows * columns), slice(area, area + len(some) * short ** 2), (len(some), rows, columns), (len(some), short, short)))
            for r, c, at, down, longer in some:
                tiles += [(len(matrices), y, x) for y in range(0, r, TILE[0]) for x in range(0, c, TILE[1])]
                ends.append(len(tiles))
                matrices.append((at, down, r, c, to, columns, longer))
                places += range(area, area + short ** 2, short + 1)
                to, area = to + rows * columns, area + short ** 2
        table, tiles, ends, places = (torch.tensor(v, dtype=torch.int32, device=self.device) for v in (matrices, tiles, ends, places))
        parts, count, block = 2048, len(matrices), TILE[0] * TILE[1] // 4
        threads = len(tiles) * block
        sums, tile_sums, lengths = self.room(2 * parts, kind=full), self.room(len(tiles), kind=full), self.room(count, kind=full)
        self.kernel("squares", 2 * parts * 32, 256, self.dhalves, self.dnumbers, sums, self.long, self.count, parts)
        self.kernel("clip", 1024, 1024, sums, self.now, 2 * parts, self.larger)
        self.kernel("momentum", threads, block, self.dhalves, self.mean, table, tiles, self.now, tile_sums)
        self.kernel("length", count * 32, 32, tile_sums, ends, lengths, count)
        ways, turned, squares, fourths = (self.room(n, kind=self.turned) for n in (to, to, area, area))
        self.kernel("ways", threads, block, self.dhalves, self.mean, table, tiles, self.now, lengths, ways)
        together = [(tall, ways[at].view(size), turned[at].view(size), squares[where].view(square), fourths[where].view(square)) for tall, at, where, size, square in together]
        for _ in range(5):  # orthogonal in model/muon.py: x = 3.4445 x - 4.7750 s x + 2.0315 s s x with s = x xT, which is (2.0315 (s - P)^2 + Q) x. After five the result lies in `turned`
            for tall, x, _, s, _ in together:
                self.do(torch.bmm, *((x.mT, x) if tall else (x, x.mT)), out=s)
            self.kernel("shift", len(places), 256, squares, places, len(places), -P)
            for _, _, _, s, f in together:
                self.do(torch.baddbmm, f, s, s, beta=0, alpha=2.0315, out=f)
            self.kernel("shift", len(places), 256, fourths, places, len(places), Q)
            for tall, x, y, _, f in together:
                self.do(torch.bmm, *((x, f) if tall else (f, x)), out=y)
            together = [(tall, y, x, s, f) for tall, x, y, s, f in together]
        self.kernel("descend", threads, block, turned, self.weights, self.halves, self.average, table, tiles, self.now)
        self.kernel("adam", self.count, 256, self.dnumbers, self.numbers, self.vector_mean, self.vector_square, self.vector_average, self.now, self.count)

    def keeps(self):
        return [self.halves, self.numbers, self.weights, self.mean, self.average, self.vector_mean, self.vector_square, self.vector_average, self.now]

    @torch.no_grad()
    def take(self, optim=None, average=None):
        """The weights of the network as they are now, and those of an optimiser (Muon) and of a running mean, in the order of net.parameters()."""
        super().take()
        self.average.zero_(), self.vector_average.zero_()
        for weight, place in self.pairs(self.weights, self.numbers):
            place.copy_(weight)
        mean = {id(weight): one for weight, one in zip(self.net.parameters(), average or self.net.parameters())}
        for weight, place in self.pairs(self.average, self.vector_average):
            place.copy_(mean[id(weight)])
        for kind, places in ("mean", (self.mean, self.vector_mean)), ("square", (self.mean, self.vector_square)):
            for weight, place in self.pairs(*places):
                if optim and kind in optim.state[weight]:
                    place.copy_(optim.state[weight][kind])
                    self.steps = int(optim.state[weight]["step"])

    @torch.no_grad()
    def give(self, optim=None, average=None):
        """The other way round."""
        for weight, place in self.pairs(self.weights, self.numbers):
            weight.copy_(place)
        if average:
            mean = {id(weight): one for weight, one in zip(self.net.parameters(), average)}
            for weight, place in self.pairs(self.average, self.vector_average):
                mean[id(weight)].copy_(place)
        if optim:
            for weight, place in self.pairs(self.mean, self.vector_mean):
                optim.state[weight].update(step=torch.tensor(float(self.steps)), mean=place.clone(memory_format=torch.contiguous_format))
            for weight, place in self.pairs(self.mean, self.vector_square):
                if weight.ndim != 2:
                    optim.state[weight]["square"] = place.clone()

    @torch.no_grad()
    def __call__(self, rows, ids, odds, rate, blend=0., later=None, said=None):
        """One step with these rows, up to as many as there is room for. Returns the sum of their losses, and in how many the likeliest move is the label's.

        ids, odds [n, 12]: moves and odds of the labels. rate: the learning rate. blend: how much of the new weights goes into the running mean.
        later, said: numbers and odds of the next moves [n, moves, 12], and what was played, from the first to the last but one [n, moves]."""
        n = len(rows)
        if later:
            next_ids, next_odds = later
            total = next_odds.sum(-1, keepdim=True)
            next_odds = next_odds / total.clamp_min(1e-6) * total.gt(1e-6).cummin(1).values * (LATER / next_odds.shape[1])
            self.ids.view(-1, self.n, CHOICES)[1:, :n] = next_ids.transpose(0, 1)
            self.odds.view(-1, self.n, CHOICES)[1:, :n] = next_odds.transpose(0, 1) * (self.n / n)
            self.said.view(-1, self.n)[:, :n] = said.T
        self.rows[:n].copy_(rows), self.ids[:n].copy_(ids), self.odds[:n].copy_(odds * (self.n / n))
        if n < self.n:  # rows without odds teach nothing
            self.odds.view(-1, self.n, CHOICES)[:, n:] = 0
        self.steps += 1
        self.now.copy_(torch.tensor([0, rate, 1 - rate * self.decay, 1 / (1 - .9 ** self.steps), 1 / (1 - .999 ** self.steps), blend, 0, 0]), non_blocking=True)
        self.run()
        loss, right = self.sums.sum(0)
        return loss * (n / self.n), right
