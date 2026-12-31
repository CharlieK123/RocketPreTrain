"""Many 1v1 matches at once in RocketSim's own C++, for PPO: 60,000 rows a second on one processor core.

nexto_bc.Match drives one match from Python. This drives hundreds with one call, and works out the same 234 inputs
(test_foresee.py holds the two against each other). It's rlenv.cpp next to RocketSim's sources from PyPI. build() fetches
those, checks their hash and compiles both with zig, a compiler that comes as a Python package. That takes a few minutes, once.
"""
import ctypes as C
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VERSION = "2.1.1.post1"
WEIGHTS = ("goal", "concede", "touch", "accel", "height", "b2g", "b2gvel", "p2b", "align", "boost", "demo", "zero_sum", "gamma", "save_boost", "air", "facing")
INPUTS, STATE = 234, 101
SHA = "2df7af8cddef4ef988cbbfa67ddc5bba11b65dc1155e1ce79ce29608d25336a8"
P = C.c_void_p
_lib = None


def library():
    return HERE / "build" / ("rlenv.dll" if os.name == "nt" else "librlenv.so")


def build(jobs=None):
    """Compile the simulator, unless that has been done from the same sources."""
    out = library()
    mark = out.with_suffix(".json")
    want = {"code": hashlib.sha256((HERE / "rlenv.cpp").read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "rocketsim": SHA}
    if out.exists() and mark.exists() and json.loads(mark.read_text()) == want:
        return out
    try:
        import ziglang  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ziglang==0.17.1"], check=True)
    work = HERE / "build"
    work.mkdir(exist_ok=True)
    source = work / f"RocketSim-{VERSION}"
    if not source.exists():
        about = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/rocketsim/{VERSION}/json", timeout=60))
        url = next(u["url"] for u in about["urls"] if u["packagetype"] == "sdist")
        packed = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.sha256(packed).hexdigest() != SHA:
            raise RuntimeError("RocketSim's sources on PyPI aren't those that this was written for")
        (work / "source.tar.gz").write_bytes(packed)
        with tarfile.open(work / "source.tar.gz") as tar:
            tar.extractall(work / "unpacked", filter="data")
        (work / "unpacked" / f"RocketSim-{VERSION}").rename(source)
    # Windows doesn't tell this file from the C++ header <version>, and it lies in a folder that is searched for headers.
    (source / "libsrc/bullet3-3.24/VERSION").unlink(missing_ok=True)
    parts = sorted(p for d in ("src", "libsrc") for p in (source / d).rglob("*.cpp")) + [HERE / "rlenv.cpp"]
    target = ["-target", "x86_64-windows-gnu"] if os.name == "nt" else []
    # Every processor since 2013 has AVX2. -march=native would fail on one that zig doesn't know.
    how = [*target, "-std=c++20", "-O3", "-mavx2", "-mfma", "-fno-math-errno", "-fPIC", "-DNDEBUG", "-DRS_DONT_LOG", "-DRS_MAX_SPEED", "-D_USE_MATH_DEFINES", "-w",
           *(f"-I{source / d}" for d in ("src", "libsrc", "libsrc/bullet3-3.24"))]
    zig = [sys.executable, "-m", "ziglang", "c++"]
    (work / "parts").mkdir(exist_ok=True)

    def compile_one(part):
        o = work / "parts" / ("_".join(part.relative_to(source).parts if source in part.parents else part.parts[-1:]) + ".o")
        if not o.exists() or part.name == "rlenv.cpp":
            done = subprocess.run([*zig, *how, "-c", str(part), "-o", str(o) + ".new"], capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f"{part.name} didn't compile:\n{done.stderr[-3000:]}")
            os.replace(str(o) + ".new", o)
        return str(o)

    with ThreadPoolExecutor(jobs or os.cpu_count() or 2) as pool:
        made = list(pool.map(compile_one, parts))
    lines = work / "parts.txt"
    lines.write_text("\n".join(Path(m).as_posix() for m in made))
    subprocess.run([*zig, *target, "-shared", "-O3", "-s", "-o", str(out), f"@{lines}"], check=True)
    mark.write_text(json.dumps(want))
    return out


def lib():
    global _lib
    if _lib is None:
        from bc_loader import COOLDOWN, IS_BIG, PAD_XY
        from rlgym.rocket_league import sim

        L = C.CDLL(str(library()))
        L.re_create.restype, L.re_create.argtypes = P, [C.c_int, C.c_uint64, C.c_int]
        for name, kinds in dict(re_free=[P], re_table=[P, P, C.c_int], re_weights=[P, P], re_limits=[P, C.c_int, C.c_int], re_reset=[P], re_obs=[P, P],
                                re_arrays=[P] * 5, re_step=[P] * 7, re_stats=[P, P], re_set_states=[P, P], re_init=[C.c_char_p, P, P, P, P]).items():
            getattr(L, name).argtypes = kinds
        L.re_step.restype = C.c_int
        places = [np.ascontiguousarray(v, np.float32) for v in (PAD_XY[:, 0], PAD_XY[:, 1], COOLDOWN, IS_BIG)]
        meshes = Path(sim.__file__).parent / "collision_meshes"
        if L.re_init(str(meshes).encode(), *(v.ctypes.data for v in places)) != 16:
            raise RuntimeError("The simulator didn't find the field's walls")
        _lib = L
    return _lib


class Matches:
    """n matches, both cars of each. match: full games of 5 minutes with overtime. Without it every goal starts a new kick-off,
    and so do `longest` decisions, or `idle` ones without a touch, which don't count as an end of the play.
    workers: the matches are shared out over so many threads."""

    def __init__(self, n, seed, table, match=False, weights=None, longest=0, idle=0, workers=1):
        L = lib()
        self.n, self.table = n, np.ascontiguousarray(table, np.float32)
        weights = weights or {}
        if set(weights) - set(WEIGHTS):
            raise ValueError(f"unknown rewards {set(weights) - set(WEIGHTS)}")
        w = np.array([weights.get(k, 0.) for k in WEIGHTS], np.float32)
        edges = np.linspace(0, n, min(workers, n) + 1).astype(int)
        self.parts = [slice(a, b) for a, b in zip(edges, edges[1:])]
        self.handles = []
        for i, s in enumerate(self.parts):
            h = L.re_create(s.stop - s.start, seed * 1009 + i, int(match))
            if not h:
                raise RuntimeError("The simulator's boost pads aren't those of the rows")
            L.re_table(h, self.table.ctypes.data, len(self.table))
            L.re_weights(h, w.ctypes.data)
            L.re_limits(h, longest, idle)
            self.handles.append(h)
        self.pool = ThreadPoolExecutor(len(self.parts)) if len(self.parts) > 1 else None
        self.seen = np.zeros((n, 2, INPUTS), np.float32)
        self.reward, self.done, self.scorer = np.zeros((n, 2), np.float32), np.zeros(n, np.uint8), np.zeros(n, np.int8)
        self.cut_seen, self.cut = np.zeros((n, 2, INPUTS), np.float32), np.zeros(n, np.int32)
        self.each(lambda L, h, s: L.re_reset(h))

    def each(self, f):
        L = lib()
        if self.pool:
            return list(self.pool.map(lambda pair: f(L, *pair), zip(self.handles, self.parts)))
        return [f(L, h, s) for h, s in zip(self.handles, self.parts)]

    def observe(self):
        """What both cars of all matches see, [n, 2, 234]. The same array every time."""
        self.each(lambda L, h, s: L.re_obs(h, self.seen[s].ctypes.data))
        return self.seen

    def step(self, moves):
        """moves [n, 2]: numbers of the table. Fills reward [n, 2], done [n] (1 goal, 2 cut off, 3 game over) and scorer [n] (0, 1, -1 nobody).
        Returns the matches that were cut off, and what their cars saw last."""
        moves = np.ascontiguousarray(moves, np.int32).reshape(self.n, 2)
        if moves.min() < 0 or moves.max() >= len(self.table):
            raise ValueError("no such move")

        def one(L, h, s):
            k = L.re_step(h, moves[s].ctypes.data, self.reward[s].ctypes.data, self.done[s].ctypes.data, self.scorer[s].ctypes.data,
                          self.cut_seen[s].ctypes.data, self.cut[s].ctypes.data)
            return np.arange(s.start, s.start + k), s.start
        found = self.each(one)
        at = np.concatenate([a for a, _ in found])
        return np.concatenate([self.cut[a] + start for a, start in found]), self.cut_seen[at]

    def states(self):
        """cars [n, 2, 26], ball [n, 9], pads [n, 34], clock and score [n, 6]."""
        out = [np.zeros((self.n, *shape), np.float32) for shape in ((2, 26), (9,), (34,), (6,))]
        self.each(lambda L, h, s: L.re_arrays(h, *(v[s].ctypes.data for v in out)))
        return out

    def put(self, states):
        states = np.ascontiguousarray(states, np.float32)
        if states.shape != (self.n, STATE):
            raise ValueError("a state has 101 numbers")
        self.each(lambda L, h, s: L.re_set_states(h, states[s].ctypes.data))

    def close(self):
        handles, self.handles = self.handles, []
        for h in handles:
            lib().re_free(h)
        if self.pool:
            self.pool.shutdown()
