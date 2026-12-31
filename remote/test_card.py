"""model/card.py. python test_card.py

There is no graphics card here, so the kernels of card.cu are built for the processor. The threads of a block take turns, and each goes on until it has to
wait for the others. What they work out is compared with PyTorch's. How fast they are only a card can tell (remote/side_by_side.py)."""
import contextlib
import ctypes
import functools
import io
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import model.card
from learned_kick_offs import rows
from loader import OBJ_LENGTHS, ObservationBatch
from model.card import LATER, Learner, Look, built, options_for
from model.entity import EntityModel
from model.muon import Muon
from model.train import Optimise

FULL, BF16, FP16 = torch.float32, torch.bfloat16, torch.float16
NETWORKS = {"1 + 3": dict(blocks=(5,), decoder=3), "1 + 3, own keys": dict(blocks=(5,), decoder=3, own_keys=True), "2 + 2": dict(blocks=(5, 5), decoder=2),
            "EiT-3": dict(blocks=3), "1 + 3, 4 moves": dict(blocks=(5,), decoder=3, moves=4)}

HEAD = r'''
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <ucontext.h>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static thread_local
#define __align__(n) alignas(n)
struct Place { int x, y, z; };
struct Block { ucontext_t home; std::vector<ucontext_t> at; std::vector<std::vector<char>> stacks; std::vector<char> side, done; std::vector<unsigned> told[2]; int me; };
static thread_local Block* block;
static thread_local Place threadIdx, blockIdx, blockDim, gridDim;
static inline void __syncthreads() { swapcontext(&block->at[block->me], &block->home); }
template <class T> static T __shfl_xor_sync(unsigned, T v, int k) {
    int me = block->me, side = block->side[me];
    memcpy(&block->told[side][me], &v, 4), block->side[me] = 1 - side;
    __syncthreads();
    memcpy(&v, &block->told[side][me ^ k], 4);
    return v;
}
static inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static inline float from_fp16(unsigned short v) { return _cvtsh_ss(v); }
static inline unsigned short to_fp16(float v) { return _cvtss_sh(v, 0); }
'''
TAIL = r'''
static thread_local std::function<void()>* job;
static void one() { (*job)(); block->done[block->me] = 1; __syncthreads(); }
static void start(int blocks, int threads, bool wait, std::function<void()> f) {
#pragma omp parallel
    {
        Block mine;
        block = &mine, job = &f, gridDim = {blocks, 1, 1}, blockDim = {threads, 1, 1};
        mine.at.resize(threads), mine.side.resize(threads), mine.done.resize(threads), mine.told[0].resize(threads), mine.told[1].resize(threads);
        if (wait) mine.stacks.assign(threads, std::vector<char>(1 << 16));
#pragma omp for schedule(dynamic, 4)
        for (int x = 0; x < blocks; x++) {
            blockIdx = {x, 0, 0};
            if (!wait) { for (int t = 0; t < threads; t++) threadIdx = {t, 0, 0}, f(); continue; }
            for (int t = 0; t < threads; t++) {
                getcontext(&mine.at[t]), mine.at[t].uc_stack.ss_sp = mine.stacks[t].data(), mine.at[t].uc_stack.ss_size = 1 << 16;
                makecontext(&mine.at[t], one, 0), mine.done[t] = mine.side[t] = 0;
            }
            for (bool left = true; left;) {
                left = false;
                for (int t = 0; t < threads; t++) if (!mine.done[t]) threadIdx = {t, 0, 0}, mine.me = t, swapcontext(&mine.home, &mine.at[t]), left |= !mine.done[t];
            }
        }
    }
}
'''


@functools.lru_cache(None)
def library(*kind):
    """card.cu for the processor."""
    source = (HERE.parent / "model" / "card.cu").read_text(encoding="utf-8")
    starts = ""
    for name, args in re.findall(r'__global__ void (\w+)\((.*?)\)', source, re.S):
        body = source[source.index(f"void {name}("):]
        wait = re.search(r"\ball\(|_sync|__sync|attend", body[:body.index("\n}")])
        values = ", ".join(f"*({re.sub(r'\s*\b\w+$', '', arg.strip())}*)a[{i}]" for i, arg in enumerate(args.split(",")))
        starts += f'extern "C" void start_{name}(int blocks, int threads, void** a) {{ start(blocks, threads, {int(bool(wait))}, [&] {{ {name}({values}); }}); }}\n'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / "card.cpp").write_text(HEAD + source + TAIL + starts)
        subprocess.run(["g++", "-O1", "-march=native", "-fopenmp", "-shared", "-fPIC", "-w", "-Wl,-Bsymbolic", *options_for(*kind), "card.cpp", "-o", "card.so"], check=True, cwd=tmp)
        return ctypes.CDLL(str(Path(tmp) / "card.so"))


class Processor:
    """In place of model/card.py's Card."""

    def __init__(self, *kind):
        self.library, self.started = library(*kind), []

    def __call__(self, name, threads, block, *args):
        self.started.append(name)
        held = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_void_p(a) if a is None else (ctypes.c_float if isinstance(a, float) else ctypes.c_int)(a)
                for a in args]
        getattr(self.library, f"start_{name}")(-(-threads // block), block, (ctypes.c_void_p * len(held))(*map(ctypes.addressof, held)))


def labels(n, moves=1):
    """Odds of 12 moves for each row, and of its next ones. Some rows have no next ones."""
    ids, odds = torch.rand(n, moves, 279).topk(12).indices, torch.rand(n, moves, 12) ** 3
    odds /= odds.sum(-1, keepdim=True)
    if moves == 1:
        return ids[:, 0], odds[:, 0], None
    odds[3, 2:] = odds[5, 1:] = odds[7, 1] = 0
    return ids[:, 0], odds[:, 0], (ids[:, 1:], .9 * odds[:, 1:])


def far(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-9)).item()


@unittest.skipUnless(shutil.which("g++") and sys.platform == "linux", "needs g++")
class TestCard(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        mock.patch.object(model.card, "Card", Processor).start()
        self.addCleanup(mock.patch.stopall)
        x = torch.from_numpy(rows(600)["inputs"]).float()
        self.x = torch.cat((x, x + .3 * torch.randn_like(x)))[torch.randperm(2 * len(x))]

    def network(self, name, width=128):
        net = EntityModel(width=width, **NETWORKS[name]).scale_to(self.x)
        with torch.no_grad():
            for w in net.parameters():  # as if it had learned something
                w += .02 * torch.randn_like(w)
        return net

    def test_same_odds(self):
        for name in NETWORKS:
            net = self.network(name, 256 if name == "1 + 3, own keys" else 128)
            with torch.no_grad():
                right = [(net(*x.split(OBJ_LENGTHS, 1)) / .5).softmax(1) for x in (self.x[:40], self.x[40:70])]
            for half, near in (FULL, 1e-6), (BF16, 1e-3), (FP16, 1e-4):
                look = Look(net, 40, .5, half=half)
                look(self.x[:40])
                torch.testing.assert_close(look.odds, right[0], atol=near, rtol=0)
                self.assertEqual(look(self.x[40:70]).shape, (30,))
                torch.testing.assert_close(look.odds[:30], right[1], atol=near, rtol=0)
            print(f"{name}: a look is {len(look.jobs)} jobs", flush=True)

    def test_luck(self):
        """Moves come as often as their odds say, and other ones at each look."""
        n, logits, luck = 8192, 2 * torch.randn(279), torch.tensor([0, 67], dtype=torch.int32)
        moves, odds, card = torch.empty(2, n, dtype=torch.int32), torch.empty(n, 279), Processor(128, 279, FULL)
        for out in moves:
            luck[0] += 1
            card("pick", n * 32, 128, F.pad(logits, (0, 1)).expand(n, -1).contiguous(), torch.zeros(280), luck, out, odds, n, 2.)
        torch.testing.assert_close(odds[17], (2 * logits).softmax(0))
        self.assertGreater((moves[0] != moves[1]).sum().item(), n / 4)
        for out in moves:
            self.assertLess(((torch.bincount(out, minlength=279) / n - odds[0]).abs() / (odds[0] / n).sqrt().clamp_min(1 / n)).max().item(), 5)

    def test_own_dice(self):
        """Two players with other seeds draw other moves from the same odds, look by look."""
        net, x = self.network("EiT-3"), self.x[:64]
        one, same, other = ([look(x).clone() for _ in range(3)] for look in (Look(net, 64, half=FP16, seed=seed) for seed in (5, 5, 6)))
        for k in range(3):
            self.assertTrue(torch.equal(one[k], same[k]))
            for moves in other[k], one[k - 1]:
                self.assertGreater((one[k] != moves).sum(), 10)
        with self.assertRaisesRegex(ValueError, "128 wide"):
            Look(EntityModel(width=64, blocks=3), 8)

    def steps(self, name, half, n=24, room=24, count=2):
        """The first steps of a training here and in PyTorch, both in full precision but for `half`."""
        net = self.network(name)
        learner, optim = Learner(net, room, half=half), Muon(net.parameters(), one_go=True)
        weights = list(net.parameters())
        mean = [w.detach().clone() for w in weights]
        for step in range(count):
            x, (ids, odds, later) = self.x[torch.randperm(len(self.x))[:n]], labels(n, net.moves)
            said = {"said": torch.cat((ids[:, :1], later[0][:, :-1, 0]), 1)} if later else {}
            optim.zero_grad()
            logits = net(*x.split(OBJ_LENGTHS, 1), **said)
            first = logits[0] if later else logits
            loss = -(odds * first.log_softmax(-1).gather(1, ids)).sum(1).mean()
            whole = loss
            if later:
                next_ids, next_odds = later
                missed = -(next_odds / next_odds.sum(-1, keepdim=True).clamp_min(1e-6) * logits[1:].log_softmax(-1).transpose(0, 1).gather(-1, next_ids)).sum(-1)
                whole = loss + LATER * (missed * next_odds.sum(-1).gt(1e-6).cummin(1).values).mean()
            whole.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.)
            rate, blend = .01 / (step + 1), 1 / (step + 2)
            lost, right = learner(x, ids, odds, rate, blend, later, *said.values())
            yield net, learner, loss.item(), lost.item() / n, (first.argmax(-1) == ids.gather(1, odds.argmax(1, keepdim=True))[:, 0]).sum().item(), right.item()
            optim.param_groups[0]["lr"] = optim.param_groups[1]["lr"] = rate
            optim.step()
            torch._foreach_lerp_(mean, weights, blend)
        now = [w.detach().clone() for w in weights]
        again, there = Muon(net.parameters()), [torch.empty_like(w) for w in weights]
        learner.give(again, there)
        for right, found in (now, weights), (mean, there), *(([optim.state[w][kind] for w in weights if kind in optim.state[w]], [again.state[w][kind] for w in weights if kind in optim.state[w]]) for kind in ("mean", "square")):
            self.assertLess(max(map(far, found, right)), 1e-3)

    def test_same_steps(self):
        """The same slopes, weights, running mean and memory of the optimiser as PyTorch has, also for a batch that doesn't fill the room."""
        for name, room in ("1 + 3", 24), ("1 + 3, own keys", 40), ("2 + 2", 24), ("EiT-3", 24), ("1 + 3, 4 moves", 24), ("1 + 3, 4 moves", 40):
            for net, learner, *figures in self.steps(name, FULL, room=room):
                self.assertAlmostEqual(figures[0], figures[1], 5)
                self.assertEqual(figures[2], figures[3])
                gaps = [far(place * learner.now[0], weight.grad) for weight, place in learner.pairs(learner.dhalves, learner.dnumbers)]
                self.assertEqual(len(gaps), len(list(net.parameters())))
                self.assertLess(max(gaps), 1e-4)
            print(f"{name}, 24 rows in a room of {room}: slopes at most {max(gaps):.1e} off", flush=True)

    def test_half(self):
        """In half precision the slopes are as near to the exact ones as PyTorch's own."""
        net, (ids, odds, _) = self.network("1 + 3"), labels(128)
        def slopes(half=None):
            net.zero_grad()
            with torch.autocast("cpu", half or BF16, enabled=bool(half)):
                logits = net(*self.x[:128].split(OBJ_LENGTHS, 1))
            (-(odds * logits.float().log_softmax(-1).gather(1, ids)).sum(1).mean()).backward()
            return [w.grad.clone() for w in net.parameters()]
        def off(found):
            return sum(map(far, found, right)) / len(right)
        right = slopes()
        theirs = off(slopes(BF16))
        for half, limit in (BF16, 1.1 * theirs), (FP16, .3 * theirs):
            learner = Learner(net, 128, half=half)
            learner(self.x[:128], ids, odds, 0.)
            found = {id(w): place.float() / learner.larger for w, place in learner.pairs(learner.dhalves, learner.dnumbers)}
            ours = off([found[id(w)] for w in net.parameters()])
            print(f"slopes in {half}: {ours:.4f} off, PyTorch's in bfloat16 {theirs:.4f}", flush=True)
            self.assertLess(ours, limit)

    def test_training(self):
        """A training with card=True gives the same as without, and either goes on with what the other has saved."""
        for name in "1 + 3, own keys", "1 + 3, 4 moves":
            start = self.network(name).state_dict()

            def batches(epoch):
                torch.manual_seed(epoch)
                for n in 32, 32, 20:
                    ids, odds, later = labels(n, NETWORKS[name].get("moves", 1))
                    yield ObservationBatch(self.x[torch.randperm(len(self.x))[:n]].split(OBJ_LENGTHS, 1), ids[:, 0], ids, odds, *[None] * 5, later=later)

            def train(card, before=None):
                net, out = EntityModel(width=128, **NETWORKS[name]), io.StringIO()
                net.load_state_dict(start)
                with contextlib.redirect_stdout(out):
                    Optimise(2 if before else 1, 32, batches, net, "cpu", checkpoint_prefix=f"{tmp}/{before}_{card}", average=.1, mirror=True, muon=True, lr=1e-2, log_every=3,
                             go_on=before and f"{tmp}/{before}_1.pt", rate=lambda seen: 1 / (1 + seen / 100), card=card)
                return re.search(r"Loss: (\S+) \| Acc: (\S+)", out.getvalue()).groups(), torch.load(f"{tmp}/{before}_{card}_{2 if before else 1}.pt", weights_only=True)

            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                plain, ours = train(False), train(True)
                further, ours_after_plain, plain_after_ours = train(False, "None_False"), train(True, "None_False"), train(False, "None_True")
            for (log, one), (other_log, other) in (plain, ours), (further, ours_after_plain), (further, plain_after_ours):
                print(f"{name}: loss and accuracy {log}, with card=True {other_log}", flush=True)
                self.assertEqual(log, other_log)
                for part in "model", "average":
                    self.assertLess(max(far(other[part][key], w) for key, w in one[part].items()), 2e-3)

    def test_refused(self):
        with self.assertRaises(ValueError):
            Look(EntityModel(width=128, blocks=(5,), decoder=1, action=True), 8)


class TestBuilds(unittest.TestCase):
    def test_for_the_card(self):
        """NVIDIA's compiler, which only PyTorch for graphics cards brings along, takes the kernels for an RTX 3060."""
        try:
            print(model.card.compiler()._name, flush=True)
        except (OSError, StopIteration):
            self.skipTest("this PyTorch is for processors only")
        source = (HERE.parent / "model" / "card.cu").read_text(encoding="utf-8")
        for half, turned in (BF16, None), (FP16, FP16), (BF16, FP16), (FULL, None):
            self.assertGreater(len(built(source, "--gpu-architecture=sm_86", *options_for(256, 279, half, turned))), 100_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
