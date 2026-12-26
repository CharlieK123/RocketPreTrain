"""Read-only check of the replay data, its IDM labels and the trained bots. About twenty minutes.

    python remote/audit_shards.py                     first 120 games of shard_00000
    python remote/audit_shards.py --shard 3 --games 200 --no-matches

Prints, for the data the replay bots were trained on: which events the shard files
hold, how evenly spaced in time the stored cars and ball are, how many boost pickups
the loader finds, which observation features take different values from live play, and
how the V2 and V4 labels behave. Then plays the retrained V4 and the exact Nexto bot
with less random action choice, to see how much of the gap is sampling noise. Writes
nothing.
"""
import argparse
import copy
import io
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bc_loader as L  # noqa: E402

CARS = (10, 36)
HELD, HELD_NAMES = [0, 1, 6, 7], ("throttle", "steer", "boost", "handbrake")
LATE = 5, 2  # average age in ticks of the cars and the ball in a replay row, from public replays


def find_data():
    for data in (Path("data"), Path("RocketPreTrain/data")):
        if (data / "gc/states/shard_00000.zst").is_file():
            return data / "gc"
    sys.exit("No replay shards found.")


def match_pad(car, times, reset, valid, i, gain, offsets):
    """bc_loader.pad_features' pickup search, over the given row offsets."""
    best, chosen = np.inf, None
    for j in (i + o for o in offsets):
        if not 0 < j < len(car) or abs(times[i] - times[j]) > .27 or reset[j] or not (valid[j - 1] and valid[j]):
            continue
        a, b = car[j - 1, :3], car[j, :3]
        v = b - a
        if np.linalg.norm(v) > max(450, 2600 * (times[j] - times[j - 1]) + 100):
            continue
        u = np.clip(((L.PAD_XY - a[:2]) @ v[:2]) / max(1, v[:2] @ v[:2]), 0, 1)
        dist = np.linalg.norm(L.PAD_XY - a[:2] - u[:, None] * v[:2], axis=1)
        score = dist / (L.RADIUS + 30) + abs(times[i] - times[j]) * 2
        score[(a[2] + u * v[2] > 170) | (dist > L.RADIUS + 30) | ((gain > 14) & ~L.IS_BIG)] = np.inf
        if score.min() < best:
            best, chosen = score.min(), int(score.argmin())
    return chosen


def physics(games):
    """Frozen car rows and boost pickups."""
    frozen, share, runs, dt = [], [], np.zeros(6, int), []
    found = dict(back=0, both=0, total=0)
    lost = np.zeros(2)
    for a in games:
        times = np.cumsum(a[:, 69], dtype=np.float64)
        reset = L.boundaries(a)
        dt.append(a[1:, 69])
        for o in CARS:
            c = a[:, o:o + 26]
            valid = L.usable(c)
            moving = valid[1:] & valid[:-1] & ~reset[1:] & (np.linalg.norm(c[1:, 3:6], axis=1) > 1000)
            same = (c[1:, :18] == c[:-1, :18]).all(1) & moving
            frozen.append(same[moving])
            share.append(same[moving].mean() if moving.any() else np.nan)
            edges = np.flatnonzero(np.diff(np.r_[0, same, 0]))
            runs += np.bincount(np.minimum(edges[1::2] - edges[::2], 5), minlength=6)
            gain = np.diff(c[:, 18], prepend=c[0, 18]) / 2.55
            for i in np.flatnonzero((gain > 1) & valid & ~reset & np.r_[False, valid[:-1]]):
                back = match_pad(c, times, reset, valid, i, gain[i], range(0, -5, -1))
                both = match_pad(c, times, reset, valid, i, gain[i], (*range(0, -5, -1), 1, 2, 3, 4))
                found["total"] += 1
                found["back"] += back is not None
                found["both"] += both is not None
                if both is not None:
                    lost += L.COOLDOWN[both], L.COOLDOWN[both] * (back is None)
    f, t = np.concatenate(frozen), np.concatenate(dt) * 120
    print("\n=== Frozen car physics (both cars, moving over 100 uu/s)")
    print(f"Rows whose car body is an exact repeat of the row before: {f.mean():.1%} of {len(f):,}")
    print(f"Per game and car, 5th / 50th / 95th percentile: {np.nanpercentile(share, 5):.1%} / {np.nanmedian(share):.1%} / {np.nanpercentile(share, 95):.1%}")
    print(f"Lengths of frozen runs, 1 / 2 / 3 / 4 / 5+ rows: {' / '.join(f'{r:,}' for r in runs[1:])}")
    print(f"Row spacing within half a tick of 8 ticks: {np.mean(abs(t - 8) < .5):.1%}; 5th / 95th percentile {np.percentile(t, 5):.1f} / {np.percentile(t, 95):.1f} ticks")
    n = max(found["total"], 1)
    print("\n=== Boost pickups")
    print(f"Boost gains seen: {found['total']:,}. Matched to a pad looking backward only (today's loader): {found['back'] / n:.1%}. Looking forward too: {found['both'] / n:.1%}")
    print(f"Recharge time the observation shows as ready because the pickup was missed: at least {lost[1] / max(lost[0], 1):.1%}")


def timing(games):
    """Speed units, and the time that really passes between stored positions."""
    print("\n=== Distance covered between neighbouring rows, against recorded speed")
    for who, offsets in (("Cars", CARS), ("Ball", (0,))):
        ticks, covered, expected = [], 0, 0
        for a in games:
            keep, dt = ~L.boundaries(a)[1:], a[1:, 69]
            for o in offsets:
                c = a[:, o:o + 6]
                speed = np.linalg.norm(c[:, 3:6], axis=1) / 10
                ok = keep & (dt > 0) & (dt < .2) & (speed[1:] > 300) & (abs(speed[1:] / np.maximum(speed[:-1], 1) - 1) < .05)
                dist, v = np.linalg.norm(c[1:, :3] - c[:-1, :3], axis=1)[ok], (speed[1:] + speed[:-1])[ok] / 2
                ticks.append(dist / v * 120)
                covered += dist.sum()
                expected += (v * dt[ok]).sum()
        t = np.concatenate(ticks)
        print(f"{who}: total distance / (speed x time) {covered / max(expected, 1):.3f} (should be 1). Ticks of travel per row, "
              f"5/25/50/75/95th percentile {' / '.join(f'{x:.1f}' for x in np.percentile(t, (5, 25, 50, 75, 95)))} (live play: 8 every time). n={len(t):,}")


def feature_names():
    car = ["boost", "wheels down", "has flip", "jumping", "flipping"]
    turn = ["spin fwd", "spin right", "spin up"]
    out = [f"self {x}" for x in ("pos x", "pos y", "pos z", "vel fwd", "vel right", "vel up", *turn, "nose x", "nose y", "nose z",
                                 "roof x", "roof y", "roof z", *car, *(f"goal {i}" for i in range(6)))]
    rel = ["rel fwd", "rel right", "rel up", "vel fwd", "vel right", "vel up", *turn]
    out += [f"opponent {x}" for x in (*rel, "nose fwd", "nose right", "nose up", "roof fwd", "roof right", "roof up", *car, "demolished", "respawn")]
    out += [f"ball {x}" for x in rel]
    out += ["clock", "overtime", "ball hit", "own score", "enemy score", "score difference", "kickoff"]
    return out + [f"pad {i} {x}" for i in range(34) for x in ("big", "recharge", "rel fwd", "rel right", "rel up")]


def drift(data, rows=100_000):
    """Which observation features take different values in the training rows and in live Nexto play."""
    from loader import _signature
    replay = sorted((data / "processed" / _signature() / "gc").glob("shard_*/*.obs.npy"))
    live = sorted(Path("data").glob("nexto_exact*/validation/part_*/obs.npy"))
    if not (replay and live):
        print(f"\nNo feature comparison: found {len(replay)} prepared replay blocks and {len(live)} live files.")
        return

    def sample(files):
        files = files[::max(1, len(files) // 20)]
        out = []
        for f in files:
            x = np.load(f, mmap_mode="r", allow_pickle=False)
            out.append(np.asarray(x[::max(1, len(x) * len(files) // rows)], np.float32))
        return np.concatenate(out)

    a, b = sample(replay), sample(live)
    print(f"\n=== Observation features, {len(a):,} replay training rows against {len(b):,} live Nexto rows")
    print("KS is the largest gap between the two cumulative distributions: 0 is the same, 1 is no overlap. Play style alone moves some.")
    ks = []
    for k in range(a.shape[1]):
        x, y = np.sort(a[:, k]), np.sort(b[:, k])
        at = np.concatenate((x, y))
        ks.append(abs(np.searchsorted(x, at, "right") / len(x) - np.searchsorted(y, at, "right") / len(y)).max())
    names, ks = feature_names(), np.array(ks)
    print(f"{'feature':24s}{'KS':>6s}   replay mean / std / share zero      live mean / std / share zero")
    for k in np.argsort(-ks)[:40]:
        x, y = a[:, k], b[:, k]
        print(f"{names[k]:24s}{ks[k]:6.2f}   {x.mean():8.3f} {x.std():8.3f} {np.mean(x == 0):8.1%}       {y.mean():8.3f} {y.std():8.3f} {np.mean(y == 0):8.1%}")
    still = [names[k] for k in range(a.shape[1]) if (a[:, k].std() < 1e-6) != (b[:, k].std() < 1e-6)]
    print("Constant in one source but not in the other:", ", ".join(still) or "none")


def load_labels(path):
    with zstd.ZstdDecompressor().stream_reader(io.BytesIO(path.read_bytes())) as r, np.load(io.BytesIO(r.read()), allow_pickle=False) as z:
        return {k: z[k] for k in ("top1", "conf", "valid", "topk_ids", "topk_probs")}


def onset_offsets(pressed, flag_rise, valid):
    """Rows between a label's jump press and the replay's own jump event (negative: label first)."""
    rise = pressed & ~np.r_[False, pressed[:-1]]
    out = []
    for f in np.flatnonzero(flag_rise):
        if f >= 4 and f + 4 < len(valid) and valid[f - 4:f + 4].all():
            near = np.flatnonzero(rise[f - 4:f + 4]) - 4
            out.append(int(near[np.argmin(abs(near + .5))]) if len(near) else 99)
    return out


def labels(name, y, games, starts, events, table):
    """How one label version behaves on the same games."""
    s = {k: [] for k in ("fresh", "ground", "mass", "conf", "ent", "coast", "steer_flip", "same", "changed", "hb")}
    jumps, dodges, boost = [], [], []
    group = np.unique(np.c_[table[:, [0, 1, 6, 7]], table[:, 5]], axis=0, return_inverse=True)[1].ravel()
    coast = (table[:, 0] == 0) & (table[:, 1] == 0) & (table[:, 5:] == 0).all(1)
    for a, start, e in zip(games, starts, events):
        sl = slice(start, start + len(a))
        hand = L.handbrakes(a, e) if len(e) else np.full((len(a), 2), -1)
        for k, o in enumerate(CARS):
            c = a[:, o:o + 26]
            live = y["valid"][sl] & L.usable(c)
            live[:-1] &= live[1:]
            live[-1] = False
            top = np.where(live, y["top1"][sl, k], 0).astype(int)
            p = y["topk_probs"][sl, k].astype(np.float32)
            ids = np.where(live[:, None], y["topk_ids"][sl, k], 0).astype(int)
            mass = p.sum(1)
            q = p / np.maximum(mass, 1e-6)[:, None]
            nxt = np.r_[(c[1:, :18] != c[:-1, :18]).any(1), False]
            u = table[top]
            pair = live[1:] & live[:-1]
            s["fresh"].append(nxt[live])
            s["ground"].append(((c[:, 2] < 25) & (c[:, 17] > .95))[live])
            s["mass"].append(mass[live])
            s["conf"].append(y["conf"][sl, k].astype(np.float32)[live])
            s["ent"].append(-(q * np.log(np.maximum(q, 1e-9))).sum(1)[live])
            s["coast"].append((q * coast[ids]).sum(1)[live])
            s["steer_flip"].append((u[1:, 1] * u[:-1, 1] < 0)[pair])
            s["same"].append((group[top[1:]] == group[top[:-1]])[pair])
            real = np.c_[c[1:, 22] != c[:-1, 22], hand[1:, k] != hand[:-1, k]]  # the replay's own boost and handbrake
            s["changed"].append(np.c_[u[1:][:, HELD] != u[:-1][:, HELD], real][pair])
            after = np.r_[hand[1:, k], -1]  # the row after shows what this row's action did
            known = live & (after >= 0)
            s["hb"].append(np.c_[after[known] > .5, u[known, 7] > .5])
            for col, out in ((19, jumps), (20, dodges)):
                n = np.round(c[:, col]).astype(int)
                rise = np.r_[False, (np.diff(n) > 0) & (n[1:] % 2 == 1)]
                out += onset_offsets(u[:, 5] > .5, rise, live)
            fuel = live & (c[:, 18] > 5)
            boost.append(np.c_[(np.r_[c[1:, 22], 0] > 0)[fuel], u[fuel, 6] > .5])
    v = {k: np.concatenate(x) for k, x in s.items()}
    print(f"\n=== {name} labels, {len(v['conf']):,} car rows")
    for part, m in (("all", slice(None)), ("body updated", v["fresh"]), ("body frozen", ~v["fresh"]), ("on the floor", v["ground"]), ("elsewhere", ~v["ground"])):
        print(f"{part:13s} best-action confidence {v['conf'][m].mean():.3f} | mass kept in the top 16 {v['mass'][m].mean():.3f} | spread {v['ent'][m].mean():.2f} nats | do-nothing share {v['coast'][m].mean():.3f}")
    print(f"Steering jumps from one side to the other between neighbouring rows: {v['steer_flip'].mean():.2%}; same ground-equivalent action as the row before: {v['same'].mean():.1%}")
    n = v["changed"].mean(0)
    print("Best label differs from the row before: " + ", ".join(f"{x} {r:.1%}" for x, r in zip(HELD_NAMES, n)) + f". In the replay itself: boost {n[4]:.1%}, handbrake {n[5]:.1%}")
    b = np.concatenate(boost)
    print(f"Boost label agrees with the replay's boost flag one row later, fuel in the tank: {np.mean(b[:, 0] == b[:, 1]):.1%} of {len(b):,}")
    h = v["hb"]
    if len(h):
        on = h[:, 0]
        print(f"Handbrake events in the shard: held in {on.mean():.1%} of {len(h):,} rows. The label also holds it in {h[on, 1].mean():.1%} of those, and in {h[~on, 1].mean():.1%} of the rest")
    for what, x in (("Jump", jumps), ("Dodge", dodges)):
        x = np.array(x)
        if len(x):
            print(f"{what} press in the label, rows relative to the replay's event (99 = none within 4): " + "  ".join(f"{k:+d}: {np.mean(x == k):.1%}" for k in (-3, -2, -1, 0, 1, 2, 99)) + f"  n={len(x):,}")


def kickoffs(name, y, games, starts, table):
    """What the labels say in the first rows of each kickoff, from the last stationary row."""
    out = [[] for _ in range(6)]
    for a, start in zip(games, starts):
        keep, pre = L.countdown_mask(a), a[:, 64] < .5
        for i in np.flatnonzero(keep & pre & ~np.r_[False, keep[:-1] & pre[:-1]]):
            for j in range(6):
                t = i + j
                if t < len(a) and pre[t] and y["valid"][start + t]:
                    for k in range(2):
                        p = y["topk_probs"][start + t, k].astype(np.float32)
                        u = table[y["topk_ids"][start + t, k].astype(int)]
                        p = p / max(p.sum(), 1e-6)
                        out[j].append((p @ (u[:, 0] > 0), p @ (u[:, 6] > .5), p @ ((u[:, 0] == 0) & (u[:, 6] < .5)), p @ (u[:, 5] > .5)))
    print(f"{name} labels in the first rows of a kickoff, from the last stationary row: forward / boost / neither throttle nor boost / jump")
    for j, x in enumerate(out):
        if x:
            print(f"  row {j}: " + " / ".join(f"{v:.0%}" for v in np.mean(x, 0)) + f"   n={len(x):,}")


def drive_groups(table):
    """Bins that drive the same on the ground: equal throttle, steer, boost and handbrake, no jump. Boosting is full throttle in the game."""
    throttle = np.where(table[:, 6] > .5, 1, table[:, 0])
    key = np.c_[throttle, table[:, [1, 6, 7]], np.where(table[:, 5] > .5, np.arange(1, len(table) + 1), 0)]
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def dodges(name, y, games, starts, table):
    """Direction of the speed kick over the two rows after a dodge starts, against the label's stick direction."""
    hit = []
    for a, start in zip(games, starts):
        for k, o in enumerate(CARS):
            c, valid = a[:, o:o + 26], y["valid"][start:start + len(a)]
            n = np.round(c[:, 20]).astype(int)
            for d in np.flatnonzero(np.r_[False, (np.diff(n) > 0) & (n[1:] % 2 == 1)]):
                near = c[max(d - 3, 0):d + 4]
                if len(near) < 7 or not valid[d - 1] or (near[:, 24] > 0).any() or np.linalg.norm(np.diff(near[:, :3], axis=0), axis=1).max() > 500 or abs(c[d - 1, 11]) > .7:
                    continue
                dv, f = (c[d + 2, 3:5] - c[d - 1, 3:5]) / 10, c[d - 1, 9:11] / np.linalg.norm(c[d - 1, 9:11])
                kick = np.array([dv @ f, dv @ np.array([-f[1], f[0]])])
                if np.linalg.norm(kick) < 250:
                    continue
                u = table[y["top1"][start + d - 1, k]]
                stick = np.array([-u[2], u[3] + u[4]])
                size = np.linalg.norm(stick)
                hit.append((u[5] > .5, size > .1, size > .1 and kick @ stick / size / np.linalg.norm(kick) > .7))
    if hit:
        h = np.array(hit, bool)
        print(f"{name} dodges, {len(h):,}: label presses jump {h[:, 0].mean():.1%}, gives a direction {h[:, 1].mean():.1%}, "
              f"within 45 degrees of the car's real kick {h[h[:, 1], 2].mean():.1%} (recorded human stick directions score 90% on this test)")


def picks(name, y, games, starts, table):
    """On the floor: share of rows where adding up look-alike bins changes the chosen drive input."""
    g, rows = drive_groups(table), []
    for a, start in zip(games, starts):
        for k, o in enumerate(CARS):
            c, sl = a[:, o:o + 26], slice(start, start + len(a))
            floor = (c[:, 2] < 25) & (c[:, 17] > .95) & (c[:, 24] == 0)
            m = np.flatnonzero(y["valid"][sl] & floor & np.r_[floor[1:], False])
            ids, p = y["topk_ids"][sl, k][m].astype(int), y["topk_probs"][sl, k][m].astype(np.float32)
            total = np.zeros((len(m), g.max() + 1), np.float32)
            np.add.at(total, (np.arange(len(m))[:, None], g[ids]), p)
            first, best = g[ids[:, 0]], total.argmax(1)
            boost = np.array([table[g == j, 6].max() > .5 for j in range(g.max() + 1)])
            coast = np.array([(table[g == j][:, [0, 1, 5, 6, 7]] == 0).all() for j in range(g.max() + 1)])
            rows.append(np.c_[first != best, boost[first], boost[best], coast[first], coast[best]])
    r = np.concatenate(rows).mean(0)
    print(f"{name} floor rows: adding up look-alike bins changes the drive input on {r[0]:.1%}. Boost picked {r[1]:.1%} -> {r[2]:.1%}, do-nothing {r[3]:.1%} -> {r[4]:.1%}")


def holding(bot, keep=.1):
    """Replace bot.act: keep the last input while the policy still gives it at least `keep`, else sample a new one."""
    import torch
    from nexto_bc import DIMS
    table = bot.table
    ground, air = drive_groups(table), np.unique(table[:, 2:7], axis=0, return_inverse=True)[1].ravel()
    last = [None]

    @torch.inference_mode()
    def act(obs):
        x = torch.from_numpy(obs).to(bot.device)
        p = bot.model(*x.split(DIMS, -1)).float().softmax(-1)
        new = torch.multinomial(p, 1).squeeze(-1).cpu().numpy()
        if last[0] is not None:
            q, down, kickoff = p.cpu().numpy(), obs[:, 16] > .5, obs[:, 63] > .5
            same = np.where(down[:, None], ground[None] == ground[last[0]][:, None], air[None] == air[last[0]][:, None])
            new = np.where(((q * same).sum(1) >= keep) & ~kickoff, last[0], new)
        last[0] = new
        return table[new]

    bot.act = act
    return bot


def seen_late(state, car_ticks, ball_ticks):
    """The same moment as a replay row shows it: cars and ball where they were a few ticks earlier."""
    from rlgym.rocket_league.api import PhysicsObject

    def back(p, seconds, turn):
        q = PhysicsObject()
        q.linear_velocity, q.angular_velocity = p.linear_velocity, p.angular_velocity
        q.position = p.position - p.linear_velocity * seconds
        if turn:
            q.position[2] = max(q.position[2], 17)
            w = -p.angular_velocity * seconds
            angle = np.linalg.norm(w)
            x, y, z = w / max(angle, 1e-9)
            k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            q.rotation_mtx = (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k) @ p.rotation_mtx
        return q

    late = copy.copy(state)
    late.ball = back(state.ball, ball_ticks / 120, False)
    late.cars = {}
    for agent, car in state.cars.items():
        late.cars[agent] = car = copy.copy(car)
        car.physics = back(car.physics, car_ticks / 120, True)
    return late


def late_match(base, made):
    """A Match that also keeps what each player would see if live play were as late as the replays."""
    class LateMatch(base):
        def __init__(self):
            super().__init__()
            made.append(self)

        def observation(self):
            obs, now = super().observation(), self.state
            self.state = seen_late(now, *LATE)
            try:
                self.late = super().observation()
            finally:
                self.state = now
            return obs

    return LateMatch


def matches(folder, games):
    """The retrained V4 against exact Nexto BC, with both choosing actions less randomly."""
    import compare_bots
    import torch
    from compare_bots import Bot, play, report

    root = Path.cwd()
    paths = {"new V4": folder / "checkpoint_v4_orientfix_1.pt", "Nexto BC": root / "checkpoints/nexto_exact/epoch_001.pt"}
    missing = [n for n, p in paths.items() if not p.is_file()]
    if missing:
        print(f"\nNo matches: could not find the checkpoint of {' and '.join(missing)}.")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    normal, made = compare_bots.Match, []

    def bot(name, heat):
        b = Bot(paths[name], device, greedy=heat == 0)
        if heat == "hold":
            holding(b)
        elif heat == "late":
            see = b.act  # always the second bot in a pair, so it drives car 1 - g % 2 in game g
            b.act = lambda obs: see(np.stack([m.late[1 - g % 2] for g, m in enumerate(made)]))
        elif heat not in (0, 1):
            net = b.model
            b.model = lambda *x: net(*x) / heat
        act, b.changed, b.last = b.act, [], None

        def watched(obs):
            u = act(obs)
            if b.last is not None:
                b.changed.append((u[:, HELD] != b.last[:, HELD]).mean(0))
            b.last = u
            return u

        b.act = watched
        return b

    print("\n=== Matches, epoch 1 of both. Heat 1 samples as trained, 0 always takes the most likely action,")
    print("hold samples but keeps the last input while the bot still gives it at least 10%,")
    print(f"late samples but sees cars {LATE[0]} ticks and the ball {LATE[1]} ticks late, as its training replays did")
    for (a, ta), (b, tb) in ((("Nexto BC", 0), ("new V4", 0)), (("Nexto BC", .5), ("new V4", .5)),
                             (("new V4", 1), ("new V4", 0)), (("new V4", 1), ("new V4", "hold")),
                             (("Nexto BC", 1), ("new V4", "hold")), (("new V4", 1), ("new V4", "late")),
                             (("Nexto BC", 1), ("new V4", "late")), (("Nexto BC", 1), ("Nexto BC", 0))):
        made = []
        compare_bots.Match = late_match(normal, made) if tb == "late" else normal
        pair, names = (bot(a, ta), bot(b, tb)), [f"{a} {ta}", f"{b} {tb}"]
        goals, stats = play(*pair, games)
        report(names, goals, stats)
        for n, x in zip(names, pair):
            print(f"  {n} changes its input from one decision to the next: " + ", ".join(f"{h} {r:.0%}" for h, r in zip(HELD_NAMES, np.mean(x.changed, 0))), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--games", type=int, default=120)
    ap.add_argument("--matches", type=int, default=32, help="games per pairing")
    ap.add_argument("--no-matches", action="store_true")
    args = ap.parse_args()
    shard, gc = args.shard, find_data()
    states = gc / f"states/shard_{shard:05d}.zst"
    meta = json.loads(states.with_suffix(".json").read_text(encoding="utf-8"))
    replays = meta["replays"][:args.games]
    print(f"shard_{shard:05d}: {len(meta['replays'])} games, {meta['shape'][0]:,} rows. Checking the first {len(replays)} games.")
    print("Fields per game:", ", ".join(replays[0]))
    events = L.load_events(states.with_suffix(".events.bin"), meta)
    ev = [events[r["ev_start"]:r["ev_start"] + r["ev_length"]] if events is not None else np.empty((0, 3)) for r in replays]
    if events is not None:
        everything = np.concatenate(ev)
        print("\n=== Events stored with the shard, per game")
        for code, label in meta["events"]["types"].items():
            x = everything[everything[:, 1] == int(code)]
            values = np.unique(x[:, 2])
            print(f"{code:>3} {label:16s} {len(x) / len(replays):7.1f}   values {', '.join(f'{v:g}' for v in values[:8])}{' ...' if len(values) > 8 else ''}")
    games = []
    with states.open("rb") as src, zstd.ZstdDecompressor().stream_reader(src) as reader:
        for r in replays:
            assert reader.tell() == r["start"] * 140
            raw = np.frombuffer(reader.read(r["length"] * 140), "<f2").reshape(-1, 70).astype(np.float32)
            games.append(L.fix_orientation(raw))
    failed = []

    def run(check, *args):
        # One broken check must not cost the others.
        try:
            check(*args)
        except Exception:
            traceback.print_exc()
            failed.append(check.__name__)
        sys.stdout.flush()

    run(timing, games)
    run(physics, games)
    run(drift, gc.parent)
    table = L.load_action_table()
    for name, folder in (("V2", "labels"), ("V4", "labels_v4")):
        path = gc / folder / f"shard_{shard:05d}.idm.npz.zst"
        if path.is_file():
            y, starts = load_labels(path), [r["start"] for r in replays]
            run(labels, name, y, games, starts, ev, table)
            run(kickoffs, name, y, games, starts, table)
            run(dodges, name, y, games, starts, table)
            run(picks, name, y, games, starts, table)
    if not args.no_matches:
        run(matches, gc.parent.parent, args.matches)
    if failed:
        sys.exit(f"These checks failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
