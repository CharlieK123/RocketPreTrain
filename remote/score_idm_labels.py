"""Score the V2 and V4 IDM labels against what the cars really did. Read-only, no GPU, about three minutes.

    python remote/score_idm_labels.py                 first 200 games of shard_00000

The shards hold no throttle, steering or air stick, so the answers are calculated from the
motion between stored car bodies, with the game's own constants:

    air stick     solved from the change of spin (torque and drag of each axis)
    steering      solved from the turn rate before and after, on the flat floor
    throttle      from the change of forward speed: braking, coasting and driving are far apart
    jump, dodge   counted by the shard, placed on the row whose next body first shows the push
    boost         the shard's flag, handbrake its events

On 34 public top-rank games with recorded inputs these answers were right for 98% of steering
sides, 95% of throttle, 95% of jump rows and 86% of dodge rows, and the solved air yaw
agreed with the recorded stick 94% of the time (opposite 0.7%).

The player who saved a replay has flags and events 7 to 17 ticks before their car moves, so
everything is printed for that player ("early") and for the other one ("in step").
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_loader as L  # noqa: E402
import timing_repair as R  # noqa: E402

CARS = (10, 36)
UNIT = 2 * np.pi / 65536 * 1000
TORQUE, DRAG = np.array([130, 95, 400]) * UNIT, np.array([30, 20, 50]) * UNIT  # pitch, yaw, roll
SPEEDS = np.array([0, 500, 1000, 1500, 1750, 2500])
CURVATURE = np.array([.0069, .00398, .00235, .001375, .0011, .00088])  # of a full-lock turn
# Turn rate after a step = a x before + (b + c x (ticks - 10) / 10) x full-lock rate x steering,
# by speed, fitted on 30 public games.
TURN_SPEEDS = np.array([300, 600, 900, 1200, 1450, 1700, 2000, 2310])
TURN = np.array([[.405, .668, .263], [.391, .661, .067], [.375, .661, .083], [.380, .658, .075],
                 [.378, .662, .040], [.368, .668, .093], [.386, .609, .096]])
PUSH = 150  # uu/s that gravity and boost do not explain


def spin(car):
    """Turn rates about the car's own axes. Positive is what a positive input adds: nose up, right, roll right."""
    w = car[:, 6:9] / 1000
    return np.stack([-(w * car[:, 12:15]).sum(1), (w * car[:, 15:18]).sum(1), -(w * car[:, 9:12]).sum(1)], 1)


def solve_air(before, after, seconds):
    """The constant pitch, yaw and roll input that turns one spin into the other. Above 1 the model does not fit."""
    keep = np.exp(-DRAG[2] * seconds)
    out = np.empty((len(seconds), 3))
    out[:, 2] = (after[:, 2] - before[:, 2] * keep) / (TORQUE[2] / DRAG[2] * (1 - keep))
    for a in (0, 1):  # the drag on pitch and yaw fades as the stick is pushed, so search
        low, high = np.full(len(seconds), -1.6), np.full(len(seconds), 1.6)
        for _ in range(24):
            u = (low + high) / 2
            k = DRAG[a] * np.maximum(1 - abs(u), 0) + 1e-9
            more = before[:, a] * np.exp(-k * seconds) + TORQUE[a] * u * (1 - np.exp(-k * seconds)) / k < after[:, a]
            low, high = np.where(more, u, low), np.where(more, high, u)
        out[:, a] = (low + high) / 2
    return out


def answers(car, dt, lead=0.):
    """What one player did, from the shard's rows alone.

    car [n,26] in true orientation, dt [n] seconds, lead the ticks their flags run ahead of
    the car. Entry t is about the time from the body shown at row t to the next new body.
    """
    c, n = np.asarray(car, np.float64), len(car)
    now = np.cumsum(dt) * 120
    moves = np.r_[(c[1:, :18] != c[:-1, :18]).any(1), False]
    new = np.r_[0, np.flatnonzero(moves) + 1]
    a, b = c[new[:-1]], c[new[1:]]
    va, vb = a[:, 3:6] / 10, b[:, 3:6] / 10
    speed = (np.linalg.norm(va, axis=1) + np.linalg.norm(vb, axis=1)) / 2
    half = np.arccos(np.clip((va * vb).sum(1) / np.maximum(np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1), 1), -1, 1)) / 2
    arc = np.linalg.norm(b[:, :3] - a[:, :3], axis=1) * np.where(half > 1e-3, half / np.sin(np.maximum(half, 1e-3)), 1)
    gap = now[new[1:]] - now[new[:-1]]
    ticks = arc / np.maximum(speed, 1) * 120
    timed = (speed > 300) & (half < .4) & (abs(ticks - gap) < 14)
    ticks = np.where(timed, ticks, np.clip(gap, 8, 24))
    alive = (a[:, 24] == 0) & (b[:, 24] == 0) & (ticks > 4) & (ticks < 30) & (gap < 40) & (arc < 1500)
    s = ticks / 120

    pushed = vb - va + np.array([0, 0, 650]) * s[:, None]
    nose = (a[:, 9:12] + b[:, 9:12]) / 2
    nose /= np.maximum(np.linalg.norm(nose, axis=1, keepdims=True), 1e-9)
    ahead = (pushed * nose).sum(1)
    aside = np.linalg.norm(pushed - nose * ahead[:, None], axis=1)
    flipping = (np.round(a[:, 20]) % 2 == 1) | (np.round(b[:, 20]) % 2 == 1)
    top_spin = np.maximum(np.linalg.norm(a[:, 6:9], axis=1), np.linalg.norm(b[:, 6:9], axis=1)) / 1000
    before, after = spin(a), spin(b)
    stick = solve_air(before, after, s)
    air = (alive & timed & ~flipping & (a[:, 2] > 30) & (b[:, 2] > 40) & (aside < 25 + 1.5 * ticks) & (ahead > -40)
           & (ahead < 1100 * s + 40) & (top_spin < 5.4) & (abs(stick).max(1) < 1.15))

    flat = [(abs(x[:, 2] - 17) < 3) & (x[:, 17] > .99) for x in (a, b)]
    fa, fb = (va * a[:, 9:12]).sum(1), (vb * b[:, 9:12]).sum(1)
    way, v = np.sign(fa + fb), abs(fa + fb) / 2
    lock = np.interp(v, SPEEDS, CURVATURE) * v
    k = TURN[np.clip(np.searchsorted(TURN_SPEEDS, v, side="right") - 1, 0, len(TURN) - 1)]
    steer = way * (after[:, 1] - k[:, 0] * before[:, 1]) / ((k[:, 1] + k[:, 2] * (np.clip(ticks, 7, 16) - 10) / 10) * lock + 1e-6)
    floor = alive & timed & flat[0] & flat[1] & (v > 300) & (ticks > 6.5) & (ticks < 18)
    gain = way * (fb - fa) / s
    throttle = np.where(gain < -1450, -1, np.where(gain < -260, 0, 1)) * way

    up = (pushed * a[:, 15:18]).sum(1)
    along = np.clip((pushed * a[:, 9:12]).sum(1), 0, 1100 * s)
    kick = np.linalg.norm(pushed - a[:, 9:12] * along[:, None], axis=1)

    j = np.clip(np.searchsorted(new, np.arange(n), side="right") - 1, 0, len(new) - 2)
    known = np.arange(n) < new[-1]
    following = np.minimum(np.arange(n) + np.where(moves, 1, 2), n - 1)
    flag = np.round(c[:, 22]) % 2 == 1
    boost = flag[np.clip(np.searchsorted(now, now[following] - lead - 3, side="right") - 1, 0, n - 1)]
    out = dict(moves=moves, alive=alive[j] & known, air=air[j] & known, stick=np.clip(stick[j], -1, 1),
               floor=floor[j] & known, steer=np.clip(steer[j], -1, 1), throttle=throttle[j], boost=boost)
    out["throttle_known"] = out["floor"] & ~boost & (abs(out["steer"]) < .8)
    steps = np.flatnonzero(moves)
    for name, column, size in (("jump", 19, up), ("dodge", 20, kick), ("double", 21, up)):
        count = np.round(c[:, column]).astype(int)
        shown = np.flatnonzero((np.diff(count) > 0) & ((count[1:] % 2 == 1) | (np.diff(count) >= 2))) + 1
        out[name], out[name + "_flag"] = push_rows(now, steps, size[j], shown, lead), shown - 1
    return out


def push_rows(now, steps, size, shown, lead):
    """For each counter change first seen at row `shown`: the row whose next body first shows the push.

    now [n] ticks, steps the rows followed by a new body, size [n] the push from each row's
    body to the next. Looks one row before and two after the time the counter and lead give.
    """
    out = np.empty(len(shown), int)
    for i, row in enumerate(shown):
        at = np.searchsorted(now, now[row] + lead - 1.5) - 1
        near = steps[np.searchsorted(steps, at - 1):np.searchsorted(steps, at + 2, side="right")]
        hit = near[size[near] > PUSH]
        out[i] = hit[0] if len(hit) else steps[min(np.searchsorted(steps, at), len(steps) - 1)]
    return out


def share(x):
    x = np.asarray(x, float)
    return f"{x.mean():6.1%} of {len(x):>7,}" if len(x) else "     - of       0"


def offsets(pressed, rows, ok):
    """Rows from each answer to the nearest start of a press in the label, 9 when none is within 3."""
    starts = np.flatnonzero(pressed & ~np.r_[False, pressed[:-1]])
    rows = rows[(rows > 4) & (rows < len(ok) - 5)]
    rows = rows[ok[rows - 4] & ok[rows + 4]]
    return [min((x - r for x in starts[abs(starts - r) <= 3]), key=abs, default=9) for r in rows]


def ahead(wheel, turns):
    """Rows by which a wheel runs ahead of the car's turning (best match, to a fraction of a row), and
    the share of it that the turn rate at the same row already gives away.

    wheel [n], turns [n,5] the car's turn rate 0 to 4 rows later."""
    r = np.array([np.corrcoef(wheel, turn)[0, 1] for turn in turns.T])
    k = min(max(int(r.argmax()), 1), len(r) - 2)
    a, b, c = r[k - 1:k + 2]
    return k + (a - c) / (2 * (a - 2 * b + c)), r[0] ** 2


def report(games, events, starts, labels):
    """games: rows [n,70] per game in true orientation. events: per game. starts: first row of each game in the label files. labels: {name: load_labels(...)}."""
    table = L.load_action_table()
    clock = getattr(R, "row_clock", lambda rows: rows[:, 69])
    found = {name: {} for name in labels}
    wheels = {name: {} for name in labels}
    leads = []
    for a, e, start in zip(games, events, starts):
        dt = np.asarray(clock(a), np.float64)
        hand = L.handbrakes(a, e) if len(e) else np.full((len(a), 2), -1)
        for k, o in enumerate(CARS):
            car = a[:, o:o + 26].astype(np.float64)
            if not (car[1:, :18] != car[:-1, :18]).any():  # this player never moved
                continue
            lead = R.input_lead(car, dt, R.body_ages(car, dt, R.frame_ticks(dt)))
            leads.append(lead)
            truth = answers(car, dt, lead)
            now = np.cumsum(dt) * 120
            # These read times match the recorded button on 99% of floor rows of public games.
            turn = spin(car)[:, 1]
            slide = hand[np.minimum(np.searchsorted(now, now + (5 - lead if lead else 13)), len(a) - 1), k]
            for name, y in labels.items():
                sl = slice(start, start + len(a))
                ok = y["valid"][sl] & truth["alive"]
                u = table[np.where(ok, y["top1"][sl, k], 0).astype(int)]
                store = found[name].setdefault("early" if lead > 0 else "in step", {})

                def add(what, values):
                    store.setdefault(what, []).append(np.asarray(values, float))

                f = ok & truth["floor"] & (u[:, 5] < .5)
                m = f & (abs(truth["steer"]) > .5)
                add("floor steering, right side", np.sign(u[m, 1]) == np.sign(truth["steer"][m]))
                add("floor steering, wrong side", np.sign(u[m, 1]) == -np.sign(truth["steer"][m]))
                t = np.flatnonzero(f)
                t = t[t + 4 < len(f)]
                t = t[f[t[:, None] + np.arange(1, 5)].all(1)]
                wheels[name].setdefault("early" if lead > 0 else "in step", []).append(
                    np.c_[u[t, 1], truth["steer"][t], turn[t[:, None] + np.arange(5)]])
                m = f & (abs(truth["steer"]) < .15)
                add("floor steering, centred when it is", abs(u[m, 1]) < .35)
                m = ok & truth["throttle_known"] & (u[:, 5] < .5)
                add("throttle right (no boost)", np.sign(u[m, 0]) == truth["throttle"][m])
                for axis, what in enumerate(("pitch", "yaw", "roll")):
                    s = truth["stick"][:, axis]
                    m = ok & truth["air"] & (abs(s) > .5)
                    add(f"air {what}, right way", np.sign(u[m, 2 + axis]) == np.sign(s[m]))
                    add(f"air {what}, opposite", np.sign(u[m, 2 + axis]) == -np.sign(s[m]))
                m = ok & (car[:, 18] > 5)
                add("boost right, fuel in the tank", (u[m, 6] > .5) == truth["boost"][m])
                m = ok & truth["floor"] & (slide >= 0)
                add("handbrake found, on the floor", u[m & (slide > .5), 7] > .5)
                add("handbrake presses that are false", slide[m & (u[:, 7] > .5)] < .5)
                for what in ("jump", "dodge"):
                    add(f"{what} press against the car", offsets(u[:, 5] > .5, truth[what], ok))
                    add(f"{what} press against the counter", offsets(u[:, 5] > .5, truth[what + "_flag"], ok))
                d = truth["dodge"]
                d = d[(d > 4) & (d < len(ok) - 5)]
                d = d[ok[d - 1] & ok[d]]
                add("dodge pressed, with a release before", (u[d, 5] > .5) & (u[d - 1, 5] < .5))
    leads = np.array(leads)
    print(f"\n=== V2 and V4 labels against the cars' own motion, {len(games)} games")
    early = leads > 0
    print(f"Players whose inputs run early: {early.sum()} of {len(leads)}" + (f", by {np.median(leads[early]):.0f} ticks (5th to 95th percentile {np.percentile(leads[early], 5):.0f} to {np.percentile(leads[early], 95):.0f})" if early.any() else ""))
    for name, kinds in found.items():
        print(f"\n{name} labels" + "".join(f"{kind:>24s}" for kind in kinds))
        merged = {kind: {w: np.concatenate(v) for w, v in s.items()} for kind, s in kinds.items()}
        for what in dict.fromkeys(w for s in merged.values() for w in s if "against" not in w):
            print(f"  {what:38s}" + "    ".join(share(s[what]) for s in merged.values()))
        for kind, w in wheels[name].items():
            w = np.concatenate(w)
            if len(w) > 1000:
                (label, tied), (car_does, true_tied) = ahead(w[:, 0], w[:, 2:]), ahead(w[:, 1], w[:, 2:])
                print(f"  {kind:8s} the wheel runs {8 * (label - car_does):+.1f} ticks ahead of the car, and the car's own turning gives away {tied:.0%} of it (true wheel {true_tied:.0%}), {len(w):,} rows")
        print("  Rows from the true press to the label's press (negative: label first; none: no press within 3 rows)")
        for kind, s in merged.items():
            for what in ("jump press against the car", "jump press against the counter", "dodge press against the car", "dodge press against the counter"):
                x = s[what]
                if len(x):
                    print(f"  {kind:8s} {what:32s}" + "  ".join(f"{d:+d}: {np.mean(x == d):5.1%}" for d in range(-3, 4)) + f"  none: {np.mean(x == 9):5.1%}  n={len(x):,}")
    return found


def idm_checkpoints():
    """IDM weights beside this project, so that a later step could run them on games with recorded inputs."""
    root = Path(__file__).resolve().parents[1]
    files = [f for d in (root, *root.parent.glob("RocketIDM*"), *root.parent.glob("RocketBC*")) if d.is_dir()
             for f in d.rglob("*.pt") if "idm" in str(f.relative_to(root.parent)).lower()]
    print("\nIDM weights found beside the project: " + (", ".join(f"{f.relative_to(root.parent).as_posix()} ({f.stat().st_size / 1e6:.0f} MB)" for f in sorted(set(files))[:30]) or "none"))


def main():
    from audit_shards import find_data, load_labels

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--games", type=int, default=200)
    args = ap.parse_args()
    gc = find_data()
    states = gc / f"states/shard_{args.shard:05d}.zst"
    meta = json.loads(states.with_suffix(".json").read_text(encoding="utf-8"))
    replays = meta["replays"][:args.games]
    events = L.load_events(states.with_suffix(".events.bin"), meta)
    ev = [events[r["ev_start"]:r["ev_start"] + r["ev_length"]] if events is not None else np.empty((0, 3)) for r in replays]
    games = []
    with states.open("rb") as src, zstd.ZstdDecompressor().stream_reader(src) as reader:
        for r in replays:
            assert reader.tell() == r["start"] * 140
            games.append(L.fix_orientation(np.frombuffer(reader.read(r["length"] * 140), "<f2").reshape(-1, 70).astype(np.float32)))
    labels = {}
    for name, folder in (("V2", "labels"), ("V4", "labels_v4")):
        path = gc / folder / f"shard_{args.shard:05d}.idm.npz.zst"
        if path.is_file():
            labels[name] = load_labels(path)
        else:
            print(f"No {name} labels at {path}")
    report(games, ev, [r["start"] for r in replays], labels)
    idm_checkpoints()


if __name__ == "__main__":
    main()
