"""Do the cars and the ball in a set of rows belong to the same moment?

At a touch in the open, the ball's own flight before and after gives the time and place of
the contact. The car's movement gives the time its hitbox got there. The difference is how
far the car runs behind (positive) or ahead of (negative) the ball.
Rows [T, 70] in shard units with the true orientation.
"""
import numpy as np

CARS = (10, 36)
HALF_SIZE = np.array([120.507, 86.6994, 38.6591]) / 2  # Octane hitbox
CENTRE = np.array([13.8757, 0, 20.755])
BALL_RADIUS = 91.25
GRAVITY = np.array([0, 0, -650.])


def turned(axes, spin, s):
    """Car axes [n,3,3] (forward, right, up as rows) after s seconds at spin [n,3] rad/s."""
    rate = np.linalg.norm(spin, axis=1)
    k = spin / np.maximum(rate, 1e-9)[:, None]
    cross = np.zeros((len(k), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    cross -= cross.transpose(0, 2, 1)
    angle = (rate * s)[:, None, None]
    turn = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    return np.einsum("nij,nkj->nki", turn, axes)


def gap(points, car, axes):
    """Distance from points [n,m,3] to the hitbox of cars at [n,3]."""
    local = np.einsum("nij,nmj->nmi", axes, points - car[:, None]) - CENTRE
    return np.linalg.norm(np.maximum(np.abs(local) - HALF_SIZE, 0), axis=-1)


def flight(row, s, sign):
    """Ball positions s seconds after (sign 1) or before (sign -1) a row."""
    return row[:, None, :3] + sign * row[:, None, 3:6] / 10 * s[..., None] + GRAVITY / 2 * s[..., None] ** 2


def touch_clock(rows, spacing):
    """Ticks between the car's clock and the ball's at each clean touch. spacing [T] is seconds to the next row."""
    ball, h = rows[:, :9].astype(np.float64), spacing[:-1].astype(np.float64)
    kick = np.linalg.norm((ball[1:, 3:6] - ball[:-1, 3:6]) / 10 - GRAVITY * h[:, None], axis=1)
    clear = (ball[:, 2] > 150) & (ball[:, 2] < 1800) & (np.abs(ball[:, 0]) < 3850) & (np.abs(ball[:, 1]) < 4850)
    i = np.flatnonzero((kick > 500) & (h > .02) & (h < .15) & clear[1:] & clear[:-1])
    i = i[i >= 1]
    if not len(i):
        return np.empty(0)
    n = np.arange(len(i))
    share = h[i][:, None] * np.linspace(0, 1, 101)
    before, after = flight(ball[i], share, 1), flight(ball[i + 1], h[i][:, None] - share, -1)
    miss = np.linalg.norm(before - after, axis=-1)
    j = miss.argmin(1)
    contact, when = before[n, j], share[n, j]

    times = np.arange(-20, 28.01, .25) / 120
    best, found = np.full(len(i), .2), np.full(len(i), np.nan)
    for o in CARS:
        car = rows[i, o:o + 26].astype(np.float64)
        speed, axes = car[:, 3:6] / 10, car[:, 9:18].reshape(-1, 3, 3)
        push = np.clip((speed - rows[i - 1, o + 3:o + 6] / 10) * 15, -1600, 1600)
        push[car[:, 2] > 60] = GRAVITY
        d = np.stack([gap(contact[:, None], car[:, :3] + speed * t + push * t * t / 2,
                          turned(axes, car[:, 6:9] / 1000, t))[:, 0] for t in times], 1) - BALL_RADIUS
        meets = (d[:, :-1] > 0) & (d[:, 1:] <= 0)
        closing = d[:, :-1] - d[:, 1:]
        at = times[:-1] + d[:, :-1] / np.maximum(closing, 1e-6) * .25 / 120
        off = np.where(meets & (closing * 480 > 700), np.abs(at - when[:, None]), 9)
        q = off.argmin(1)
        nearer = (off[n, q] < best) & (miss[n, j] < 6)
        best[nearer], found[nearer] = off[n, q][nearer], ((at[n, q] - when) * 120)[nearer]
    return found[np.isfinite(found)]


def spin_error(rows):
    """Angle in degrees between how an airborne car turned from one row to the next and its stored spin."""
    out = []
    for o in CARS:
        car = rows[:, o:o + 26].astype(np.float64)
        axes, spin = car[:, 9:18].reshape(-1, 3, 3), car[:, 6:9] / 1000
        i = np.flatnonzero((car[1:, 2] > 150) & (car[:-1, 2] > 150) & (car[1:, :3] != car[:-1, :3]).any(1)
                           & (np.linalg.norm(spin[:-1], axis=1) > 1.5) & (np.linalg.norm(np.diff(spin, axis=0), axis=1) < .8))
        turn = np.einsum("nki,nkj->nij", axes[i + 1], axes[i])
        turn = np.stack((turn[:, 2, 1] - turn[:, 1, 2], turn[:, 0, 2] - turn[:, 2, 0], turn[:, 1, 0] - turn[:, 0, 1]), 1)
        mean = spin[i] + spin[i + 1]
        cos = (turn * mean).sum(1) / np.maximum(np.linalg.norm(turn, axis=1) * np.linalg.norm(mean, axis=1), 1e-9)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.concatenate(out)


def report(stored, repaired, meta, replays=100):
    """Print both checks for the first replays of a shard, whose rows hold cars with pitch and roll negated."""
    from bc_loader import fix_orientation

    spans = [slice(r["start"], r["start"] + r["length"]) for r in meta["replays"][:replays] if r["length"] > 2]
    for name, x in (("stored", stored), ("repaired", repaired)):
        lag = []
        for s in spans:
            a = fix_orientation(x[s].astype(np.float32))
            lag.append(touch_clock(a, np.append(a[1:, 69], 1) if name == "stored" else np.full(len(a), 8 / 120)))
        lag = np.concatenate(lag)
        if len(lag):
            print(f"  Cars behind the ball at {len(lag)} clean touches, {name:8s}: median {np.median(lag):+.1f} ticks, "
                  f"{np.mean(np.abs(lag) > 4):.0%} more than 4 ticks apart (live play -0.5, 0%)")
    e = np.concatenate([spin_error(fix_orientation(stored[s].astype(np.float32))) for s in spans])
    if len(e):
        print(f"  Stored spin against how airborne cars really turned: median {np.median(e):.1f} degrees apart, "
              f"{np.mean(e < 20):.0%} within 20 ({len(e):,} rows)", flush=True)
