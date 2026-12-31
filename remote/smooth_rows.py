"""Where the ball and both cars really were next to each other, for the bot to learn from.

A replay holds each car as it was up to 12 ticks before the row's time, and the ball as it was up to 7, another age in
every row. So while someone dribbles, the ball jumps by 30 units back and forth on a roof that is 100 long. In the
simulator it lies still, and there the bot has to balance it. The speeds are right, so the places of the REACH rows on
either side, carried along by the speeds between, say where each body was, and their mean has hardly any of the jumps.

The mean age stays: bots that learned from rows without it played worse. Only the ball, which is LEAD ticks newer than
the cars, goes back to where it was when they were seen. LEAD was measured on balls that a car pushes along the floor:
the faster the car, the further they seem to be ahead of it.

It looks at rows before and after, but only to find out where a body was at that moment.
"""
import numpy as np

REACH = 5  # rows on either side
LEAD = 2.5  # ticks
KICK = 250  # a speed that changes by more between two rows was a hit or a flip. Places from before it say nothing about after it
FAR = 150  # units. If a place would move by more, something else has happened, and it stays


def smooth(place, speed, dt, new):
    """place, speed [n, 3] of one body, dt [n] the seconds since the row before, new [n] whether something new begins there."""
    n, move = len(place), np.zeros((len(place), 3))
    new = new.copy()
    new[1:] |= np.linalg.norm(np.diff(speed, axis=0), axis=1) > KICK
    new[0] = True
    move[1:] = (speed[1:] + speed[:-1]) / 2 * dt[1:, None]
    way = move.cumsum(0)
    begin = np.flatnonzero(new)
    part = new.cumsum() - 1
    low = np.maximum(np.arange(n) - REACH, begin[part])
    high = np.minimum(np.arange(n) + REACH, np.r_[begin[1:], n][part] - 1) + 1
    total = np.r_[np.zeros((1, 3)), (place - way).cumsum(0)]
    out = way + (total[high] - total[low]) / (high - low)[:, None]
    return np.where(np.linalg.norm(out - place, axis=1, keepdims=True) < FAR, out, place)


def smooth_rows(a, dt, reset):
    """Rows a [n, 70] of whole games with better places. dt: the seconds that really passed since the row before. reset: as
    from bc_loader.boundaries, the first row of every game included."""
    a = a.copy()
    for k in 0, 10, 36:
        gone = ~a[:, k:k + 3].any(1) | (a[:, k + 24] > .5 if k else False)  # not in the replay yet, or demolished
        new = reset | gone
        new[1:] |= gone[:-1]
        speed = a[:, k + 3:k + 6].astype(np.float64) / 10
        better = smooth(a[:, k:k + 3].astype(np.float64), speed, dt, new)
        if not k:
            better -= speed * LEAD / 120
        a[:, k:k + 3] = np.where(gone[:, None], a[:, k:k + 3], better)
    return a
