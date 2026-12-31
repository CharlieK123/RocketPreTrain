"""Every jump and flip of a replay on the row where the car's body shows it, with a press that a bot can repeat.

A replay counts a jump or a flip as soon as the server knows of it, but the place and speed in the same row are older: the
car's body follows 0 to 4 rows (of 1/15 second) later. The IDM reads its presses off the counters, always one row before
they rise. So a bot is taught to press before its car is where the person's was, and that it has flipped when its flip is
still to come. And where a flip follows a row after the jump, the labels say press, press. A bot holds each move for a
whole row, so its button never comes up in between and no flip comes. People do that in every fourth kick-off.

Here the label that presses for a jump or flip moves to the row before the one where the body shows it. The row before a
flip lets the button go, and a jump that is only one row ahead of its flip is pressed a row earlier. All other labels were
read off the body's motion and stay. The counters follow the labels, as they do when a bot plays: from the row after a
press the car jumps, for as long as the button is held. That tells the bot whether its button is still down, so that it has
to let go before it can flip.
"""
import numpy as np

REACH = 4  # rows that the body can be behind the counters
LIFT = 180  # units a second along the car's own up axis: no car gets faster by this much from one row to the next without a jump
PUSH, SPIN, FLIP = 400, 4, .6  # a flip pushes the car across the field and spins it. Each counts for up to 1, and together they need FLIP
PAIR = 25  # rows after a jump in which a second press belongs to it


def signs(car, good, first):
    """For each row, how much the car was lifted since the row before, and how much its motion looks like the start of a flip."""
    old = np.maximum(np.arange(len(car)) - 1, first)
    v, w = (car[:, 3:6] - car[old, 3:6]) / 10, (car[:, 6:9] - car[old, 6:9]) / 1000
    known = good & good[old]
    flip = np.minimum(np.hypot(v[:, 0], v[:, 1]) / PUSH, 1) + np.minimum(np.sqrt((w * w).sum(1)) / SPIN, 1)
    return np.where(known, (v * car[old, 15:18]).sum(1), 0), np.where(known, flip, 0)


def on_time(car, good, reset, first, press):
    """Works on the rows [n, 26] of one car, true orientation, of several games after another.

    good: the car is on the field. reset: a new stretch begins. first: the first row of each row's game. press: whether each
    row's label presses jump. Returns the three counters [n, 3] that belong to the new labels, how many rows back each label
    comes from [n], and whether it must press jump (1), must not (0) or can stay as it is (-1) [n].
    """
    n = len(car)
    counters = np.rint(car[:, 19:22]).astype(np.int32)
    rise = np.diff(counters, axis=0, prepend=counters[:1])
    begun = good & ~reset & np.r_[False, good[:-1]]
    risen = (rise > 0) & ((counters & 1 == 1) | (rise >= 2)) & begun[:, None]  # by 2: pressed and let go between two rows
    ends = np.append(np.flatnonzero(np.diff(first)) + 1, n)
    stop = ends[np.searchsorted(ends, np.arange(n), side="right")]
    lift, flip = signs(car, good, first)

    shown, changes = [], np.zeros((n + 1, 3), np.int32)  # shown: for each counter, the row where the body follows, by the row where it rises
    for k, (sign, least) in enumerate(((lift, LIFT), (flip, FLIP), (lift, LIFT))):
        rows = np.flatnonzero(risen[:, k])
        near = rows[:, None] + np.arange(-1, REACH + 1)
        here = np.where((near >= first[rows, None]) & (near < stop[rows, None]), sign[np.clip(near, 0, n - 1)], 0)
        at = here.argmax(1) if k == 1 else (here > least).argmax(1)
        body = np.where(here.max(1) > least, rows - 1 + at, rows)
        shown.append(dict(zip(rows.tolist(), body.tolist())))
        if k:  # a flip lasts as long as it did
            over = np.append(np.flatnonzero((counters[1:, k] & 1 == 0) & (counters[:-1, k] & 1 == 1)) + 1, n)
            last = np.minimum(over[np.searchsorted(over, rows)] + body - rows, stop[rows])
            np.add.at(changes[:, k], np.r_[body, np.maximum(last, body + 1)], 1)

    back, force, pressed = np.zeros(n, np.int8), np.full(n, -1, np.int8), press.tolist()

    def source(x, low, high):
        """The row whose label presses for a counter that rises at row x."""
        return next((r for r in (x - 1, x, x - 2, x + 1) if low <= r < high and pressed[r]), x - 1)

    def wait(rows, late, low):
        """No press yet: the labels of so many rows before, without the button."""
        for r in rows:
            back[r], force[r] = min(late, r - low), 0

    def place(jump, second):
        """One jump, a flip or double jump, or both, given by the rows where the body shows them and where their counters rise."""
        x = (jump or second)[1]
        low, high = int(first[x]), int(stop[x])
        g = f = None  # the rows that press for the jump and for the second one
        if second and low < second[0] - 1 < high:
            f, from_f = second[0] - 1, source(second[1], low, high)
        if jump:
            g, from_g = jump[0] - 1, source(jump[1], low, high)
            if f is not None:
                g = min(g, f - 2)
                from_g = from_g if from_g < from_f else min(jump[1], from_f) - 1
            g = None if g < low or from_g < low else g
        end, free = high if f is None else f, low
        if g is not None:
            late = g - from_g
            wait(range(max(low, min(from_g, jump[1] - 1)), g), max(late, 0), low)
            back[g], force[g], free = late, 1, g + 1
            while free < end and pressed[free - late] and (f is None or free - late < from_f):  # held for as long as it was
                back[free] = late
                free += 1
            changes[g + 1, 0] += 1  # the car jumps from here on, until the button is up
            changes[min(n, max(g + 2, min(free, end if f is None else f - 1) + 1)), 0] += 1
            for r in range(free, min(end, from_g + REACH)):  # what is left of the press in its old place
                if pressed[r]:
                    force[r] = 0
        if f is not None:
            late = f - from_f
            wait(range(max(from_f, free), f), late, low)
            force[f - 1], back[f], force[f] = 0, late, 1
            for r in range(f + 1, min(high, from_f + 1)):  # where the body was ahead of the counter, the press must not come twice
                force[r] = 0

    second = sorted((x, y) for k in (1, 2) for x, y in shown[k].items())
    jumps, s = sorted(shown[0].items()), 0
    for i, (x, y) in enumerate(jumps):
        while s < len(second) and second[s][0] < x:
            place(None, second[s][::-1])
            s += 1
        until = min(x + PAIR, stop[x], jumps[i + 1][0] if i + 1 < len(jumps) else n)
        pair = s < len(second) and second[s][0] < until
        place((y, x), second[s][::-1] if pair else None)
        s += pair
    for event in second[s:]:
        place(None, event[::-1])
    return changes[:n].cumsum(0), back, force
