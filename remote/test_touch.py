"""python -m pytest test_touch.py   (or: python test_touch.py)"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import touch
from test_errand import RIGHT, rows

SPEED = 1500 / 15  # units per decision


def drive(n=60, hit=40, other=3000., turn=0.):
    """A car drives at a resting ball, reaches it between rows `hit` and `hit` + 1 and hits it on. The other car stays
    `other` units behind the ball. turn: the car faces this many radians away from +y, and so does everything else."""
    ball = np.zeros((n, 2), np.float32)
    ball[hit + 1:, 1] = 2 * SPEED * np.arange(1, n - hit)
    at = np.minimum(np.arange(n), hit) - hit
    way = np.stack([np.zeros(n), SPEED * at - 150.], 1).astype(np.float32)
    x, row, view = rows(way, .5)
    cos, sin = np.cos(turn), np.sin(turn)
    def seen(v):  # as seen from the car: ahead, right
        return np.stack([-sin * v[:, 0] + cos * v[:, 1], RIGHT * (cos * v[:, 0] + sin * v[:, 1])], 1)
    x[:, 9], x[:, 10] = -sin, cos
    own = np.stack([np.zeros(n), np.where(np.arange(n) < hit, 1500., 0)], 1)
    moves = np.stack([np.zeros(n), np.where(np.arange(n) > hit, 3000., 0)], 1)
    x[:, 48:50], x[:, 3:5], x[:, 51:53] = seen(ball - way) / 5120, seen(own) / 2300, seen(moves - own) / 2300
    x[:, 26:28] = seen(ball + [0, other] - way) / 5120
    x[:, 5], x[:, 53] = 0, 0
    return x, row, view


def test_labels():
    for turn in 0., 1.2:
        x, row, view = drive(turn=turn)
        got = touch.labels(touch.facts(x), row, view)
        assert got[40] == 0 and (got[10:41] == np.arange(30, -1, -1)).all() and (got[:10] == -1).all() and (got[41:] == -1).all()
    assert touch.spans(got)[10:41].tolist() == [4] * 8 + [3] * 8 + [2] * 7 + [1] * 4 + [0] * 4
    # Any order, half precision, and the same rows seen by a car that isn't the one that hits it.
    y = x.copy()
    y[:, 48:50] += .5 * RIGHT * np.array([0, 1])
    y[:, 26:28] = y[:, 48:50]  # the other car sits at the ball
    both, r2, v2 = np.concatenate([x, y]).astype(np.float16), np.concatenate([row, row]), np.repeat([0, 1], len(x))
    mix, back = np.random.default_rng(0).permutation(len(both)), np.empty(len(both), np.int8)
    back[mix] = touch.labels(touch.facts(both[mix]), r2[mix], v2[mix])
    assert (back[:len(x)] == got).all() and (back[len(x):] == -1).all()


def test_labels_stop_at_gaps_and_gravity():
    x, row, view = drive()
    cut = np.where(np.arange(len(row)) < 30, row - 5, row)  # a kick-off in between
    got = touch.labels(touch.facts(x), cut, view)
    assert (got[30:41] == np.arange(10, -1, -1)).all() and (got[:30] == -1).all()
    falls = x.copy()
    falls[:, 51:54] = 0
    falls[:, 3:6] = 0
    falls[:, 53] = -43 / 2300 * np.arange(len(x)) + .5  # a ball in free fall right above the car
    falls[:, 48:51] = 0, 0, .04
    assert (touch.labels(touch.facts(falls), row, view) == -1).all()


def test_tell():
    x, _, _ = drive()
    x[:, 57:64] = .3
    span = np.resize([-1, 0, 1, 2, 3, 4], len(x))
    out = touch.tell(x, span)
    assert (x[:, 57] == np.float32(.3)).all()  # the original stays as it is
    assert np.array_equal(out[:, touch.INPUTS], span[:, None] == np.arange(5)) and (out[:, 63] == 0).all()
    ours = [*touch.INPUTS, touch.KICK_OFF]
    assert np.array_equal(np.delete(out, ours, 1), np.delete(x, ours, 1))
    assert np.array_equal(touch.tell(torch.from_numpy(x), torch.from_numpy(span)).numpy(), out)


def test_tell_and_mirror():
    """The project's left-right mirror leaves the plan as it is."""
    try:
        from model.mirror import Mirror
    except ImportError:
        return print("model/mirror.py isn't here, skipped")
    from bc_loader import PAD_XY, load_action_table
    mirror, span = Mirror(load_action_table(), PAD_XY), torch.arange(60) % 6 - 1
    x = torch.from_numpy(drive()[0])
    image = lambda q: torch.cat([part.float() for part in mirror.image(q.split([26, 22, 9, 7, 170], 1))], 1)
    assert torch.equal(image(touch.tell(x, span)), touch.tell(image(x), span))


def test_net_and_rule():
    x, _, _ = drive()
    net = touch.TouchNet.load()
    with torch.inference_mode():
        odds = net(torch.from_numpy(x)).softmax(1).numpy()
        spun = x.copy()
        spun[:, 6:9], spun[:, [57, 58, 60, 61, 62, 63]] = .7, .5
        assert np.allclose(net(torch.from_numpy(spun)).softmax(1).numpy(), odds, atol=1e-5)  # blind to turn rate, clock and plan
    print("odds of a touch, and the likeliest span, 2, 1 and 0.3 seconds before:",
          (1 - odds[[10, 25, 36], 0]).round(2), odds[[10, 25, 36], 1:].argmax(1))
    assert (1 - odds[[25, 36], 0] > .8).all() and odds[36, 1:].argmax() <= 1 < odds[25, 1:].argmax()
    rule, seen = touch.Touches(net), []
    for i in range(41):
        seen.append(rule(x[i:i + 1], np.array([i == 0]))[0])
    assert seen[0] == -1 and seen[25] in (1, 2, 3) and seen[36] in (0, 1)  # not at a kick-off, then sooner and sooner
    near = x[36:37]
    assert rule(near, [True])[0] == -1 and rule(near, [False])[0] >= 0  # a kick-off ends it
    assert rule(torch.from_numpy(near), torch.tensor([False])).tolist() == [seen[36]]
    away = x[36:37].copy()
    away[:, 48:50] = -.9, 0  # far behind the car
    assert rule(away, [False])[0] == -1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
